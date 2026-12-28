"""Frozen-weight CUDA Graph replay for QZ173.

Only the pattern network is captured. Every request supplies fresh planes,
and all parsing, masking, softmax, deadline checks and serialization still
run in the stock worker. The graph holds buffers for one in-flight request.
Only one worker loop accesses those buffers, with its existing state lock.
Do not call the wrapped model directly from another thread.
"""
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import time

from clipr_net.quartz_gpu import QuartzGpuWorker
from clipr_net.quartz import QuartzServer
from .route import check_binary


def capture(model, device, sizes):
    import torch

    class Replay(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base=model
            self.buffers_by_size={}
            self.hits=Counter()
            self.fallback=Counter()
            with torch.inference_mode(),torch.cuda.device(device):
                stream=torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for n in sizes:
                        x=torch.zeros((n,17,3,3),dtype=torch.float32,device=device)
                        for _ in range(3):
                            self.base(x)
                        stream.synchronize()
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            y=self.base(x)
                        self.buffers_by_size[n]=(graph,x,y)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize(device)

        def forward(self,x):
            n=x.shape[0]
            if n not in self.buffers_by_size:
                self.fallback[n]+=1
                return self.base(x)
            graph,static,y=self.buffers_by_size[n]
            if static.shape!=x.shape or static.dtype!=x.dtype or static.device!=x.device:
                raise ValueError("wrong input shape or device")
            static.copy_(x)
            graph.replay()
            self.hits[n]+=1
            # Borrow until the worker synchronously returns its host copy.
            return y
    return Replay().eval()


class GraphWorker(QuartzGpuWorker):
    def __init__(self,weights,*,sizes=(1,4,8,10,16),**kwargs):
        if not sizes or any(type(n) is not int or n<1 or n>16 for n in sizes) or len(set(sizes))!=len(sizes):
            raise ValueError("capture sizes must be distinct and in 1..16")
        if kwargs.get("allow_hot_swap",False):
            raise ValueError("weight swap is disabled")
        super().__init__(weights,**kwargs)
        try:
            if not self.use_cuda:
                raise ValueError("CUDA required")
            with self._state_lock:
                t=time.monotonic_ns()
                self._hook_handle.remove()
                self._model=capture(self._model,self.device,sizes)
                self._hook_handle=self._model.register_forward_hook(self._on_forward_hook)
                self.capture_ns=time.monotonic_ns()-t
        except BaseException:
            self.close()
            raise

    def reconfigure_weights(self,*args,**kwargs):
        raise RuntimeError("create a new frozen worker to change weights")

    def graph_counts(self):
        with self._state_lock:
            return dict(replay=dict(self._model.hits),fallback=dict(self._model.fallback),capture_ns=self.capture_ns)


@contextmanager
def paired(binary,weights,*,accelerate=False,sizes=(1,4,8,10,16)):
    """Explicit opt-in. Identical single-transfer worker path for both arms."""
    check_binary(binary)
    env=dict(os.environ,OMP_NUM_THREADS="1",RAYON_NUM_THREADS="1",Q170_CACHE_FAST="1",QUARTZ173_PROD="1")
    options=dict(device="cuda:0",fast_forward=True,record_timings=False)
    make=GraphWorker if accelerate else QuartzGpuWorker
    if accelerate:
        options["sizes"]=sizes
    with make(weights,**options) as worker:
        with QuartzServer(binary,env=env,timeout=15.) as server:
            response=server.configure("tictactoe",gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
                                      evaluator_path=str(Path(weights).resolve()),
                                      require_evaluator=True,clear_cache=True)
            if response["evaluator_sha256"]!=worker.weights_sha256:
                raise RuntimeError("mismatched evaluator")
            yield worker,server
