"""Compare archived choices to a fresh full-allocator fit with the reference runtime."""

import sys

from audit import read
from play_reuse import Window, np, torch, trial


def test_pending():
    c = Window()
    x = np.arange(4)
    y = np.array([1, 1, -1, -1])
    c.pending[2] = (0, x, y, c.predict())
    c.reveal(1)
    assert np.all(c.predict() == 0)
    c.reveal(2)
    assert np.all(c.predict() == y)
    assert np.all(c.loss == 4)
    assert not c.pending


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_pending()
    for r in read()["runs"]:
        if "--all" not in sys.argv and r["seed"] != 1250:
            continue
        t = trial(r["seed"], r["mode"])
        assert t["tail"] == r["tail"]
        for x, y in zip(t["log"], r["log"], strict=True):
            code = np.frombuffer(bytes.fromhex(x[3]), dtype=np.int_)
            assert x[:3] == y[:3]
            assert code.astype("uint8").tobytes().hex() == y[3]
        print(t["seed"], t["mode"], "ok", flush=True)
