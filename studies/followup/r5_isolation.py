"""Row-local selective R5 inference, kept separate from the archived experiments.

This adapter handles only the complete selective model. The reference for
k=1 is the frozen model called on a *single* observation. k=2 is a separate
hypothesis since softmax on the singleton has zero score derivative.
Residuals remain contextual within a scene, not held-out object forecasts.
No automatic evidence update occurs here. Gate masks must be fixed before
each call from public observations and previously matured evidence.
"""
from __future__ import annotations

import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from clipr_net.model import squash
from studies.rc2.full_contrasts import _build_arm_model, _cov_features


class IsolatedR5(nn.Module):
    """Use the archived selective weights without modifying the archived class."""

    def __init__(self, seed: int, top_k: int = 1):
        super().__init__()
        if type(top_k) is not int or top_k not in (1, 2):
            raise ValueError("top_k must be 1 (reference) or 2 (learnable)")
        with torch.random.fork_rng(devices=[]):
            self.net = _build_arm_model("clipr_selective_reentry", seed)
        self.top_k = top_k
        cfg = self.net.cfg
        if not (cfg.latent_mode == "dynamic_topk" and cfg.attn_skip_mode == "actual_skip"
                and cfg.routing_iters == 2 and cfg.capsnet_routing and cfg.cf_binding
                and cfg.gnn_msg_enabled and cfg.residual_feedback and cfg.reentry_enabled):
            raise ValueError("unsupported change to archived selective configuration")

    def forward(self, x, c, active=None):
        """Return B x 2 scores. A bool vector qualifies the rows for correction."""
        m = self.net
        if x.ndim != 3 or x.shape[1:] != (4, 2) or c.shape != x.shape[:1]:
            raise ValueError("expected x=(B,4,2), c=(B,)")
        if active is None:
            active = m.use_relational
        if type(active) is not bool and not (isinstance(active, torch.Tensor)
                and active.dtype == torch.bool and active.shape == c.shape and active.device == x.device):
            raise ValueError("gate must be boolean scalar or one boolean per scene")
        y = x - x.mean(1, keepdim=True)
        xc = torch.cat([y, c[:, None, None].to(y).expand(-1, 4, 1)], dim=-1)
        base = m.base_head(xc).mean(1)
        if type(active) is bool:
            if not active or not len(x):
                return base
            return base + self._correction(x, y, xc)
        idx = active.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return base
        delta = self._correction(x[idx], y[idx], xc[idx])
        return base.index_add(0, idx, delta)

    def _correction(self, x, y, xc):
        m = self.net
        n = x.size(0)
        states = [F.silu(m.enc(xc))]
        for preds, op in zip(m.comp_preds, m.comp_ops):
            agg = states[preds[0]]
            for p in preds[1:]:
                agg = agg + states[p]
            states.append(F.silu(op(agg / len(preds))))
            m.comp_edges_executed += len(preds) * n
        h = states[-1]

        # Score all pairs, execute expensive messages only on the selected pairs.
        scores = m.q_proj(h) @ m.k_proj(h).transpose(1, 2) / math.sqrt(m.d)
        scores = scores.masked_fill(torch.eye(4, device=h.device, dtype=torch.bool), -torch.inf)
        selected, indices = scores.topk(self.top_k, dim=-1)
        keys = indices.reshape(n, 4 * self.top_k, 1).expand(-1, -1, m.d)
        gathered = h.gather(1, keys).reshape(n, 4, self.top_k, m.d)
        message = m.msg_mlp(torch.cat((h.unsqueeze(2).expand_as(gathered), gathered), dim=-1))
        h = h + (selected.softmax(-1).unsqueeze(-1) * message).sum(2)
        m.edges_possible += n * 12
        m.edges_executed += n * 4 * self.top_k
        m.gnn_msg_activations += n * 4 * self.top_k

        votes = m.cap_proj(h).reshape(n, 4, m.n_caps, m.d)
        role = m.role_proj(h).tanh()
        amp = m.amp_proj(h).sigmoid()
        scores = m.cap_logits_init.view(1, 1, -1).expand(n, 4, m.n_caps)
        for it in range(2):
            weights = scores.softmax(-1)
            u = (weights.unsqueeze(-1) * votes).sum(2)
            field = torch.einsum("bnd,bnr->bdr", amp * u, role) / 4
            m.routing_activations += n
            m.binding_activations += n
            if it == 0:
                z = squash(torch.einsum("bnk,bnkd->bkd", amp * weights, votes))
                agree = torch.einsum("bnkd,bkd->bnk", votes, z) / math.sqrt(m.d)
                recon = torch.einsum("bdr,bnr->bnd", field, role)
                estimate = m.dec_proj((recon.sum(1, keepdim=True) - recon) / 3)
                residual = m.res_proj(y - estimate)
                # Preserve b through both contractions, including the agreement residual.
                feedback = torch.einsum("bnd,bkd->bnk", residual, z) / math.sqrt(m.d)
                scores = scores + (agree + m.res_gate * feedback)
                m.reconstruct_activations += n
        features = torch.cat((field.mean(2), field[:, :, 0]-field[:, :, 1], _cov_features(x)), dim=-1)
        return m.rel_head(features)


def audit():
    """Frozen-weight diagnostic. No training or performance comparison."""
    gen = torch.Generator().manual_seed(41)
    x = torch.randn(2, 4, 2, dtype=torch.float64, generator=gen)
    c = torch.tensor([0, 1])
    fixed = IsolatedR5(44050001).double().eval()
    old = fixed.net
    with torch.no_grad():
        single = torch.cat([old(xx[None], cc[None]) for xx, cc in zip(x, c)])
        batch = old(x, c)
        current = fixed(x, c)
        old.use_relational = False
        before = old.reconstruct_activations
        base = old(x, c)
        old_count = old.reconstruct_activations - before
        before = old.reconstruct_activations
        off = fixed(x, c)
        new_count = old.reconstruct_activations - before
        before = old.reconstruct_activations
        mixed = fixed(x, c, torch.tensor([True, False]))
        mixed_count = old.reconstruct_activations - before
        expected = torch.stack((single[0], base[1]))
    out = dict(scope="synthetic frozen R5 weights on CPU, no strength inference",
               network_seed=44050001, scene_seed=41, rows=2,
               archived_batch_max_drift=(batch-single).abs().max().item(),
               corrected_batch_max_drift=(current-single).abs().max().item(),
               archived_off_reconstructions=old_count, corrected_off_reconstructions=new_count,
               off_max_drift=(off-base).abs().max().item(), mixed_reconstructions=mixed_count,
               mixed_max_drift=(mixed-expected).abs().max().item())
    for k in (1, 2):
        m = IsolatedR5(44050001, top_k=k).double()
        m(x, c).square().sum().backward()
        out[f"k{k}_query_gradient_norm"] = float(m.net.q_proj.weight.grad.norm())
        out[f"k{k}_key_gradient_norm"] = float(m.net.k_proj.weight.grad.norm())
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
