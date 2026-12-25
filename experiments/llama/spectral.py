"""Block spectral geometry for global HD; approximate norms are not exact bounds."""
import torch
from vendor.muon.muon import zeropower_via_newtonschulz5

@torch.no_grad()
def spectral_norm(x, exact=False):
    if exact:
        return torch.linalg.svdvals(x.float())[0]
    # Deterministic multi-start power iteration, no training RNG consumption.
    x = x.float()
    if x.shape[0] > x.shape[1]:
        x = x.T
    idx = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
    v = torch.stack([torch.ones_like(idx), torch.sin(idx + 1), torch.cos(idx * 1.618)], dim=1)
    for _ in range(6):
        u = torch.nn.functional.normalize(x @ v, dim=0, eps=1e-20)
        v = torch.nn.functional.normalize(x.T @ u, dim=0, eps=1e-20)
    return torch.linalg.vector_norm(x @ v, dim=0).max()

@torch.no_grad()
def nuclear_norm(g, exact=False):
    if exact:
        return torch.linalg.svdvals(g.float()).sum()
    q = zeropower_via_newtonschulz5(g, steps=5)
    # Approximate polar pairing; quintic NS is not an exact polar factor.
    return (g.float() * q.float()).sum().clamp_min(0)

@torch.no_grad()
def signals(pairs, exact=False):
    # Dual block norms: sum nuclear norms and max spectral norm.
    # Weighted block max uses Muon's nominal shape scaling, so the dual
    # gradient norm is sum_i scale_i * nuclear(G_i).
    dots, gs, ds, gn, dn = [], [], [], [], []
    for g, d, previous_norm in pairs:
        scale = max(1., d.shape[0] / d.shape[1]) ** .5
        dots.append(torch.dot(g.reshape(-1), d.reshape(-1)))
        gs.append(torch.linalg.vector_norm(g).square())
        ds.append(torch.linalg.vector_norm(d).square())
        gn.append(nuclear_norm(g, exact) * scale)
        dn.append(previous_norm / scale)
    dot = torch.stack(dots).sum()
    fden = (torch.stack(gs).sum() * torch.stack(ds).sum()).sqrt()
    sden = torch.stack(gn).sum() * torch.stack(dn).max()
    vals = torch.stack([dot, fden, sden]).tolist()
    a, f, s = vals
    return dict(cosine=a/f if f else 0., spectral_raw=a/s if s else 0.,
                frobenius_denominator=f, spectral_denominator=s, dot=a)
