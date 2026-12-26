import math
import random

import torch

from common.hd import adapt
from experiments.llama.spectral import signals, spectral_norm
from vendor.muon.muon import muon_update


class Muon(torch.optim.Optimizer):
    def __init__(self, matrices, lr, mode, beta, granularity, gain=3., randomize_sign=False, signal_seed=0):
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(beta) or beta < 0:
            raise ValueError("Expected positive initial LR and nonnegative finite beta")
        if mode in ("multiplicative", "spectral", "spectral-exact", "gain", "spectral-asymmetric", "gain-asymmetric", "spectral-diagnostic") and beta >= 1:
            raise ValueError("Multiplicative beta must be below 1")
        groups = (
            [dict(params=[p], name=name) for name, p in matrices]
            if granularity == "matrix"
            else [dict(params=[p for _, p in matrices], name="global")]
        )
        super().__init__(groups, dict(lr=lr))
        self.mode, self.beta = mode, beta
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be positive and finite")
        self.gain = gain
        self.randomize_sign = randomize_sign
        self.signal_rng = random.Random(signal_seed)
        self.signals = {}
        self.geometry = mode in ("spectral", "spectral-exact", "spectral-asymmetric", "spectral-diagnostic")

    @torch.no_grad()
    def step(self, skip_adaptation=False):
        self.signals = {}
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            pairs = [
                (p.grad, self.state[p]["previous"])
                for p in params if "previous" in self.state[p]
            ]
            old_lr = group["lr"]
            if self.geometry and pairs and self.beta and not skip_adaptation:
                stats = signals([(p.grad, self.state[p]["previous"], self.state[p]["previous_spectral"])
                                 for p in params if "previous" in self.state[p]], self.mode == "spectral-exact")
                if not all(math.isfinite(v) for v in stats.values()):
                    raise FloatingPointError("Nonfinite spectral statistics")
                if self.mode == "spectral-diagnostic":
                    exact = signals([(p.grad, self.state[p]["previous"], self.state[p]["previous_exact"])
                                     for p in params if "previous" in self.state[p]], True)
                    stats.update({"exact_" + k: v for k, v in exact.items()})
                sign = self.signal_rng.choice((-1, 1)) if self.randomize_sign else (1 if stats["cosine"] >= 0 else -1)
                raw = sign * abs(stats["spectral_raw"]) if self.randomize_sign else stats["spectral_raw"]
                if self.mode == "spectral-diagnostic" or (self.mode == "spectral-asymmetric" and sign >= 0):
                    raw = sign * abs(stats["cosine"])
                value = max(-1., min(1., raw))
                group["lr"] = old_lr * (1 + self.beta * value)
                if not math.isfinite(group["lr"]) or group["lr"] <= 0:
                    raise FloatingPointError("Invalid spectral learning rate")
                self.signals[group["name"]] = dict(kind="spectral", value=value, raw=raw, feedback_sign=sign, **stats)
            elif self.mode in ("gain", "gain-asymmetric") and pairs and self.beta and not skip_adaptation:
                base = adapt(old_lr, self.beta, "multiplicative", pairs)
                cosine = (base / old_lr - 1) / self.beta
                raw = self.gain * cosine if self.mode == "gain" or cosine < 0 else cosine
                value = max(-1., min(1., raw))
                group["lr"] = old_lr * (1 + self.beta * value)
                self.signals[group["name"]] = dict(kind=self.mode, value=value, cosine=cosine, raw=raw)
            else:
                group["lr"] = old_lr if skip_adaptation or self.geometry else adapt(old_lr, self.beta, self.mode, pairs)
            if not self.geometry and not skip_adaptation and pairs and self.beta and self.mode not in ("fixed", "gain", "gain-asymmetric"):
                signal = ((group["lr"] / old_lr - 1) / self.beta if self.mode == "multiplicative"
                          else (group["lr"] - old_lr) / self.beta)
                self.signals[group['name']] = dict(kind='cosine' if self.mode == 'multiplicative' else 'dot',
                                                   value=signal)
            # Do not retain every old direction while replacing optimizer state.
            # The hypergradient has consumed them; retaining the list doubles
            # direction storage during this loop for no mathematical benefit.
            del pairs
            for p in params:
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(p)
                direction = muon_update(p.grad, state["momentum"], beta=.95, ns_steps=5)
                p.add_(direction, alpha=-group["lr"])
                if self.mode != "fixed" and self.beta:
                    state["previous"] = direction.float()
                    if self.geometry:
                        state["previous_spectral"] = spectral_norm(state["previous"], self.mode == "spectral-exact")

                    if self.mode == "spectral-diagnostic":
                        state["previous_exact"] = spectral_norm(state["previous"], True)

    def rates(self):
        return {g["name"]: g["lr"] for g in self.param_groups}
