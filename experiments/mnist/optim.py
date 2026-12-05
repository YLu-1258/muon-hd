import torch

from common.hd import adapt


class AdaptiveAdam:
    """Use the previous Adam or AdamW update direction to adapt the shared LR."""

    decoupled = False

    def __init__(self, params, *, lr, weight_decay, beta, mode="additive"):
        super().__init__(params, lr=lr, weight_decay=weight_decay, foreach=False)
        self.beta = beta
        self.mode = mode

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        params = [p for p in group["params"] if p.grad is not None]
        decay = group["weight_decay"]
        group["lr"] = adapt(group["lr"], self.beta, self.mode, [
            (p.grad if self.decoupled else p.grad.add(p, alpha=decay), self.state[p]["previous"])
            for p in params if "previous" in self.state[p]
        ])
        before = [p.detach().mul(decay) for p in params] if self.decoupled else [None] * len(params)
        super().step()
        b1, b2 = group["betas"]
        for p, decay_direction in zip(params, before):
            state = self.state[p]
            t = state["step"].item()
            denom = state["exp_avg_sq"].sqrt() / (1 - b2**t)**.5 + group["eps"]
            if decay_direction is None:
                direction = state["exp_avg"] / denom / (1 - b1**t)
            else:
                direction = decay_direction.addcdiv_(state["exp_avg"], denom, value=1 / (1 - b1**t))
            state["previous"] = direction


class AdamWHD(AdaptiveAdam, torch.optim.AdamW):
    decoupled = True


class AdamHDM(AdaptiveAdam, torch.optim.Adam):
    pass
