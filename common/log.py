import json
import time
from pathlib import Path

import torch


class Log:
    def __init__(self, output, config):
        self.path = Path(output)
        self.path.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.best = float("inf")
        self.write("config.json", config)
        self.status("running")

    def write(self, name, data):
        tmp = self.path / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(self.path / name)

    def status(self, state, **row):
        self.write("status.json", {"state": state, **row})

    def record(self, **row):
        row["seconds"] = time.monotonic() - self.start
        with (self.path / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        self.status("running", **row)

    def checkpoint(self, model, loss, dtype=None):
        if loss < self.best:
            tmp = self.path / "best.pt.tmp"
            state = model.state_dict(keep_vars=dtype is not None)
            if dtype is not None:
                # Preserve shared embedding/head weights when converting the checkpoint.
                converted = {}
                for name, value in state.items():
                    key = id(value)
                    if key not in converted:
                        target_dtype = dtype if value.is_floating_point() else value.dtype
                        converted[key] = value.detach().to(device="cpu", dtype=target_dtype)
                    state[name] = converted[key]
            torch.save(state, tmp)
            tmp.replace(self.path / "best.pt")
            self.best = loss
