import argparse
import contextlib
import hashlib
import math
import json
import os
import platform
import struct
import time

# Variable sequence lengths can fragment the caching allocator on 24 GiB GPUs.
# Respect an explicit operator setting; configure before torch initializes CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from common.log import Log
from experiments.llama import data
from experiments.llama.optim import Muon

GEMMA = {
    "google/gemma-3-270m-it": "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3",
    "google/gemma-3-1b-it": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
}
LLAMA = "meta-llama/Llama-3.2-1B"
LLAMA_REVISION = "4e20de362430cd3b72f300e6b0f18e50e7166e08"


def scheduled_rate(initial, step, steps, schedule="constant", end_factor=0.0, warmup=0):
    """Rate applied to a one-indexed update; only the Muon rate is scheduled."""
    if warmup and step <= warmup:
        return initial * step / warmup
    if schedule == "constant":
        return initial
    start = warmup if warmup else 1
    progress = (step - start) / max(steps - start, 1)
    if schedule == "exponential":
        return initial * end_factor ** progress
    decay = 1 - progress if schedule == "linear" else .5 * (1 + math.cos(math.pi * progress))
    return initial * (end_factor + (1 - end_factor) * decay)


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 16)
        self.hidden = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())
        self.head = nn.Linear(16, 32)

    def forward(self, input_ids, attention_mask, labels):
        logits = self.head(self.hidden(self.embedding(input_ids).cumsum(1)))
        return type("Output", (), {"loss": cross_entropy(
            logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1)
        )})

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head


def supervised_loss(model, input_ids, attention_mask, labels):
    # The masked prompt contributes no CE: avoid materializing its vocabulary logits.
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    targets = labels[:, 1:]
    supervised = targets != -100
    logits = model.lm_head(hidden[:, :-1][supervised])
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return cross_entropy(logits.float(), targets[supervised])


def loss_pass(model, rows, a, pad, backward=False):
    counts = [sum(token != -100 for token in row["labels"][1:]) for row in rows]
    total = sum(counts)
    selective = getattr(getattr(model, "config", None), "model_type", None) in ("gemma3_text", "llama")
    losses = []
    microbatch = (getattr(a, "validation_microbatch", None) if not backward else None) or a.microbatch
    for start in range(0, len(rows), microbatch):
        end = start + microbatch
        batch = data.collate(rows[start:end], pad, a.device)
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if a.device.startswith("cuda") else contextlib.nullcontext())
        with autocast:
            batch_loss = supervised_loss(model, **batch) if selective else model(**batch).loss
            loss = batch_loss * (sum(counts[start:end]) / total)
        if backward:
            loss.backward()
        losses.append(loss.detach())
    loss = torch.stack(losses).sum().item()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    return loss


def train(a, log):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.smoke:
        torch.set_num_threads(1)
        model, tokenizer, pad = TinyLM(), None, 0
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.model_revision)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            a.model, revision=a.model_revision, dtype=torch.float32, attn_implementation="sdpa"
        )
        model.config.use_cache = False
        if not a.no_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model.to(a.device)
    log.write("runtime.json", dict(host=platform.node(), pid=os.getpid(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), python=platform.python_version(),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(a.device) if a.device.startswith("cuda") else None))
    excluded = {id(model.get_input_embeddings().weight), id(model.get_output_embeddings().weight)}
    matrices = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and id(p) not in excluded]
    ids = {id(p) for _, p in matrices}
    aux = [p for p in model.parameters() if id(p) not in ids]
    opt = Muon(matrices, a.lr, a.mode, a.beta, a.granularity, getattr(a, "gain", 3.), getattr(a, "randomize_sign", False), a.seed + 100003)
    fallback = torch.optim.AdamW(aux, lr=a.aux_lr, betas=(.9, .95), weight_decay=0)
    rows, split = data.prepare(a, tokenizer)
    log.write("split.json", split)
    log.write("model.json", {"muon_parameters": [n for n, _ in matrices],
                            "revision": getattr(getattr(model, "config", None), "_commit_hash", None)})
    generator = torch.Generator().manual_seed(a.seed + 1)
    sample_hash = hashlib.sha256()

    @torch.no_grad()
    def validate():
        model.zero_grad(set_to_none=True)
        model.eval()
        return loss_pass(model, rows["validation"], a, pad)

    log.record(step=0, validation_loss=validate(), rates=opt.rates())
    replay = None
    if getattr(a, "replay", None):
        replay = [json.loads(line) for line in open(a.replay)]
        if [r["step"] for r in replay] != list(range(a.steps + 1)):
            raise ValueError("Replay must cover every update")
        if any(not math.isfinite(r["rates"]["global"]) or r["rates"]["global"] <= 0 for r in replay):
            raise ValueError("Invalid replay rate")
    update_seconds = 0.0
    for step in range(1, a.steps + 1):
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(a.device)
        start = time.monotonic()
        model.train()
        model.zero_grad(set_to_none=True)
        indices = torch.randint(len(rows["train"]), (a.batch_size,), generator=generator).tolist()
        sample_hash.update(struct.pack(f"<{len(indices)}I", *indices))
        train_loss = loss_pass(model, [rows["train"][i] for i in indices], a, pad, True)
        if a.schedule != "constant" or a.warmup_steps:
            for group in opt.param_groups:
                group["lr"] = scheduled_rate(a.lr, step, a.steps, a.schedule, a.end_factor, a.warmup_steps)
        if replay is not None:
            opt.param_groups[0]["lr"] = replay[step]["rates"]["global"]
        # Switch after k completed updates; preserve all optimizer state.
        switched = getattr(a, "switch_after", None) is not None and step == a.switch_after + 1
        if switched:
            for group in opt.param_groups:
                group["lr"] = a.switch_lr
        if switched and a.reset_muon_momentum:
            for state in opt.state.values():
                if "momentum" in state:
                    state["momentum"].zero_()
        opt.step(skip_adaptation=switched)
        fallback.step()
        if a.device.startswith("cuda"):
            torch.cuda.synchronize(a.device)
        update_seconds += time.monotonic() - start
        row = dict(step=step, train_loss=train_loss, rates=opt.rates(), update_seconds=update_seconds)
        if switched:
            row["intervention"] = {"after": a.switch_after, "rate": a.switch_lr}
        if switched and a.reset_muon_momentum:
            row["muon_momentum_reset"] = True
        if opt.signals:
            row["hypergradient_signal"] = opt.signals
        if a.device.startswith("cuda"):
            row.update(training_peak_allocated_bytes=torch.cuda.max_memory_allocated(a.device),
                       training_peak_reserved_bytes=torch.cuda.max_memory_reserved(a.device))
        if step % a.eval_every == 0 or step == a.steps:
            row["validation_loss"] = validate()
            if a.save_best and row["validation_loss"] < log.best:
                dtype = torch.bfloat16 if a.checkpoint_dtype == "bfloat16" else None
                log.checkpoint(model, row["validation_loss"], dtype=dtype)
                log.write("best.json", {"step": step, "validation_loss": log.best})
        log.record(**row)
    log.write("sampling.json", dict(seed=a.seed + 1, draws=a.steps * a.batch_size,
                                   position_sha256=sample_hash.hexdigest()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fixed", "additive", "multiplicative", "spectral", "spectral-exact", "gain", "gain-asymmetric", "spectral-asymmetric", "spectral-diagnostic"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--beta", type=float)
    p.add_argument("--gain", type=float, default=3.)
    p.add_argument("--randomize-sign", action="store_true")
    p.add_argument("--replay")
    p.add_argument("--granularity", choices=["global", "matrix"], default="global")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--validation-microbatch", type=int, help="Inference-only microbatch for development loss")
    p.add_argument("--schedule", choices=["constant", "linear", "cosine", "exponential"], default="constant")
    p.add_argument("--end-factor", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--aux-lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--val-size", type=int, default=256)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--model", default=LLAMA)
    p.add_argument("--model-revision")
    p.add_argument("--task", choices=data.TRAIN_TASKS, default="gsm8k")
    p.add_argument("--prompt-format", choices=["auto", "plain"], default="auto",
                   help="Use plain Question/Answer prompts for the original GSM8K protocol")
    p.add_argument("--dataset-revision")
    p.add_argument("--train-size", type=int, help="Cap the seeded training pool after splitting")
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-best", action="store_true")
    p.add_argument("--checkpoint-dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--switch-after", type=int, help="Number of completed updates before switching")
    p.add_argument("--switch-lr", type=float, help="Exact Muon rate on the first post-switch update")
    p.add_argument("--reset-muon-momentum", action="store_true")
    a = p.parse_args()
    if a.reset_muon_momentum and (a.switch_after is None or a.mode != "fixed"):
        p.error("Momentum reset requires a fixed-mode switch")
    if (a.switch_after is None) != (a.switch_lr is None):
        p.error("Provide both switch arguments")
    if a.switch_after is not None and not (0 < a.switch_after < a.steps and
            math.isfinite(a.switch_lr) and a.switch_lr > 0 and
            a.schedule == "constant" and not a.warmup_steps):
        p.error("Switch requires an interior update, positive finite rate and constant schedule without warmup")
    if min(a.steps, a.eval_every, a.batch_size, a.microbatch, a.val_size, a.max_length) < 1:
        p.error("step counts, batch sizes, validation size and context length must be positive")
    if a.train_size is not None and a.train_size < 1:
        p.error("--train-size must be positive")
    if a.validation_microbatch is not None and a.validation_microbatch < 1:
        p.error("--validation-microbatch must be positive")
    if not 0 <= a.end_factor <= 1 or not 0 <= a.warmup_steps < a.steps:
        p.error("Require end-factor in [0,1] and warmup-steps in [0,steps)")
    if a.randomize_sign and a.mode != "spectral-asymmetric":
        p.error("Randomized signs require spectral-asymmetric")
    if a.schedule == "exponential" and a.end_factor <= 0:
        p.error("Exponential schedule requires positive end-factor")
    if a.replay and (a.mode != "fixed" or a.granularity != "global" or a.schedule != "constant" or a.warmup_steps or a.switch_after is not None):
        p.error("Replay requires fixed global mode without other schedules")
    if a.mode != "fixed" and (a.schedule != "constant" or a.warmup_steps):
        p.error("External schedules are fixed-mode baselines; do not combine them with HD")
    if a.model_revision is None:
        a.model_revision = LLAMA_REVISION if a.model == LLAMA else GEMMA.get(a.model, "main")
    if a.dataset_revision is None:
        a.dataset_revision = "main" if a.model == LLAMA and a.task == "gsm8k" else data.REVISIONS[a.task]
    if a.beta is None:
        a.beta = {"fixed": 0, "additive": .001, "multiplicative": .02, "spectral": .75, "spectral-exact": .75, "gain": .75, "gain-asymmetric": .75, "spectral-asymmetric": .75, "spectral-diagnostic": .75}[a.mode]
    log = Log(a.output, dict(vars(a), ns_steps=5, muon_momentum=.95,
                             weight_decay=0, auxiliary_betas=[.9, .95], torch_version=torch.__version__))
    try:
        train(a, log)
    except BaseException as error:
        log.status("failed", error=str(error), error_type=type(error).__name__)
        raise
    log.status("complete")


if __name__ == "__main__":
    main()
