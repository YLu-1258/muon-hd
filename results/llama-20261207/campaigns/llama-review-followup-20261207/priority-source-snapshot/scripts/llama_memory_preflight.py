"""Stress the actual 1B optimizer at the full 1,024-token context."""
import json
import torch
from transformers import AutoModelForCausalLM
from experiments.llama.train import supervised_loss
from experiments.llama.optim import Muon

model = AutoModelForCausalLM.from_pretrained(
    'Llama-3.2-checkpoints/Llama-3.2-1B', dtype=torch.float32, attn_implementation='sdpa').cuda()
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
excluded = {id(model.get_input_embeddings().weight), id(model.get_output_embeddings().weight)}
matrices = [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and id(p) not in excluded]
ids = {id(p) for n, p in matrices}
opt = Muon(matrices, .002, 'multiplicative', .5, 'global')
aux = torch.optim.AdamW([p for p in model.parameters() if id(p) not in ids],
                       lr=2e-5, betas=(.9, .95), weight_decay=0)
for step in range(3):
    model.zero_grad(set_to_none=True)
    tokens = torch.randint(100, 10000, (1, 1024), device='cuda')
    labels = tokens.clone()
    labels[:, :32] = -100
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = supervised_loss(model, tokens, torch.ones_like(tokens), labels)
    loss.backward()
    opt.step()
    aux.step()
    torch.cuda.synchronize()
    print(json.dumps(dict(step=step, loss=loss.item(),
        max_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        max_reserved_gib=torch.cuda.max_memory_reserved()/2**30)), flush=True)
