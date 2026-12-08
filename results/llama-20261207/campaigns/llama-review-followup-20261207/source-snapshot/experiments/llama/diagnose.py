"""Teacher-forced final-answer loss on the same GSM8K sample as pilot evaluation."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.llama import data


@torch.inference_mode()
def run(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to(args.device).eval()
    if args.checkpoint:
        state = torch.load(args.checkpoint / "best.pt", map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(state)
        del state
    rows = data.load_rows("gsm8k", "test")
    indices = sorted(random.Random(17).sample(range(len(rows)), 256))[:64]
    records = []
    for index in indices:
        row = rows[index]
        prefix = tokenizer.encode(data.plain_prompt(row['question']), add_special_tokens=False)
        answer = tokenizer(row['answer'], add_special_tokens=False, return_offsets_mapping=True)
        response = answer['input_ids'] + [tokenizer.eos_token_id]
        ids = torch.tensor([prefix + response], device=args.device)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
        losses = torch.nn.functional.cross_entropy(logits[0], ids[0, 1:], reduction='none')
        begin = row['answer'].rfind('####')
        if begin < 0:
            raise ValueError('GSM8K reference has no final-answer field')
        # Include the #### marker and answer, excluding the terminal EOS.
        offsets = [j for j, (start, end) in enumerate(answer['offset_mapping']) if end > begin]
        response_loss = losses[len(prefix)-1:]
        field_loss = response_loss[offsets]
        records.append(dict(index=index, response_tokens=len(response),
                            response_loss_sum=response_loss.sum().item(),
                            final_answer_tokens=len(offsets), final_answer_loss_sum=field_loss.sum().item()))
    result = dict(model=args.model, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  sample_seed=17, sample_rule='first 64 of sorted 256-question evaluation sample',
                  field_definition='#### marker and final answer, excluding EOS', examples=records)
    for prefix in ('response', 'final_answer'):
        count = sum(r[f'{prefix}_tokens'] for r in records)
        result[f'{prefix}_tokens'] = count
        result[f'{prefix}_loss'] = sum(r[f'{prefix}_loss_sum'] for r in records) / count
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
