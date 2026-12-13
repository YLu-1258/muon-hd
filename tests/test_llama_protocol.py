import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from experiments.llama import data
from experiments.llama.campaign import training_args
from experiments.llama.train import supervised_loss


class LlamaProtocolTests(unittest.TestCase):
    def test_selective_loss_and_gradients_match_transformers(self):
        torch.manual_seed(7)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32,
            intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, tie_word_embeddings=True, attention_dropout=0.0))
        ids = torch.randint(0, 64, (2, 12))
        labels = ids.clone()
        labels[:, :4] = -100
        labels[1, -3:] = -100
        mask = torch.ones_like(ids)
        mask[1, -3:] = 0
        expected = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        expected.backward()
        gradients = {n: p.grad.clone() for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        actual = supervised_loss(model, ids, mask, labels)
        actual.backward()
        torch.testing.assert_close(actual, expected)
        for name, p in model.named_parameters():
            torch.testing.assert_close(p.grad, gradients[name], rtol=1e-4, atol=1e-6)

    def test_base_llama_prompts_and_answer_preservation(self):
        model = Path(os.environ.get('MUON_MODEL', 'Llama-3.2-checkpoints/Llama-3.2-1B')).expanduser()
        if not (model/'tokenizer.json').is_file():
            self.skipTest('Download the Llama base tokenizer to run this integration check')
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.assertFalse(tokenizer.chat_template)
        row = {'question': 'What is 2 + 2?', 'answer': '2 + 2 = 4. #### 4'}
        for mode in ('auto', 'plain'):
            self.assertEqual(data.example_text(tokenizer, 'gsm8k', row, mode), (row['question'], row['answer']))
        encoded = data.encode_example(tokenizer, row['question'], row['answer'], 128)
        self.assertEqual(encoded['labels'][-1], tokenizer.eos_token_id)
        self.assertIsNone(data.encode_example(tokenizer, row['question'], row['answer'], 4, drop_long=True))
        for task, row in [
            ('math', {'problem':'Compute 2+2', 'solution':r'\boxed{4}'}),
            ('mmlu', {'question':'Choose one', 'choices':['a','b','c','d'], 'answer':1}),
            ('race', {'article':'A passage', 'question':'Choose one', 'options':['a','b','c','d'], 'answer':'C'})]:
            self.assertEqual(data.example_text(tokenizer, task, row), data.prompt_and_answer(task, row))

    def test_campaign_accepts_local_model_revision(self):
        args = SimpleNamespace(model='Llama-3.2-checkpoints/Llama-3.2-1B', model_revision='local-sha256',
            steps=250, eval_every=2, microbatch=1, smoke=False)
        command = training_args(args, 'math')
        self.assertEqual(command[command.index('--model')+1], args.model)
        self.assertEqual(command[command.index('--model-revision')+1], args.model_revision)
        self.assertEqual(command[command.index('--batch-size')+1], '128')


if __name__ == '__main__':
    unittest.main()
