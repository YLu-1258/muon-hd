import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.launch_four_task_search import COARSE, FINE, HD, make_plan, settings, training_command


class FourTaskSearchTests(unittest.TestCase):
    def test_plan_has_full_matching_portfolios_and_no_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = make_plan(Path(folder))
        self.assertEqual(len(plan['candidates']), 240)
        for task in ('gsm8k', 'math', 'mmlu', 'race'):
            for seed in (1, 2, 3):
                subset = [c for c in plan['candidates'] if c['task']==task and c['seed']==seed]
                fixed = {c['rate'] for c in subset if c['family']=='fixed'}
                hd = {c['rate'] for c in subset if c['family']=='hd'}
                self.assertEqual(fixed, set(FINE))
                self.assertEqual(hd, set(HD))
                self.assertTrue(set(COARSE) <= fixed & hd)
                self.assertEqual({c['config']['steps'] for c in subset}, {120 if task=='gsm8k' else 250})
        check = subprocess.check_output([sys.executable, '-c',
            'import sys; import scripts.launch_four_task_search; '
            'assert "torch" not in sys.modules; assert "transformers" not in sys.modules; print("ok")'], text=True)
        self.assertEqual(check.strip(), 'ok')

    def test_constants_are_checked_but_not_sent_as_unsupported_flags(self):
        cfg = settings('math', 1, 'hd', .000125)
        command = training_command(cfg, Path('/tmp/test-training-output'))
        self.assertEqual(cfg['ns_steps'], 5)
        self.assertNotIn('--ns-steps', command)
        self.assertEqual(command[command.index('--beta')+1], '0.75')
        self.assertNotIn('--smoke', command)


if __name__ == '__main__':
    unittest.main()
