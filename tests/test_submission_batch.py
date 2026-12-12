import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import launch_four_task_search as study
from scripts.report_submission_batch import contrast


class SubmissionTests(unittest.TestCase):
    def test_evaluation_waits_for_training_and_resume_skips_completed_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / 'train.done'
            results = root / 'score.done'
            train = dict(name='train', output=str(root/'training'), config={}, kind='training',
                         command=[sys.executable,'-c',f'from pathlib import Path; Path({str(marker)!r}).touch()'])
            ev = dict(name='eval/train', output=str(root/'evaluation'), task='race', kind='evaluation',
                      command=[sys.executable,'-c',f'from pathlib import Path; assert Path({str(marker)!r}).is_file(); Path({str(results)!r}).touch()'])
            with patch.object(study, 'completed', side_effect=lambda *args:marker.exists()), \
                 patch.object(study, 'valid_eval', side_effect=lambda *args:results.exists()):
                def run():
                    study.queue(root,[train],[''],'submission',after_training={'train':ev})
                run()
                self.assertTrue(results.exists())
                run()
                results.unlink()
                run()
            events=study.rows(root/'events.jsonl')
            self.assertEqual([e['job'] for e in events if e['state']=='complete'],['train','eval/train','eval/train'])

    def test_paired_analysis_rejects_mismatched_batches(self):
        row=dict(task='race', seed=4, split='same', samples='first', checkpoint='run', validation=.31, accuracy=73)
        with self.assertRaises(ValueError):
            contrast([row],[dict(row,samples='second')])
        d=contrast([row],[dict(row,validation=.30,accuracy=74)])[0]
        self.assertAlmostEqual(d['loss_delta'],.01)
        self.assertEqual(d['accuracy_delta_pp'],-1)
