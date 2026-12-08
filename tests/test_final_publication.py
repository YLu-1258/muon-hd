import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import finalize_llama_results as final


class FinalPublicationTests(unittest.TestCase):
    def test_completion_requires_every_stage_and_both_campaigns(self):
        with tempfile.TemporaryDirectory() as folder:
            run=Path(folder)/'main';cosine=Path(folder)/'cosine'
            run.mkdir();cosine.mkdir()
            state={'state':'complete','stages':{'evaluation':{'state':'complete'}}}
            for p in (run,cosine):(p/'status.json').write_text(json.dumps(state))
            with patch.object(final,'RUN',run),patch.object(final,'COSINE',cosine):
                self.assertTrue(final.complete())
                state['stages']['evaluation']['state']='failed'
                (run/'status.json').write_text(json.dumps(state))
                self.assertFalse(final.complete())
                state['state']='running'
                (cosine/'status.json').write_text(json.dumps(state))
                self.assertFalse(final.complete())

    def test_changed_branch_prevents_any_publication(self):
        with patch.object(final,'git',return_value='different-branch') as git:
            with self.assertRaisesRegex(RuntimeError,'Branch changed'):final.finalize()
            git.assert_called_once_with('branch','--show-current')


if __name__=='__main__':unittest.main()
