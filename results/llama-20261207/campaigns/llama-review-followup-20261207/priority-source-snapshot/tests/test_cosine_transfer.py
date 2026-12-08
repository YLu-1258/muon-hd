import json
import tempfile
import unittest
from pathlib import Path

from experiments.llama.cosine_transfer import pilot_point


class PilotProtocolTests(unittest.TestCase):
    def test_pilot_uses_only_declared_step_not_future_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rows = [dict(step=s, rates={'global':r}, update_seconds=s*2)
                    for s,r in [(20,.0018),(120,.0012)]]
            (path/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            point = pilot_point(path,20)
            self.assertEqual(point['rates']['global'],.0018)
            self.assertEqual(point['update_seconds'],40)
            with self.assertRaises(ValueError): pilot_point(path,10)


if __name__=='__main__': unittest.main()
