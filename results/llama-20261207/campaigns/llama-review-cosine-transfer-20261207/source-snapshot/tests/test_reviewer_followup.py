import unittest

import torch

from experiments.llama.optim import Muon
from experiments.llama.train import scheduled_rate


class ReviewerFollowupTests(unittest.TestCase):
    def test_schedules_have_correct_endpoints_and_monotonicity(self):
        for kind in ('linear', 'cosine'):
            rates = [scheduled_rate(.002, t, 120, kind) for t in range(1, 121)]
            self.assertAlmostEqual(rates[0], .002)
            self.assertAlmostEqual(rates[-1], 0.)
            self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))
            warm = [scheduled_rate(.002, t, 120, kind, warmup=12) for t in range(1, 121)]
            self.assertAlmostEqual(warm[0], .002 / 12)
            self.assertAlmostEqual(warm[11], .002)
            self.assertAlmostEqual(warm[-1], 0.)
            self.assertTrue(all(a <= b for a, b in zip(warm[:11], warm[1:12])))
            self.assertTrue(all(a >= b for a, b in zip(warm[11:], warm[12:])))

    def test_constant_schedule_preserves_existing_rates(self):
        self.assertEqual([scheduled_rate(.002, t, 120) for t in range(1, 121)], [.002] * 120)

    def test_logged_hypergradient_recovers_rate_update(self):
        torch.manual_seed(42)
        for mode, beta in [('additive', 1e-5), ('multiplicative', .75)]:
            p = torch.nn.Parameter(torch.randn(4, 4))
            opt = Muon([('weight', p)], .002, mode, beta, 'global')
            p.grad = torch.randn_like(p)
            opt.step()
            self.assertFalse(opt.signals)
            previous = opt.rates()['global']
            p.grad = torch.randn_like(p)
            opt.step()
            signal = opt.signals['global']['value']
            expected = previous + beta * signal if mode == 'additive' else previous * (1 + beta * signal)
            self.assertAlmostEqual(opt.rates()['global'], expected)


if __name__ == '__main__':
    unittest.main()
