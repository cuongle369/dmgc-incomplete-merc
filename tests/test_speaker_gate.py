import unittest
import numpy as np
import torch
from src.improved import ImprovedGraphNet
from src.protocol import fold_split, cpm_mask, test_masks, RATES, PATTERNS
from src.speaker_gate import ABLATIONS, MODEL_ABLATIONS, SpeakerGatedGraphNet, param_groups, shuffle_speakers


def masks8(n):
    return [torch.tensor([(bits >> i) & 1 for i in range(3)]).float().expand(n, -1) for bits in range(8)]


class SpeakerGateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_theta_equals_baseline_and_shares_initialization(self):
        for sites, extra in [(('graph', 'context'), 42), (('graph',), 36), (('context',), 6)]:
            torch.manual_seed(42)
            base = ImprovedGraphNet([7, 5, 9], 2, 2, 4, 'baseline_ls').eval()
            torch.manual_seed(42)
            gated = SpeakerGatedGraphNet([7, 5, 9], 2, 2, 4, sites).eval()
            for k, v in base.state_dict().items():
                self.assertTrue(torch.equal(v, gated.state_dict()[k]))
            self.assertEqual(sum(p.numel() for p in gated.parameters()) - sum(p.numel() for p in base.parameters()), extra)
            x = [torch.randn(6, w) for w in [7, 5, 9]]
            sp = torch.tensor([0, 1, 0, 0, 1, 1])
            for m in masks8(6):
                self.assertTrue(torch.allclose(base(x, m, sp)['logits'], gated(x, m, sp)['logits'], atol=1e-6))

    def test_speaker_dependence_and_masked_inputs(self):
        torch.manual_seed(0)
        model = SpeakerGatedGraphNet([7, 5, 9], 2, 3, 4).eval()
        with torch.no_grad():
            for t in model.speaker_theta:
                t.normal_(0, 2)
            model.speaker_theta_context.normal_(0, 2)
        x = [torch.randn(6, w) for w in [7, 5, 9]]
        sp = torch.tensor([0, 1, 0, 0, 1, 1])
        full = torch.ones(6, 3)
        self.assertFalse(torch.allclose(model(x, full, sp)['logits'], model(x, full, torch.zeros(6))['logits'], atol=1e-5))
        for m in masks8(6):
            out = model(x, m, sp)['logits']
            hidden = [torch.where(m[:, i, None].bool(), v, torch.full_like(v, float('nan'))) for i, v in enumerate(x)]
            self.assertTrue(torch.equal(out, model(hidden, m, sp)['logits']))
            self.assertTrue(torch.isfinite(out).all())

    def test_gate_learning_rate_group_and_gradients(self):
        model = SpeakerGatedGraphNet([7, 5, 9], 2, 3, 4)
        groups = param_groups(model, 1e-2)
        self.assertEqual(len(groups), 2)
        self.assertEqual(sum(p.numel() for p in groups[1]['params']), 42)
        x = [torch.randn(6, w) for w in [7, 5, 9]]
        model(x, torch.ones(6, 3), torch.tensor([0, 1, 0, 0, 1, 1]))['logits'].pow(2).mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in groups[1]['params']))

    def test_block_ablations(self):
        x = [torch.randn(6, w) for w in [7, 5, 9]]
        sp = torch.tensor([0, 1, 0, 0, 1, 1])
        full = torch.ones(6, 3)
        out = {}
        for ab in (None, *MODEL_ABLATIONS):
            torch.manual_seed(42)
            model = SpeakerGatedGraphNet([7, 5, 9], 2, 3, 4, ablation=ab).eval()
            with torch.no_grad():
                for t in model.speaker_theta:
                    t.normal_(0, 2)
                model.speaker_theta_context.normal_(0, 2)
            out[ab] = (model, {i: model(x, m, sp) for i, m in enumerate(masks8(6))})
            self.assertEqual(sum(p.numel() for p in model.parameters()),
                             sum(p.numel() for p in out[None][0].parameters()))
            for o in out[ab][1].values():
                self.assertTrue(torch.isfinite(o['logits']).all())
        ref = out[None][1][7]
        self.assertFalse(any(torch.allclose(ref['logits'], out[ab][1][7]['logits'], atol=1e-5) for ab in MODEL_ABLATIONS))
        # gamma: 0 / available / 0.5 * available
        for i in range(8):
            avail = out[None][1][i]['available'].float()
            self.assertTrue(torch.equal(out['local_only'][1][i]['gate'], torch.zeros(6)))
            self.assertTrue(torch.equal(out['context_only'][1][i]['gate'], avail))
            self.assertTrue(torch.equal(out['fixed_gate'][1][i]['gate'], 0.5 * avail))
        lo = out['local_only'][1][7]
        self.assertTrue(torch.allclose(lo['logits'], lo['local'].log_softmax(-1)))
        # no_graph: message-passing weights and graph gates are unused
        model, o = out['no_graph']
        with torch.no_grad():
            for l in range(2):
                for layer in (model.q[l], model.k[l], model.v[l]):
                    if l == 0:
                        layer.weight.zero_()
                model.speaker_theta[l].zero_()
        self.assertTrue(torch.allclose(model(x, full, sp)['logits'], o[7]['logits'], atol=1e-6))
        # one observed modality: without same-modality edges the graph has no edges, i.e. equals no_graph
        for i in (1, 2, 4):
            self.assertTrue(torch.allclose(out['no_same_modality'][1][i]['logits'], out['no_graph'][1][i]['logits'], atol=1e-6))
            self.assertFalse(torch.allclose(out[None][1][i]['logits'], out['no_graph'][1][i]['logits'], atol=1e-5))

    def test_shuffle_speakers(self):
        import train_speaker_gate
        self.assertEqual(train_speaker_gate.ABLATIONS, ABLATIONS)
        make = lambda: [{f'd{k}': dict(speakers=np.array([0, 1] * 6 + [2])) for k in range(4)} for _ in range(2)]
        a, b, orig = make(), make(), make()
        shuffle_speakers(a, 42); shuffle_speakers(b, 42)
        for pa, pb, po in zip(a, b, orig):
            for v in po:
                self.assertTrue(np.array_equal(pa[v]['speakers'], pb[v]['speakers']))
                self.assertTrue(np.array_equal(np.sort(pa[v]['speakers']), np.sort(po[v]['speakers'])))
        self.assertFalse(all(np.array_equal(a[0][v]['speakers'], orig[0][v]['speakers']) for v in orig[0]))

    def test_fold_split_and_fixed_test_masks(self):
        data = {f'Ses0{s}F_impro0{i}': dict(split='train' if s < 5 else 'test', n=4)
                for s in range(1, 6) for i in range(1, 9)}
        for fold in range(1, 6):
            d = fold_split({k: dict(v) for k, v in data.items()}, fold)
            test = [v for v in d if d[v]['split'] == 'test']
            self.assertTrue(test and all(int(v[3:5]) == fold for v in test))
            if fold == 5:  # keeps the repository's frozen split unchanged
                self.assertEqual({v: d[v]['split'] for v in d}, {v: data[v]['split'] for v in data})
            else:
                self.assertEqual(sum(d[v]['split'] == 'dev' for v in d), round(0.1 * 32))
        for r in RATES:
            np.random.seed(1)
            m = cpm_mask(3, 400, r)
            self.assertTrue((m.sum(1) > 0).all())
            self.assertAlmostEqual(1 - m.mean(), min(r, 2 / 3), delta=0.02)
        test = {f'Ses05F_impro0{i}': dict(n=5) for i in range(3)}
        a, b = test_masks(test, 5), test_masks(test, 5)
        self.assertEqual(len(a), len(RATES) + len(PATTERNS))
        self.assertTrue(all(np.array_equal(a[c][v], b[c][v]) for c in a for v in test))


if __name__ == '__main__':
    unittest.main()
