"""Numerical regressions for the paper's normalization and value-path rules."""
import os
import unittest
from unittest.mock import patch

import torch
from ours.model import Model
from ours import model as attr_model
from ours import attribution as attr
from ours.verify_completeness import check_completeness


class AttributionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.env = patch.dict(os.environ, {
            'TRACE_HEADS': '2', 'TRACE_LAYERS': '2',
            'TRACE_NO_SOFTMAX': 'true', 'TRACE_FFN': 'true'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def fixture(self, dtype=torch.float64):
        model = Model(input_dim=4, feature_dim=8, hidden_size=16,
                      window_size=3, length=10, device='cpu').to(dtype).eval()
        # Non-constant gamma exercises the output-axis scaling of the LN Jacobian.
        with torch.no_grad():
            model.message_passing.adj.copy_(torch.randn_like(model.message_passing.adj))
            for module in model.modules():
                if isinstance(module, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
                    module.weight.uniform_(.3, 1.7)
                    module.bias.uniform_(-.2, .2)
        x = torch.randn(2, 10, 4, dtype=dtype)
        mask = (torch.rand_like(x) > .3).to(dtype)
        mask[:, 0] = 1
        time = torch.arange(10, dtype=dtype)[:, None].expand(-1, 2)
        return model, x * mask, mask, time

    def test_layernorm_jacobian_matches_autograd(self):
        norm = torch.nn.LayerNorm(6).double()
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([.2, .8, 1.1, -.7, 1.5, 2.]))
        x = torch.randn(6, dtype=torch.float64)
        expected = torch.autograd.functional.jacobian(norm, x)
        torch.testing.assert_close(attr._layernorm_jacobian(x, norm), expected,
                                   rtol=1e-12, atol=1e-12)

    def test_groupnorm_jvp_and_vjp_include_time(self):
        norm = torch.nn.GroupNorm(2, 6).double()
        with torch.no_grad():
            norm.weight.uniform_(.3, 1.8)
            norm.bias.uniform_(-.4, .4)
        x = torch.randn(2, 5, 6, dtype=torch.float64, requires_grad=True)
        direction = torch.randn_like(x)
        cotangent = torch.zeros_like(x)
        cotangent[:, 0] = torch.randn(2, 6, dtype=x.dtype)
        forward = lambda a: norm(a.transpose(1, 2)).transpose(1, 2)
        expected_vjp = torch.autograd.grad(forward(x), x, cotangent)[0]
        _, expected_jvp = torch.autograd.functional.jvp(forward, x, direction)
        self.assertGreater(expected_vjp[:, 1:].abs().max().item(), 1e-3)
        torch.testing.assert_close(attr._groupnorm_vjp(cotangent, x, norm), expected_vjp)
        torch.testing.assert_close(attr._groupnorm_jvp(direction, x, norm), expected_jvp)

    def test_independent_completeness_against_model_forward(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                args = self.fixture(dtype)
                result = check_completeness(*args)
                self.assertTrue(result['passed'], result)
                C, bias, z = attr.exact_decomposition(*args)
                Cr, _, zr = attr.exact_decomposition(*args, bias_mode='residual')
                self.assertEqual(C.dtype, dtype)
                self.assertEqual(bias.dtype, dtype)
                torch.testing.assert_close(C, Cr)
                torch.testing.assert_close(z, zr)

    def test_corrupted_graph_backward_fails_independent_check(self):
        args = self.fixture()
        wrong = lambda model, cache, g: torch.einsum('btnd,kn->btkd', g, model.message_passing.adj)
        with patch.object(attr, '_backprop_message_passing', wrong):
            result = check_completeness(*args)
            self.assertFalse(result['passed'])
            self.assertGreater(result['max_absolute_gap'], 1e-5)
            # Residual recovery hides the same error by changing its bias.
            C, bias, z = attr.exact_decomposition(*args, bias_mode='residual')
            torch.testing.assert_close(C.sum((1, 2)) + bias, z)

    def test_signal_attention_groups_the_variables_of_one_time_step(self):
        # Changing every variable at one time step must change the output token
        # of that time step only, and the tokens must stay in time order.
        torch.manual_seed(3)
        layer = attr_model.SignalAttentionLayer(8, max_len=4).double().eval()
        x = torch.randn(2, 4, 8, 6, dtype=torch.float64)            # [B, N, D, L]
        base, weights = layer(x)
        self.assertEqual(base.shape, (2, 6, 8))
        self.assertEqual(weights.shape, (2, 6, 4, 4))
        for t in range(6):
            moved = x.clone()
            moved[:, :, :, t] += torch.randn(2, 4, 8, dtype=torch.float64)
            changed = (layer(moved)[0] - base).abs().amax(dim=(0, 2)) > 1e-9
            self.assertEqual(changed.nonzero().flatten().tolist(), [t])
        # Reference: attention over the N tokens of each time step, written out.
        tokens = (x + layer.position_encoding().unsqueeze(-1)).permute(0, 3, 1, 2)
        q, k, v = layer.query(tokens), layer.key(tokens), layer.value(tokens)
        ref_w = torch.softmax(q @ k.transpose(-1, -2) / 8 ** 0.5, dim=-1)
        torch.testing.assert_close(base, (ref_w @ v).sum(dim=2))

    def test_retention_decay_is_gamma_to_the_elapsed_steps(self):
        layer = attr_model.RetentionLayer(8, num_heads=2, no_softmax=True).double()
        with torch.no_grad():
            layer.gamma_logit.copy_(torch.tensor([0.0, 2.0], dtype=torch.float64))
        D = layer.decay_matrix(5, 'cpu', torch.float64)
        gamma = torch.sigmoid(layer.gamma_logit)
        for t in range(5):
            for j in range(t + 1):
                torch.testing.assert_close(D[:, t, j], gamma ** (t - j))
        # The decay is live: the output depends on gamma, and step t never reads j > t.
        x = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
        out, weights = layer(x)
        grad = torch.autograd.grad(out.sum(), layer.gamma_logit)[0]
        self.assertGreater(grad.abs().min().item(), 1e-8)
        self.assertEqual(weights.triu(diagonal=1).abs().max().item(), 0.0)

    def test_measurement_level_credit(self):
        model, x, mask, time = self.fixture()
        C, bias, z = attr.exact_decomposition(model, x, mask, time)
        Ci, bias_i, _ = attr.exact_decomposition(model, x, mask, time, target='imputed')
        self.assertEqual(C[mask == 0].abs().max().item(), 0.0)     # credit only on measurements
        self.assertGreater(Ci[mask == 0].abs().max().item(), 1e-6)  # imputed entries carried credit before
        torch.testing.assert_close(C.sum((1, 2)), Ci.sum((1, 2)))    # the total is unchanged
        torch.testing.assert_close(bias, bias_i)
        torch.testing.assert_close(C.sum((1, 2)) + bias, z)

    def test_softmax_ablation_and_no_ffn(self):
        with patch.dict(os.environ, TRACE_NO_SOFTMAX='false', TRACE_FFN='false'):
            self.assertTrue(check_completeness(*self.fixture())['passed'])

    def test_invalid_modes_and_unsupported_variants_fail_explicitly(self):
        args = self.fixture()
        with self.assertRaises(ValueError):
            attr.exact_decomposition(*args, bias_mode='typo')
        with self.assertRaises(ValueError):
            attr.exact_decomposition(*args, target='typo')
        args[0].predictor.layers[0].use_rmsnorm = True
        with self.assertRaises(NotImplementedError):
            attr.exact_decomposition(*args)


if __name__ == '__main__':
    unittest.main()
