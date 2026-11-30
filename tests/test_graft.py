"""The graft must be provably inert before training and exactly exportable after."""
from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn as nn
    from megatronx.graft import (ComplexFFN, GatedGraftBlock, RealFFN,
                                 assert_parity, graft_summary,
                                 graft_upper_layers, logit_parity, set_lambda,
                                 to_real)
    HAVE_TORCH = True
except ImportError:  # judge quickstart may not install torch
    HAVE_TORCH = False

HIDDEN, INTER = 32, 64

if not HAVE_TORCH:
    raise unittest.SkipTest("torch not installed (pip install -e '.[graft]')")


class ToyMLP(nn.Module):
    """Stands in for Qwen's SwiGLU: three matrices, gated activation."""

    def __init__(self, hidden=HIDDEN, inter=INTER):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = ToyMLP()

    def forward(self, x):
        return x + self.mlp(x)


class ToyModel(nn.Module):
    def __init__(self, n_layers=4):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([ToyBlock() for _ in range(n_layers)])

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


class LambdaTest(unittest.TestCase):
    def test_lambda_zero_is_bitexact(self):
        torch.manual_seed(0)
        block = ToyBlock()
        x = torch.randn(5, HIDDEN)
        before = block(x)
        block.mlp = GatedGraftBlock(block.mlp, HIDDEN, INTER, lam_init=0.0)
        block.eval()
        after = block(x)
        self.assertEqual(assert_parity(before, after), 0.0)
        self.assertTrue(torch.equal(before, after))

    def test_lambda_ramp_changes_output_and_spares_the_body(self):
        torch.manual_seed(0)
        block = ToyBlock()
        frozen = block.mlp
        x = torch.randn(5, HIDDEN)
        before = block(x)
        block.mlp = GatedGraftBlock(frozen, HIDDEN, INTER, lam_init=0.4)
        block.train()
        after = block(x)
        self.assertGreater(logit_parity(before, after), 1e-6)
        after.sum().backward()
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))
        self.assertIsNotNone(block.mlp.graft.fc1.weight.grad)

    def test_gradient_reaches_graft_through_complex_weights(self):
        torch.manual_seed(0)
        block = GatedGraftBlock(ToyMLP(), HIDDEN, INTER, lam_init=1.0)
        block.train()
        out = block(torch.randn(3, HIDDEN))
        out.pow(2).mean().backward()
        grad = block.graft.fc1.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)


class ExportTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.ffn = ComplexFFN(HIDDEN, INTER)
        with torch.no_grad():
            self.ffn.phase.normal_(0, 0.3)
        self.x = torch.randn(4, HIDDEN)

    def test_real_export_matches_complex_function(self):
        real: RealFFN = to_real(self.ffn)
        diff = (self.ffn(self.x) - real(self.x)).abs().detach().max()
        self.assertLess(float(diff), 1e-5)

    def test_export_has_no_complex_tensors(self):
        real = to_real(self.ffn)
        self.assertFalse(any(p.is_complex() for p in real.parameters()))
        self.assertEqual(real.lin1.weight.shape, (2 * INTER, HIDDEN))
        # complex input to fc2 => block matrix, not a vertical stack
        self.assertEqual(real.lin2.weight.shape, (2 * HIDDEN, 2 * INTER))

    def test_activation_never_zeroes_a_unit(self):
        from megatronx.graft import complex_activation
        # A dead unit is the failure ArchD exists to prevent: even a deeply
        # negative pre-activation keeps non-zero magnitude.
        for value in (-30.0, -8.0, -1e-3, 0.0, 8.0):
            act = torch.complex(torch.full((HIDDEN,), value),
                                torch.zeros(HIDDEN))
            a = complex_activation(act, torch.zeros(HIDDEN))
            self.assertTrue(bool((a.abs() > 0).all()), value)

    def test_param_budget_is_reported(self):
        counts = self.ffn.param_count()
        self.assertGreater(counts["complex"], 0)
        self.assertEqual(counts["fp32_bytes"], 8 * counts["complex"] + 4 * counts["real"])


class GradientTest(unittest.TestCase):
    """Finite differences on the hand-written Wirtinger backward, with the
    phase treated as trainable (it is a Parameter in the graft)."""

    def setUp(self):
        torch.manual_seed(0)
        self.zr = torch.randn(3, 8, dtype=torch.float64)
        self.zi = torch.randn(3, 8, dtype=torch.float64)
        self.phi = torch.randn(8, dtype=torch.float64) * 0.2
        self.wr = torch.randn(3, 8, dtype=torch.float64)
        self.wi = torch.randn(3, 8, dtype=torch.float64)

    def loss(self, zr, zi, phi):
        from megatronx.graft import complex_activation
        a = complex_activation(torch.complex(zr, zi), phi)
        return (self.wr * a.real + self.wi * a.imag).sum()

    def test_gradients_match_finite_differences(self):
        zr = self.zr.clone().requires_grad_(True)
        zi = self.zi.clone().requires_grad_(True)
        phi = self.phi.clone().requires_grad_(True)
        self.loss(zr, zi, phi).backward()

        eps = 1e-6

        def check(tensor, grad, index, field):
            tensor = tensor.detach()
            def at(delta):
                copy = tensor.clone()
                copy[index] = copy[index] + delta
                args = {"zr": zr.detach(), "zi": zi.detach(), "phi": phi.detach()}
                args[field] = copy
                return float(self.loss(args["zr"], args["zi"], args["phi"]))
            numeric = (at(eps) - at(-eps)) / (2 * eps)
            self.assertAlmostEqual(float(grad[index]), numeric, places=4,
                                   msg=f"{field}[{index}]")

        # zr/zi are real leaves, so PyTorch hands back real gradients for
        # each; only the phase needs the complex-to-real reduction above.
        check(zr, zr.grad, (1, 3), "zr")
        check(zi, zi.grad, (2, 5), "zi")
        check(phi, phi.grad, (4,), "phi")

    def test_phase_gradient_is_not_none(self):
        from megatronx.graft import complex_activation
        z = torch.randn(2, 8, dtype=torch.complex64, requires_grad=True)
        phi = torch.zeros(8, requires_grad=True)
        complex_activation(z, phi).real.sum().backward()
        self.assertIsNotNone(phi.grad)
        self.assertGreater(float(phi.grad.abs().sum()), 0.0)

    def test_real_and_complex_activation_agree(self):
        from megatronx.graft import complex_activation, real_activation
        zr = torch.randn(4, 16)
        zi = torch.randn(4, 16)
        phi = torch.randn(16) * 0.5
        a = complex_activation(torch.complex(zr, zi), phi)
        ar, ai = real_activation(zr, zi, phi)
        self.assertLess(float((a.real - ar).abs().max()), 1e-6)
        self.assertLess(float((a.imag - ai).abs().max()), 1e-6)


class AttachTest(unittest.TestCase):
    def test_only_upper_blocks_are_grafted_and_body_is_frozen(self):
        torch.manual_seed(0)
        model = ToyModel(n_layers=4)
        x = torch.randn(3, HIDDEN)
        before = model(x)
        blocks = graft_upper_layers(model, n_layers=2, hidden=HIDDEN, inter=INTER)
        self.assertEqual(len(blocks), 2)
        self.assertIsInstance(model.model.layers[-1].mlp, GatedGraftBlock)
        self.assertNotIsInstance(model.model.layers[0].mlp, GatedGraftBlock)
        model.eval()
        self.assertEqual(assert_parity(before, model(x)), 0.0)
        summary = graft_summary(model)
        self.assertGreater(summary["params_trainable"], 0)
        self.assertLess(summary["params_trainable"], summary["params_total"])

    def test_widths_are_inferred_from_the_mlp(self):
        model = ToyModel(n_layers=2)
        blocks = graft_upper_layers(model, n_layers=1)
        self.assertEqual(blocks[0].graft.hidden, HIDDEN)
        self.assertEqual(blocks[0].graft.inter, INTER)

    def test_lambda_receives_gradient_at_zero(self):
        """The gate must not short-circuit during training, or a learned
        lambda can never leave 0.0 and the graft stays dead forever."""
        model = ToyModel(n_layers=1)
        block = graft_upper_layers(model, n_layers=1)[0]
        self.assertFalse(block.is_open())
        x = torch.randn(2, HIDDEN)
        block.train()
        out = block(x)
        loss = out.float().pow(2).sum()
        loss.backward()
        self.assertIsNotNone(block.lam.grad)
        self.assertNotEqual(float(block.lam.grad), 0.0)

    def test_zero_gate_is_still_exact_with_grad_enabled(self):
        model = ToyModel(n_layers=1)
        block = graft_upper_layers(model, n_layers=1)[0]
        x = torch.randn(2, HIDDEN)
        block.train()
        with torch.no_grad():
            base = block.frozen(x)
        self.assertTrue(torch.equal(block(x), base))

    def test_set_lambda_moves_every_gate(self):
        model = ToyModel(n_layers=2)
        blocks = graft_upper_layers(model, n_layers=1, hidden=HIDDEN, inter=INTER)
        set_lambda(blocks, 0.25)
        self.assertAlmostEqual(float(blocks[0].lam.detach()), 0.25, places=6)


class WidthMismatchTest(unittest.TestCase):
    """A graft narrower than the MLP it replaces is the T4 case (inter 1024 vs
    9728) and used to raise deep inside init_from_mlp."""

    def test_narrow_graft_keeps_leading_neurons(self):
        torch.manual_seed(0)
        mlp = ToyMLP()
        ffn = ComplexFFN(HIDDEN, 16)
        ffn.init_from_mlp(mlp)                           # used to raise
        want = 0.5 * (mlp.gate_proj.weight.detach() + mlp.up_proj.weight.detach())
        self.assertEqual(tuple(ffn.fc1.weight.shape), (16, HIDDEN))
        self.assertTrue(torch.equal(ffn.fc1.weight.real, want[:16].float()))
        self.assertTrue(torch.equal(ffn.fc2.weight.real,
                                    mlp.down_proj.weight.detach()[:, :16].float()))

    def test_wide_graft_zero_pads_the_extra_width(self):
        torch.manual_seed(0)
        mlp = ToyMLP()
        ffn = ComplexFFN(HIDDEN, 128)
        ffn.init_from_mlp(mlp)
        self.assertEqual(tuple(ffn.fc1.weight.shape), (128, HIDDEN))
        self.assertEqual(float(ffn.fc1.weight.real[INTER:].detach().abs().sum()), 0.0)
        self.assertEqual(float(ffn.fc2.weight.real[:, INTER:].detach().abs().sum()), 0.0)

    def test_matching_width_is_exact(self):
        torch.manual_seed(0)
        mlp = ToyMLP()
        ffn = ComplexFFN(HIDDEN, INTER)
        ffn.init_from_mlp(mlp)
        want = 0.5 * (mlp.gate_proj.weight.detach() + mlp.up_proj.weight.detach())
        self.assertTrue(torch.equal(ffn.fc1.weight.real, want.float()))


if __name__ == "__main__":
    unittest.main()
