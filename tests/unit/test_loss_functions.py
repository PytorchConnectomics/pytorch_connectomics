"""Test loss functions."""

import unittest

import torch
import torch.nn.functional as F

from connectomics.models.losses import create_loss


class TestLossFunctions(unittest.TestCase):
    """Test PyTorch loss functions."""

    def test_binary_overlap_and_focal_gradients(self):
        x = torch.tensor([[[0.0, -1.0, 0.75]]], requires_grad=True)
        y = torch.tensor([[[0.0, 1.0, 0.0]]])
        p = x.sigmoid()
        tp, fp, fn = (p * y).sum(), (p * (1 - y)).sum(), ((1 - p) * y).sum()
        dice = 1 - (2 * tp + 1e-5) / (p.sum() + y.sum() + 1e-5)
        tversky = 1 - (tp + 1e-5) / (tp + 0.3 * fp + 0.7 * fn + 1e-5)
        ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
        focal = (ce * (p - y).square()).mean()
        for name, options, expected in (
            ("DiceLoss", {}, dice),
            ("GeneralizedDiceLoss", {}, dice),
            ("TverskyLoss", {"alpha": 0.3, "beta": 0.7}, tversky),
            ("FocalLoss", {}, focal),
            ("DiceCELoss", {}, dice + ce.mean()),
            ("DiceFocalLoss", {}, dice + focal),
        ):
            with self.subTest(name=name):
                if name != "FocalLoss":
                    options["sigmoid"] = True
                loss = create_loss(name, **options)(x, y)
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(loss, x),
                    torch.autograd.grad(expected, x, retain_graph=True),
                )

    def test_soft_cldice_binary_probabilities(self):
        """Soft clDice in binary mode should accept probability tensors."""
        loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=3)
        pred = torch.rand(2, 1, 4, 8, 8)
        target = (torch.rand(2, 1, 4, 8, 8) > 0.5).float()

        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss >= 0.0)

    def test_soft_cldice_multi_excludes_background(self):
        """Soft clDice in multi mode should use foreground classes only."""
        loss_fn = create_loss("SoftClDiceLoss", mode="multi", num_iters=2)

        logits = torch.randn(1, 3, 4, 8, 8)
        pred = torch.softmax(logits, dim=1)
        labels = torch.randint(0, 3, (1, 4, 8, 8))
        target = F.one_hot(labels, num_classes=3).movedim(-1, 1).float()

        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss >= 0.0)

    def test_soft_cldice_rejects_logits_without_activation(self):
        """Soft clDice should fail fast on logits when no activation is requested."""
        loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=1, validate_inputs=True)
        logits = torch.randn(1, 1, 4, 8, 8)
        target = (torch.rand(1, 1, 4, 8, 8) > 0.5).float()

        with self.assertRaisesRegex(ValueError, "must be probabilities in \\[0, 1\\]"):
            _ = loss_fn(logits, target)

    def test_soft_cldice_accepts_logits_with_sigmoid(self):
        """Soft clDice should support logits when sigmoid=True."""
        loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=2, sigmoid=True)
        logits = torch.randn(1, 1, 4, 8, 8)
        target = (torch.rand(1, 1, 4, 8, 8) > 0.5).float()

        loss = loss_fn(logits, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss >= 0.0)

    def test_soft_cldice_clamp_probabilities_allows_out_of_range_inputs(self):
        """Clamping should tolerate out-of-range values when validate_inputs is enabled."""
        loss_fn = create_loss(
            "SoftClDiceLoss",
            mode="binary",
            num_iters=1,
            clamp_probabilities=True,
            validate_inputs=True,
        )
        pred = torch.randn(1, 1, 4, 8, 8) * 3.0  # outside [0, 1]
        target = (torch.randn(1, 1, 4, 8, 8) * 2.0) + 0.5

        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss >= 0.0)

    def test_soft_cldice_backward_produces_finite_gradients(self):
        """Soft clDice should backpropagate finite gradients."""
        loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=2, sigmoid=True)
        logits = torch.randn(2, 1, 4, 8, 8, requires_grad=True)
        target = (torch.rand(2, 1, 4, 8, 8) > 0.5).float()

        loss = loss_fn(logits, target)
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))

    def test_soft_cldice_weight_channel_routing(self):
        """Soft clDice should handle weight maps with full channel count in multi mode."""
        loss_fn = create_loss("SoftClDiceLoss", mode="multi", num_iters=1)

        pred = torch.softmax(torch.randn(1, 3, 4, 8, 8), dim=1)
        labels = torch.randint(0, 3, (1, 4, 8, 8))
        target = F.one_hot(labels, num_classes=3).movedim(-1, 1).float()
        weight = torch.rand(1, 3, 4, 8, 8)

        loss = loss_fn(pred, target, weight=weight)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss >= 0.0)

    def test_soft_cldice_weight_single_channel_broadcast(self):
        """Soft clDice should broadcast a single-channel weight map."""
        loss_fn = create_loss("SoftClDiceLoss", mode="multi", num_iters=1)

        pred = torch.softmax(torch.randn(1, 3, 4, 8, 8), dim=1)
        labels = torch.randint(0, 3, (1, 4, 8, 8))
        target = F.one_hot(labels, num_classes=3).movedim(-1, 1).float()
        weight = torch.rand(1, 1, 4, 8, 8)

        loss = loss_fn(pred, target, weight=weight)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss >= 0.0)

    def test_soft_cldice_perfect_prediction_is_zero(self):
        """Identical binary prediction and target should give zero loss even with smooth=1.0."""
        loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=3, smooth=1.0)
        target = torch.zeros(1, 1, 8, 8, 8)
        target[:, :, 2:6, 2:6, 2:6] = 1.0

        loss = loss_fn(target, target)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_soft_cldice_non_unit_weight_stays_bounded(self):
        """Non-unit spatial weights should weight voxels linearly without producing negative loss."""
        loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=3, smooth=1.0)
        target = torch.zeros(1, 1, 8, 8, 8)
        target[:, :, 2:6, 2:6, 2:6] = 1.0

        for scale in (0.5, 2.0, 5.0):
            weight = torch.full_like(target, scale)
            loss = loss_fn(target, target, weight=weight)
            self.assertAlmostEqual(loss.item(), 0.0, places=6)

        pred = torch.zeros_like(target)
        pred[:, :, 3:7, 3:7, 3:7] = 1.0
        weighted_loss = loss_fn(pred, target, weight=torch.full_like(target, 5.0))
        self.assertGreaterEqual(weighted_loss.item(), 0.0)
        self.assertLessEqual(weighted_loss.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
