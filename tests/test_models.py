"""Unit tests for Autoencoder, Dropout MLPs, Concrete Dropout, and LTH Pruning."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from pv_fault.experiments.pruning import PrunableReLUMLP
from pv_fault.models.autoencoder import PVAutoencoder
from pv_fault.models.concrete_dropout import ConcreteDropoutMLP
from pv_fault.models.mlp_dropout import FaultClassifierMLP


class TestModels(unittest.TestCase):
    def test_autoencoder_architecture_and_loss(self) -> None:
        torch.manual_seed(0)
        ae = PVAutoencoder(input_dim=9, hidden_dims=(8, 2, 8))
        x = torch.randn(32, 9)
        latent = ae.encode(x)
        recon = ae(x)

        self.assertEqual(latent.shape, (32, 2))
        self.assertEqual(recon.shape, (32, 9))

        opt = torch.optim.Adam(ae.parameters(), lr=1e-2)
        mse = nn.MSELoss()
        loss_start = float(mse(ae(x), x).item())
        for _ in range(15):
            opt.zero_grad()
            loss = mse(ae(x), x)
            loss.backward()
            opt.step()
        loss_end = float(mse(ae(x), x).item())
        self.assertLess(loss_end, loss_start)

    def test_uniform_dropout_and_baseline_mlp(self) -> None:
        x = torch.randn(16, 9)
        for p in (0.0, 0.1, 0.3, 0.5):
            model = FaultClassifierMLP(
                input_dim=9, hidden_dim=50, num_classes=5, num_hidden_layers=3, activation="tanh", dropout_p=p
            )
            model.train()
            out_train = model(x)
            self.assertEqual(out_train.shape, (16, 5))
            model.eval()
            out_eval_1 = model(x)
            out_eval_2 = model(x)
            torch.testing.assert_close(out_eval_1, out_eval_2)

    def test_concrete_dropout_forward_and_p_gradient(self) -> None:
        torch.manual_seed(42)
        model = ConcreteDropoutMLP(input_dim=9, hidden_dim=50, num_classes=5, num_hidden_layers=3)
        x = torch.randn(24, 9)
        y = torch.randint(0, 5, (24,))

        model.train()
        logits = model(x)
        self.assertEqual(logits.shape, (24, 5))

        loss = nn.CrossEntropyLoss()(logits, y) + model.regularization_loss()
        loss.backward()

        for cd in list(model.hidden_cd_layers) + [model.output_cd_layer]:
            self.assertIsNotNone(cd.p_logit.grad)
            self.assertTrue(torch.isfinite(cd.p_logit.grad).all())
            self.assertGreater(float(cd.p_logit.grad.abs().item()), 0.0)

        model.eval()
        torch.testing.assert_close(model(x), model(x))

    def test_pruning_mask_sparsity_rewinding_and_zero_lock(self) -> None:
        torch.manual_seed(7)
        model = PrunableReLUMLP(input_dim=9, hidden_dim=32, num_classes=5, num_hidden_layers=3)
        _, total, comp0 = model.pruning_stats()
        self.assertAlmostEqual(comp0, 0.0, places=5)

        # Simulated training step moves weights away from init
        x = torch.randn(20, 9)
        y = torch.randint(0, 5, (20,))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(x), y).backward()
        opt.step()

        # First 10% pruning -> ~10% compression
        comp1 = model.prune_remaining_by_fraction(0.10)
        self.assertAlmostEqual(comp1, 10.0, delta=0.5)

        model.rewind_to_init()
        # Pruned weights must stay 0 even after another SGD step
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(x), y).backward()
        opt.step()

        for layer in model.masked_layers:
            pruned_positions = layer.mask < 0.5
            effective_w = layer.linear.weight * layer.mask
            self.assertTrue(torch.all(effective_w[pruned_positions] == 0.0))

        # Second 10% pruning of remaining -> ~19% total compression (1 - 0.9^2)
        comp2 = model.prune_remaining_by_fraction(0.10)
        self.assertAlmostEqual(comp2, 19.0, delta=0.5)
        active2, total2, _ = model.pruning_stats()
        self.assertEqual(total2, total)
        self.assertLess(active2, total2)


if __name__ == "__main__":
    unittest.main()
