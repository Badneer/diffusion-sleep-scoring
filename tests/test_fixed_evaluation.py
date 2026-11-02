import io
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.data import ManifoldDataset
from src.model import FullConnectedScoreModel
from src.sde import VPSDE
from src.train import _evaluate_loss, _prepare_evaluation_data, train_diffusion_model


class FixedEvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        dataset = ManifoldDataset(torch.randn(21, 2))
        train, val = random_split(dataset, [16, 5], generator=torch.Generator().manual_seed(42))
        self.train = DataLoader(train, batch_size=4, shuffle=True)
        self.val = DataLoader(val, batch_size=4)
        self.sde = VPSDE(1, 0.01, 2)

    def test_preparation_is_independent_of_training_rng_and_batching(self):
        rng = torch.get_rng_state().clone()
        data = _prepare_evaluation_data(self.sde, self.train, 12345)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        torch.manual_seed(999)
        other = _prepare_evaluation_data(
            self.sde, DataLoader(self.train.dataset, batch_size=7, shuffle=True), 12345,
        )
        for key in ("X_t", "noise", "score", "time", "indices"):
            self.assertTrue(torch.equal(data[key], other[key]), key)
        changed = _prepare_evaluation_data(self.sde, self.train, 12346)
        self.assertFalse(torch.equal(data["noise"], changed["noise"]))

    def test_repeatability_targets_weighting_and_no_model_updates(self):
        model = FullConnectedScoreModel(2, hidden_dim=8, n_hidden_layers=1)
        data = _prepare_evaluation_data(self.sde, self.val, 12346)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        for train_score in (False, True):
            first = _evaluate_loss(model, data, nn.MSELoss(), "cpu", train_score, 4)
            second = _evaluate_loss(model, data, nn.MSELoss(), "cpu", train_score, 4)
            self.assertEqual(first, second)
            with torch.no_grad():
                prediction = model(data["X_t"], data["time"])
                expected = nn.MSELoss()(prediction, data["score" if train_score else "noise"])
            self.assertAlmostEqual(first, expected.item(), places=4)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_training_saves_cache_and_evaluation_does_not_consume_training_rng(self):
        model = FullConnectedScoreModel(2, hidden_dim=8, n_hidden_layers=1)
        # lr=0 leaves predictions fixed; losses must be identical between epochs.
        optimizer = torch.optim.Adam(model.parameters(), lr=0)
        # BatchNorm buffers also need to remain fixed for this particular check.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.momentum = 0
        checkpoint, cache = io.BytesIO(), io.BytesIO()
        _, train_losses, val_losses = train_diffusion_model(
            model, self.sde, self.train, optimizer, "cpu", 2, 10,
            val_dataloader=self.val, checkpoint_path=checkpoint,
            evaluation_path=cache,
        )
        self.assertEqual(train_losses[0], train_losses[1])
        self.assertEqual(val_losses[0], val_losses[1])
        cache.seek(0)
        saved = torch.load(cache, weights_only=True)
        self.assertEqual(saved["training"]["seed"], 12345)
        self.assertEqual(saved["validation"]["seed"], 12346)
        self.assertEqual(len(saved["training"]["time"]), 16)
        self.assertEqual(len(saved["validation"]["time"]), 5)


if __name__ == "__main__":
    unittest.main()
