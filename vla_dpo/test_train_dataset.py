import json
import os
from importlib.util import find_spec
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from openpi_pilot import FlowInputs, flow_error
from train_dataset import Pair, compact_observation, stage_episodes, batch_loss, loss_from_scores, load_manifest, save_state, score_sides, train, validate


class DatasetTrainingTest(unittest.TestCase):
    def test_compaction_keeps_partially_visible_positions_and_order(self):
        images = [torch.full((2, 1), i) for i in range(3)]
        masks = [torch.tensor(x) for x in ([True, True], [False, False], [True, False])]
        tokens = torch.arange(8).reshape(2, 4)
        visible = torch.tensor([[True, False, True, False], [False, False, False, True]])
        imgs, kept, ids, active, _ = compact_observation((images, masks, tokens, visible, None))
        torch.testing.assert_close(imgs, [images[0], images[2]])
        torch.testing.assert_close(kept, [masks[0], masks[2]])
        torch.testing.assert_close(ids, tokens[:, [0, 2, 3]])
        torch.testing.assert_close(active, visible[:, [0, 2, 3]])

    def test_staging_partial_epoch_and_validation(self):
        from train_dataset import epoch_order
        rows = [Pair(str(i), "train", {"chosen": f"{i}.h5::/a", "rejected": "shared.h5::/b"})
                for i in range(7)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in [f"{i}.h5" for i in range(7)] + ["shared.h5"]:
                (root / name).write_bytes(name.encode())
            dest = root / "scratch"
            dest.mkdir()
            train = rows[:6]
            files, size = stage_episodes(train, rows[6:], root, dest, 2, 42, 1, 2, True)
            expected = {f"{i}.h5" for i in epoch_order(train, 42, 0)[2:4]} | {"shared.h5", "6.h5"}
            self.assertEqual({p.name for p in dest.iterdir()}, expected)
            self.assertEqual((files, size), (len(expected), sum(len(n) for n in expected)))
            self.assertTrue(all((dest / n).read_bytes() == n.encode() for n in expected))

    def test_interrupted_write_keeps_previous_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            save_state(path, {"step": 1})
            with patch("train_dataset.torch.save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_state(path, {"step": 2})
            self.assertEqual(torch.load(path, weights_only=True), {"step": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_manifest_preserves_pairs_and_prevents_split_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dpo").mkdir()
            manifest = root / "dpo/pairs.jsonl"
            row = dict(pair_id="p1", mission="task", start_id="0", split="train", prompt="move fast",
                       chosen={"path": "episodes/chosen.hdf5", "group": "/data/demo_7"},
                       rejected={"path": "episodes/other.hdf5", "group": "data/demo_2"})
            manifest.write_text(json.dumps(row))
            pairs, _ = load_manifest(root)
            self.assertEqual(pairs[0].record["chosen"], "episodes/chosen.hdf5::/data/demo_7")
            self.assertEqual(pairs[0].record["observation_timing"], "post_action")
            with manifest.open("a") as f:
                f.write("\n" + json.dumps(dict(row, pair_id="p2", split="validation")))
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                load_manifest(root)

    def test_shared_features_match_full_forwards_and_gradients(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action_out_proj = torch.nn.Linear(4, 32)

            def _preprocess_observation(self, obs, *, train):
                return obs + torch.rand_like(obs)

            def forward(self, obs, actions, noise, time):
                features = self._preprocess_observation(obs, train=True) * time[:, None, None]
                return (self.action_out_proj(features) - (noise - actions)).square()

        reference, tuned = Model().requires_grad_(False), Model()
        obs = torch.ones(2, 10, 4)
        actions = torch.ones(2, 10, 32)
        sides = [FlowInputs(obs, actions * i, torch.zeros_like(actions), torch.tensor([.2, .7]), 42+i)
                 for i in range(4)]
        with patch.object(reference, "forward", wraps=reference.forward) as forward:
            packed = score_sides(reference, tuned.action_out_proj, sides, compact=False)
            self.assertEqual(forward.call_count, 1)
        serial = [torch.cat([flow_error(model, side) for side in sides[start::2]])
                  for model in (tuned, reference) for start in (0, 1)]
        torch.testing.assert_close(packed, tuple(serial))
        self.assertFalse(packed[2].requires_grad)
        from dpo import dpo_loss
        ties = torch.tensor([False, True])
        packed_loss, margins = dpo_loss(*packed, beta=.1, ties=ties)
        serial_loss, expected = dpo_loss(*serial, beta=.1, ties=ties)
        torch.testing.assert_close(margins, expected)
        parameters = tuple(tuned.parameters())
        torch.testing.assert_close(torch.autograd.grad(packed_loss, parameters),
                                   torch.autograd.grad(serial_loss, parameters))

    def test_versioned_manifest_winners_and_ties(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = root / "dpo/ceb52dc4394c"
            version.mkdir(parents=True)
            manifest = version / "pairs.jsonl"
            row = dict(mission="m", start_id="s", split="train", Nprompt="Go faster",
                       trajectory_a=dict(path="a.h5", group="/data/a"),
                       trajectory_b=dict(path="b.h5", group="/data/b"))
            rows = [dict(row, pair_id=str(i), label=y) for i, y in enumerate((1, 0, .5))]
            manifest.write_text("\n".join(map(json.dumps, rows)))
            pairs, digest = load_manifest(root)
            a, b = "a.h5::/data/a", "b.h5::/data/b"
            self.assertEqual([(p.record["chosen"], p.record["rejected"], p.is_tie) for p in pairs],
                             [(a, b, False), (b, a, False), (a, b, True)])
            self.assertTrue(all(p.record["prompt"] == "Go faster" for p in pairs))
            (root / "dpo/pairs.jsonl").touch()
            with self.assertRaisesRegex(ValueError, "select one"):
                load_manifest(root)
            relative = manifest.relative_to(root)
            self.assertEqual(load_manifest(root, relative), (pairs, digest))
            for bad in (True, None, 0.25, "0.5"):
                manifest.write_text(json.dumps(dict(rows[0], label=bad)))
                with self.assertRaisesRegex(ValueError, "invalid A/B label"):
                    load_manifest(root, relative)

    def test_ties_have_symmetric_loss_and_restore_zero_margin(self):
        rows = [Pair(str(i), "train", {}, True) for i in range(3)]
        x = torch.tensor([-2., 0., 2.], requires_grad=True)
        def scorer(batch):
            m = x[[int(row.pair_id) for row in batch]]
            z = torch.zeros_like(m)
            return z, m, z, z
        loss, _ = batch_loss(rows, scorer, 1.)
        expected = (torch.nn.functional.softplus(x) + torch.nn.functional.softplus(-x)).mean() / 2
        torch.testing.assert_close(loss, expected)
        grad, = torch.autograd.grad(loss, x)
        self.assertGreater(grad[2].item(), 0)
        torch.testing.assert_close(grad, -grad.flip(0))
        stats = validate(rows, scorer, 1., 2)
        self.assertIsNone(stats["positive_margin_fraction"])
        self.assertAlmostEqual(stats["tie_mean_abs_margin"], 4 / 3)
        mixed = [Pair("0", "train", {}), rows[1], rows[2]]
        stats = validate(mixed, scorer, 1., 2)
        self.assertEqual((stats["ties"], stats["positive_margin_fraction"]), (2, 0.))
        mixed_loss = torch.nn.functional.binary_cross_entropy_with_logits(x, torch.tensor([1., .5, .5]))
        self.assertAlmostEqual(stats["loss"], mixed_loss.item(), places=6)

    def test_winner_only_head_gradient_matches_decisive_winner_mse(self):
        head = torch.nn.Linear(2, 1)
        inputs = torch.tensor([[1., 2.], [-1., 3.], [2., -2.]])
        winner = head(inputs).flatten().square()
        loser = head(-inputs).flatten().square()
        reference = torch.zeros_like(winner)
        for ties in ([False, True, False], [True, True, True]):
            rows = [Pair(str(i), "train", {}, tie) for i, tie in enumerate(ties)]
            loss, _ = loss_from_scores(rows, (winner, loser, reference, reference),
                                       0.1, 0.3, dpo_weight=0.0)
            decisive = ~torch.tensor(ties)
            expected = 0.3 * winner[decisive].sum() / decisive.sum().clamp_min(1)
            observed_grad = torch.autograd.grad(loss, tuple(head.parameters()), retain_graph=True)
            expected_grad = torch.autograd.grad(expected, tuple(head.parameters()), retain_graph=True)
            torch.testing.assert_close(loss, expected)
            for actual, required in zip(observed_grad, expected_grad):
                torch.testing.assert_close(actual, required, rtol=0, atol=0)

    def test_average_after_pairwise_loss_and_partial_validation_batch(self):
        def scorer(batch):
            x = torch.tensor([float(row.pair_id) for row in batch])
            z = torch.zeros_like(x)
            return z, x, z, z
        values = [-2, 1, 4]
        rows = [Pair(str(i), "train", {}) for i in values]
        loss, margins = batch_loss(rows, scorer, 1.)
        torch.testing.assert_close(margins, torch.tensor(values, dtype=torch.float32))
        expected = sum(batch_loss([i], scorer, 1.)[0].item() for i in rows) / len(rows)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        stats = validate(rows, scorer, 1., batch_size=2)
        self.assertAlmostEqual(stats["loss"], expected, places=6)
        self.assertAlmostEqual(stats["positive_margin_fraction"], 2 / 3)

    def test_resume_through_partial_batch_and_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dpo").mkdir()
            (root / "model.safetensors").write_bytes(b"fixture")
            manifest = root / "dpo/pairs.jsonl"
            rows = []
            for i, split in enumerate(["train"] * 3 + ["validation", "test"]):
                rows.append(dict(pair_id=str(i), mission="toy", start_id=str(i), split=split, prompt="go",
                                 chosen=dict(path=f"{i}.h5", group="/a"),
                                 rejected=dict(path=f"{i}.h5", group="/b")))
            manifest.write_text("\n".join(map(json.dumps, rows)))
            model = torch.nn.Module()
            model.action_out_proj = torch.nn.Linear(1, 1)
            bundle = SimpleNamespace(_model=model)
            config = SimpleNamespace(model=SimpleNamespace(action_horizon=10))
            args = SimpleNamespace(root=root, checkpoint=root, output=root / "whole", device="cpu",
                                   batch_size=2, epochs=2, chunks=1, seed=3, beta=.1, lr=.01,
                                   resume=False, stop_after=None, manifest=None)
            import numpy as np
            rng = np.random.default_rng(42)
            visits = []
            def load(row, *args):
                visits.append((row.pair_id, torch.is_grad_enabled()))
                return SimpleNamespace(prompt="go", chosen=int(row.pair_id) + 1.0, rejected=0.), rng

            def scores(model, head, sides):
                x = torch.tensor(sides[::2]).unsqueeze(1)
                pc = head(x).square().flatten()
                rc = model.action_out_proj(x).square().flatten()
                return pc, torch.zeros_like(pc), rc, torch.zeros_like(rc)

            tracking_uri = (root / "mlruns").as_uri() if find_spec("mlflow") else ""
            with patch.dict(os.environ, MLFLOW_TRACKING_URI=tracking_uri), \
                    patch("train_dataset.load_bundle", return_value=(config, bundle)), \
                    patch("train_dataset.load_pair", side_effect=load), \
                    patch("train_dataset.prepare", side_effect=lambda side, *args: side), \
                    patch("train_dataset.score_sides", side_effect=scores), redirect_stdout(io.StringIO()):
                train(args)
                control = torch.load(args.output / "last.pt", weights_only=True)
                expected_visits = visits.copy()
                self.assertCountEqual(expected_visits, 2 * [(str(i), True) for i in range(3)]
                                      + 2 * [("3", False)])
                visits.clear()
                args.output, args.stop_after = root / "resumed", 1
                train(args)
                original_run = torch.load(args.output / "last.pt", weights_only=True)["mlflow_run_id"]
                args.resume, args.stop_after = True, None
                train(args)
                resumed = torch.load(args.output / "last.pt", weights_only=True)
                self.assertEqual(visits, expected_visits)
                self.assertEqual(resumed["step"], 4)
                if tracking_uri:
                    from mlflow import MlflowClient
                    self.assertTrue(original_run)
                    self.assertEqual(resumed["mlflow_run_id"], original_run)
                    client = MlflowClient(tracking_uri)
                    history = client.get_metric_history(original_run, "loss")
                    self.assertEqual(sorted(m.step for m in history), [1, 2, 3, 4])
                    self.assertEqual(client.get_run(original_run).data.metrics["training_pairs"], 6)
                self.assertEqual(resumed["metrics"], control["metrics"])
                torch.testing.assert_close(resumed["head"], control["head"], rtol=0, atol=0)
                manifest.write_text(manifest.read_text() + "\n")
                with self.assertRaisesRegex(ValueError, "configuration changed"):
                    train(args)
