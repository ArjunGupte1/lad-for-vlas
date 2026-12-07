import math
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from dpo import (
    TinyVelocityPredictor, TrajectoryChunks, dpo_loss, offline_training_step,
    trajectory_errors,
)
from trajectory_reader import RecordedTrajectory, read_pair
from openpi_pilot import FlowInputs, flow_error, libero_example


class PairwiseLossTest(unittest.TestCase):
    def test_matching_policy_and_reference(self):
        chosen = torch.tensor([0.3, 1.2])
        rejected = torch.tensor([0.8, 0.4])
        loss, margin = dpo_loss(chosen, rejected, chosen, rejected, beta=2.0)
        torch.testing.assert_close(margin, torch.zeros_like(chosen))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)

    def test_hand_example_and_swapped_pair(self):
        chosen, rejected, ref_chosen, ref_rejected = (
            torch.tensor([x]) for x in (0.7, 0.9, 1.0, 1.0)
        )
        loss, margin = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=1)
        swapped_loss, swapped_margin = dpo_loss(
            rejected, chosen, ref_rejected, ref_chosen, beta=1
        )
        torch.testing.assert_close(margin, torch.tensor([0.2]))
        torch.testing.assert_close(swapped_margin, -margin)
        self.assertAlmostEqual(loss.item(), 0.5981, places=4)
        self.assertAlmostEqual(swapped_loss.item(), 0.7981, places=4)

    def test_mean_of_pair_losses(self):
        loss, margin = dpo_loss(
            torch.tensor([0.7, 0.6]), torch.tensor([0.9, 0.4]),
            torch.tensor([1.5, 1.0]), torch.tensor([1.0, 1.2]), beta=2,
        )
        torch.testing.assert_close(margin, torch.tensor([0.7, -0.4]))
        expected = (math.log1p(math.exp(-1.4)) + math.log1p(math.exp(0.8))) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_gradient_step_favors_chosen(self):
        chosen = torch.tensor([1.0], requires_grad=True)
        rejected = torch.tensor([1.0], requires_grad=True)
        ref = torch.tensor([1.0])
        loss, margin = dpo_loss(chosen, rejected, ref, ref, beta=1)
        loss.backward()
        with torch.no_grad():
            chosen -= 0.1 * chosen.grad
            rejected -= 0.1 * rejected.grad
            updated_loss, updated_margin = dpo_loss(chosen, rejected, ref, ref, beta=1)
        self.assertLess(chosen.item(), ref.item())
        self.assertGreater(rejected.item(), ref.item())
        self.assertGreater(updated_margin.item(), margin.item())
        self.assertLess(updated_loss.item(), loss.item())


class OfflineTrainingTest(unittest.TestCase):
    def test_errors_average_chunks_within_each_trajectory(self):
        class EchoNoisyAction(torch.nn.Module):
            def forward(self, prompts, observations, noisy_actions, times):
                return noisy_actions

        # With unit noise the target is action - 1 and the prediction is
        # 1 + time * (action - 1). The two pairs must remain separate.
        actions = torch.tensor([[1., 5.], [3., 9.]])[:, :, None, None]
        chunks = TrajectoryChunks(
            observations=torch.zeros(2, 2, 1), actions=actions, noise=torch.ones_like(actions),
            times=torch.tensor([[0.25, 0.5], [0.5, 0.25]]),
        )
        model = EchoNoisyAction()
        errors, ref_errors = trajectory_errors(model, deepcopy(model), ["low", "high"], chunks)
        # Chunk errors are [1, 1] and [0, 25], respectively.
        expected = torch.tensor([1., 12.5])
        torch.testing.assert_close(errors, expected)
        torch.testing.assert_close(ref_errors, expected)

    def test_one_cpu_step_on_fixed_pair(self):
        prompts = ["Put the dish in the sink. Keep it low."]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            policy = TinyVelocityPredictor(prompts, observation_dim=3, horizon=4, action_dim=2)
        reference = deepcopy(policy).requires_grad_(False)
        original_weights = deepcopy(reference.state_dict())
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        generator = torch.Generator().manual_seed(17)

        def sample_side():
            return TrajectoryChunks(
                observations=torch.randn(1, 2, 3, generator=generator),
                actions=torch.randn(1, 2, 4, 2, generator=generator),
                noise=torch.randn(1, 2, 4, 2, generator=generator),
                times=torch.rand(1, 2, generator=generator),
            )

        chosen, rejected = sample_side(), sample_side()
        loss, margin = offline_training_step(
            policy, reference, optimizer, prompts, chosen, rejected, beta=1
        )
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertEqual(margin.item(), 0.)
        with torch.no_grad():
            pc, rc = trajectory_errors(policy, reference, prompts, chosen)
            pr, rr = trajectory_errors(policy, reference, prompts, rejected)
            updated_loss, updated_margin = dpo_loss(pc, pr, rc, rr, beta=1)
        self.assertGreater(updated_margin.item(), margin.item())
        self.assertLess(updated_loss.item(), loss.item())
        for name, parameter in reference.named_parameters():
            self.assertIsNone(parameter.grad)
            self.assertTrue(torch.equal(parameter, original_weights[name]), name)
        print(f"CPU pair loss {loss.item():.6f} -> {updated_loss.item():.6f}, "
              f"margin {margin.item():.6f} -> {updated_margin.item():.6f}")


class TrajectoryReaderTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.record = {
            "prompt": "Put the dish in the sink. Keep it low.",
            "chosen": "mission.hdf5::data/demo_3",
            "rejected": "mission.hdf5::data/demo_8",
        }
        with h5py.File(self.root / "mission.hdf5", "w") as f:
            for name, base in (("demo_3", 10), ("demo_8", 80)):
                episode = f.create_group("data/" + name)
                steps = np.arange(5) + base
                episode.attrs["num_samples"] = len(steps)
                episode["actions"] = np.column_stack((steps, -steps)).astype("float32")
                obs = episode.create_group("obs")
                obs["state"] = np.arange(base, base + 6)[:, None]  # includes terminal state
                obs["image"] = np.broadcast_to(steps[:, None, None, None], (5, 2, 2, 3)).astype("uint8")

    def read(self, horizon, chunks):
        return read_pair(self.record, horizon=horizon, chunks=chunks, base_dir=self.root,
                         rng=np.random.default_rng(31))

    def test_both_episodes_align_through_last_valid_start(self):
        pair = self.read(horizon=3, chunks=3)
        self.assertEqual(pair.prompt, self.record["prompt"])
        for side, base in (("chosen", 10), ("rejected", 80)):
            trajectory = getattr(pair, side)
            self.assertEqual(trajectory.reference, self.record[side])
            self.assertCountEqual(trajectory.starts.tolist(), [0, 1, 2])
            for i, start in enumerate(trajectory.starts):
                first = base + start
                window = np.arange(first, first + 3)
                np.testing.assert_array_equal(trajectory.actions[i], np.column_stack((window, -window)))
                np.testing.assert_array_equal(trajectory.observations["state"][i], [first])
                np.testing.assert_array_equal(trajectory.observations["image"][i],
                                              np.full((2, 2, 3), first, dtype="uint8"))
            self.assertEqual(trajectory.observations["image"].dtype, np.uint8)

    def test_exact_horizon_and_short_episode_in_another_file(self):
        with h5py.File(self.root / "other.hdf5", "w") as f:
            episode = f.create_group("data/demo_3")
            episode["actions"] = np.full((3, 2), 100.)
            episode.create_group("obs")["state"] = np.ones((3, 1))
        self.record["rejected"] = "other.hdf5::data/demo_3"
        rejected = self.read(horizon=3, chunks=2).rejected
        np.testing.assert_array_equal(rejected.starts, [0, 0])
        np.testing.assert_array_equal(rejected.actions, np.full((2, 3, 2), 100.))
        with self.assertRaisesRegex(ValueError, "3 action steps cannot fill horizon 4"):
            self.read(horizon=4, chunks=2)

    def test_reject_misaligned_observation_stream(self):
        with h5py.File(self.root / "mission.hdf5", "r+") as f:
            f["data/demo_8/obs/short_state"] = np.ones((4, 1))
        with self.assertRaisesRegex(ValueError, "obs/short_state length"):
            self.read(horizon=2, chunks=1)

    def test_post_action_recording_uses_preceding_observation(self):
        self.record["observation_timing"] = "post_action"
        side = self.read(horizon=2, chunks=3).chosen
        self.assertCountEqual(side.starts.tolist(), [1, 2, 3])
        np.testing.assert_array_equal(side.observations["state"][:, 0] + 1, side.actions[:, 0, 0])
        np.testing.assert_array_equal(side.observations["image"][:, 0, 0, 0] + 2, side.actions[:, 1, 0])


class OpenPIScoringTest(unittest.TestCase):
    def test_score_and_gradient_exclude_padding(self):
        actions = torch.full((2, 10, 32), 100.)
        actions[..., :7] = 2
        actions.requires_grad_()
        inputs = FlowInputs(None, actions, torch.zeros_like(actions), torch.ones(2), seed=3)

        def model(observation, actions, noise, time):
            self.assertEqual(actions.shape[-1], 32)
            return actions.square()

        error = flow_error(model, inputs)
        self.assertEqual(error.item(), 4)
        error.backward()
        self.assertTrue((actions.grad[..., :7] > 0).all())
        self.assertEqual(actions.grad[..., 7:].count_nonzero().item(), 0)

    def test_both_cameras_match_across_recorders(self):
        raw = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        wrist = raw + 32
        canonical = (raw[::-1, ::-1], wrist[::-1, ::-1])
        for images, options in [
            (canonical, {}),  # MotionGen and local_scene
            ((raw[::-1], wrist[::-1]), {"flip_images_horizontal": True}),  # PolicyEval
            ((raw, wrist), {"rotate_images": True}),
        ]:
            obs = {"state": np.zeros((1, 8)), "agentview_rgb": images[0][None],
                   "eye_in_hand_rgb": images[1][None]}
            side = RecordedTrajectory("episode", np.array([0]), obs, np.zeros((1, 10, 7)))
            example = libero_example(side, 0, "move", **options)
            np.testing.assert_array_equal(example["observation/image"], canonical[0])
            np.testing.assert_array_equal(example["observation/wrist_image"], canonical[1])

    def test_replays_augmentation_and_preserves_caller_rng(self):
        class AugmentedForward(torch.nn.Module):
            def forward(self, observation, actions, noise, time):
                return (actions + torch.rand_like(actions) - noise * time[:, None, None]).square()

        devices = ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if torch.backends.mps.is_available():
            devices.append("mps")

        def rng_states():
            states = [torch.get_rng_state(), *torch.cuda.get_rng_state_all()]
            if "mps" in devices:
                states.append(torch.mps.get_rng_state())
            return states

        for device in devices:
            with self.subTest(device=device):
                actions = torch.ones(2, 10, 32, device=device, requires_grad=True)
                times = torch.tensor([0.3, 0.7], device=device)
                inputs = FlowInputs(None, actions, actions.detach(), times, seed=23)
                before = rng_states()
                error = flow_error(AugmentedForward(), inputs)
                self.assertTrue(torch.equal(error, flow_error(AugmentedForward(), inputs)))
                for original, current in zip(before, rng_states()):
                    self.assertTrue(torch.equal(original, current))
                error.backward()
                self.assertTrue(torch.isfinite(actions.grad).all())
