"""One fixed-pair DPO update on π₀.₅ using the LIBERO input adapter."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import gc
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from dpo import apply_dpo_update, dpo_loss
from trajectory_reader import RecordedTrajectory, read_pair, read_trajectory


LIBERO_ACTION_DIM = 7


@dataclass
class FlowInputs:
    observation: object
    actions: torch.Tensor
    noise: torch.Tensor
    times: torch.Tensor
    seed: int


def libero_example(side: RecordedTrajectory, index: int, prompt: str, rotate_images=False,
                   *, flip_images_horizontal=False):
    """Map recorded LIBERO fields to OpenPI's pre-normalization policy interface."""
    obs = side.observations
    if "state" in obs:
        state = obs["state"][index]
    else:
        # LIBERO demonstration format: XYZ + axis-angle, then the two finger positions.
        state = np.concatenate((obs["ee_states"][index], obs["gripper_states"][index]))
    actions = side.actions[index]
    if state.shape != (8,) or actions.ndim != 2 or actions.shape[1] != LIBERO_ACTION_DIM:
        raise ValueError("the LIBERO adapter expects an 8-D end-effector/gripper state and 7-D actions")
    if rotate_images and flip_images_horizontal:
        raise ValueError("choose only one camera transform")

    def camera(key, demo_key):
        image = obs[key if key in obs else demo_key][index]
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"{key} must be an HWC uint8 RGB image")
        if rotate_images:
            return np.ascontiguousarray(image[::-1, ::-1])
        if flip_images_horizontal:
            return np.ascontiguousarray(image[:, ::-1])
        return image

    return {
        "observation/image": camera("image", "agentview_rgb"),
        "observation/wrist_image": camera("wrist_image", "eye_in_hand_rgb"),
        "observation/state": state.astype(np.float32),
        "actions": actions.astype(np.float32),
        "prompt": prompt,
    }


@contextmanager
def scoring_rng(device, seed):
    """Replay OpenPI's implicit device RNG without reseeding any other backend."""
    state = torch.Generator(device=device).manual_seed(seed).get_state()
    cpu = device.type == "cpu"
    with torch.random.fork_rng(devices=[] if cpu else [device], device_type=device.type):
        if cpu:
            torch.set_rng_state(state)
        else:
            getattr(torch, device.type).set_rng_state(state, device)
        yield


def prepare(side, prompt, bundle, device, seed, rotate_images=False, *, flip_images_horizontal=False):
    import jax
    from openpi.models.model import Observation

    examples = [bundle._input_transform(libero_example(side, i, prompt, rotate_images,
                                                       flip_images_horizontal=flip_images_horizontal))
                for i in range(len(side.starts))]
    batch = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=device), *examples)
    actions = batch.pop("actions").float()
    with scoring_rng(actions.device, seed):
        noise = bundle._model.sample_noise(actions.shape, device)
        times = bundle._model.sample_time(len(actions), device)
    return FlowInputs(Observation.from_dict(batch), actions, noise, times, seed)


def flow_error(model, inputs):
    # OpenPI forward applies random image augmentation even in eval mode. Replay
    # its RNG for both checkpoints and for every measurement on this fixed side.
    device = inputs.actions.device
    with scoring_rng(device, inputs.seed + 2):
        errors = model(inputs.observation, inputs.actions, noise=inputs.noise, time=inputs.times)
    if errors.shape != inputs.actions.shape:
        raise ValueError("OpenPI must return elementwise flow errors [chunks, horizon, action_dim]")
    # The LIBERO transform right-pads actions to the model width. Only the
    # first seven entries have demonstrated control targets.
    return errors[..., :LIBERO_ACTION_DIM].float().mean().reshape(1)


def load_bundle(checkpoint, device):
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"expected a converted PyTorch checkpoint in {checkpoint}")
    # OpenPI selects the task interface here; load_pytorch reads only the supplied weights.
    config = get_config("pi05_libero")
    config = replace(config, model=replace(config.model, pytorch_compile_mode=None))
    bundle = create_trained_policy(config, checkpoint, pytorch_device=str(device))
    if device.type == "cpu":
        # Native float32 matmul on Apple Silicon is much faster than the bf16 fallback.
        bundle._model.float()
    return config, bundle


def run_forward(episode, checkpoint, prompt, observation_timing="pre_action", device="cpu",
                predict_actions=False, rotate_images=False, flip_images_horizontal=False):
    """Score a captured action chunk, optionally sampling the model's own proposal."""
    device = torch.device(device)
    config, bundle = load_bundle(checkpoint, device)
    side = read_trajectory(episode, Path("."), config.model.action_horizon, 1,
                           np.random.default_rng(42), observation_timing)
    with torch.no_grad():
        inputs = prepare(side, prompt, bundle, device, 42, rotate_images,
                         flip_images_horizontal=flip_images_horizontal)
        error = flow_error(bundle._model, inputs)
        if not torch.isfinite(error).all():
            raise RuntimeError("nonfinite flow error")
        result = dict(device=str(device), prompt=prompt, start=int(side.starts[0]), model_input=list(inputs.actions.shape),
                      flow_mse=error.item())
        if predict_actions:
            example = libero_example(side, 0, prompt, rotate_images,
                                     flip_images_horizontal=flip_images_horizontal)
            example.pop("actions")
            actions = bundle.infer(example, noise=inputs.noise.cpu().numpy())["actions"]
            if actions.shape != side.actions.shape[1:] or not np.isfinite(actions).all():
                raise RuntimeError("invalid sampled action chunk")
            result["predicted_actions"] = actions.tolist()
    print(json.dumps(result), flush=True)


def run_pilot(pair_path, checkpoint, output, chunks=2, seed=42, rotate_images=False, device="cuda:0",
              flip_images_horizontal=False):
    from safetensors.torch import save_model

    if output.exists():
        raise FileExistsError(output)
    device = torch.device(device)
    record = json.loads(pair_path.read_text())
    flip_images_horizontal = flip_images_horizontal or record.get("flip_images_horizontal", False)
    config, bundle = load_bundle(checkpoint, device)
    pair = read_pair(record, base_dir=pair_path.parent, horizon=config.model.action_horizon,
                     chunks=chunks, rng=np.random.default_rng(seed))
    policy = bundle._model.eval()
    # Tune the float32 action output layer for this single-step pilot.
    policy.requires_grad_(False)
    policy.action_out_proj.requires_grad_(True)
    optimizer = torch.optim.SGD(policy.action_out_proj.parameters(), lr=1e-3)

    def prepare_pair(loaded):
        return [prepare(side, pair.prompt, loaded, device, seed + i, rotate_images,
                        flip_images_horizontal=flip_images_horizontal)
                for i, side in enumerate((pair.chosen, pair.rejected))]

    inputs = prepare_pair(bundle)
    with torch.no_grad():
        reference_errors = [flow_error(policy, side).detach() for side in inputs]

    def measure(model, sides):
        pc, pr = (flow_error(model, side) for side in sides)
        return dpo_loss(pc, pr, *reference_errors, beta=0.1)

    loss, before = measure(policy, inputs)
    torch.testing.assert_close(before, torch.zeros_like(before), rtol=0, atol=1e-6)
    grad_norm = apply_dpo_update(loss, optimizer)
    with torch.no_grad():
        updated_loss, after = measure(policy, inputs)
    if not torch.isfinite(after).all() or not (after > before).all():
        raise RuntimeError(f"fixed-pair margin failed to increase: {before.item()} -> {after.item()}")

    metrics = dict(loss_before=loss.item(), loss_after=updated_loss.item(),
                   margin_before=before.item(), margin_after=after.item(), grad_norm=grad_norm.item(),
                   chosen_starts=pair.chosen.starts.tolist(), rejected_starts=pair.rejected.starts.tolist())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        save_model(policy, str(staged / "model.safetensors"))
        shutil.copytree(checkpoint / "assets", staged / "assets")
        metadata = dict(config=config.name, model=asdict(config.model), base_checkpoint=str(checkpoint),
                        trainable="action_out_proj", pair=record, seed=seed, rotate_images=rotate_images,
                        flip_images_horizontal=flip_images_horizontal, metrics=metrics)
        (staged / "pilot.json").write_text(json.dumps(metadata, indent=2) + "\n")
        trained_head = deepcopy(policy.action_out_proj.state_dict())
        del optimizer, policy, bundle, loss, before
        gc.collect()
        _, restored = load_bundle(staged, device)
        with torch.no_grad():
            torch.testing.assert_close(restored._model.action_out_proj.state_dict(), trained_head,
                                       atol=0, rtol=0)
            _, restored_margin = measure(restored._model, prepare_pair(restored))
            torch.testing.assert_close(restored_margin, after, atol=1e-6, rtol=1e-5)
        staged.rename(output)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    forward = commands.add_parser("forward", help="score one local_scene.py capture")
    forward.add_argument("episode", help="recording.hdf5::data/demo_N")
    forward.add_argument("checkpoint", type=Path)
    forward.add_argument("--prompt", required=True)
    forward.add_argument("--observation-timing", choices=["pre_action", "post_action"], default="pre_action")
    forward.add_argument("--device", default="cpu")
    forward.add_argument("--predict-actions", action="store_true")
    forward.set_defaults(run=run_forward)
    pilot = commands.add_parser("train", help="update on one labeled pair")
    for key in ("pair_path", "checkpoint", "output"):
        pilot.add_argument(key, type=Path)
    pilot.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    pilot.add_argument("--chunks", type=int, default=2)
    for command in (forward, pilot):
        cameras = command.add_mutually_exclusive_group()
        cameras.add_argument("--rotate-images", action="store_true",
                             help="rotate raw simulator frames 180 degrees")
        cameras.add_argument("--flip-images-horizontal", action="store_true",
                             help="correct the cameras written by PeRM PolicyEval RolloutRecorder")
    pilot.set_defaults(run=run_pilot)
    args = vars(parser.parse_args())
    run = args.pop("run")
    run(**args)
