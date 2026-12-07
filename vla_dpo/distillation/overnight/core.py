"""Shared FPL input, sampling, and differentiable command-pair implementation."""

from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from contextlib import nullcontext
from unittest.mock import patch
import os
from pathlib import Path
import h5py
import torch
from torch.utils.data import default_collate
from torch.utils.checkpoint import checkpoint
from distillation.data import sha
from distillation.policy import SOURCE, DATA, STATS, EMA, draw, native, build_prompt
from distillation.overnight.design import TASK, conditions


def assets():
    farm = os.environ.get("FARM_ROOT")
    return (
        (Path(farm) / "policy-local", Path(farm).parent / "pudding_grid_329")
        if farm
        else (SOURCE, DATA)
    )


def load():
    source, _ = assets()
    assert (
        sha(source / "trainable_weights.safetensors") == EMA
        and sha(source / "fpl_train_stats.json") == STATS
    )
    model, info = native.load_policy(source, "cuda")
    model.cuda().eval()
    names = list(model.trainable_parameters())
    model.requires_grad_(False)
    assert (
        model.policy.config.num_inference_steps == 10
        and model.settings.chunk_size == 16
    )
    assert model.settings.vlm_lora_rank == model.settings.vlm_lora_alpha == 16
    return (
        model,
        info,
        names,
        native.make_preprocessor(model, source / "fpl_train_stats.json"),
        native.make_postprocessor(model, source / "fpl_train_stats.json"),
    )


def active(model, names):
    params = {
        k: p
        for k, p in model.named_parameters()
        if k in names and ".language_model." in k and ".lora_" in k
    }
    assert len(params) == 252 and sum(p.numel() for p in params.values()) == 19611648
    for p in params.values():
        p.requires_grad_(True)
    assert set(model.trainable_parameters()) == set(params)
    return params


def numeric(c):
    return build_prompt(TASK, list(native.AXES), [0.9 * v for v in c], 1)


def decode(frames):
    by_episode = defaultdict(list)
    for i, f in enumerate(frames):
        by_episode[f["path"], f["group"]].append((i, f["frame"]))
    _, data = assets()

    def load_ep(args):
        (path, group), rows = args
        result = []
        with h5py.File(data / path) as file:
            obs = file[group]["obs"]
            for i, t in rows:
                item = native.inference_item(
                    *(
                        obs[k][t]
                        for k in (
                            "agentview_rgb",
                            "eye_in_hand_rgb",
                            "joint_states",
                            "gripper_states",
                        )
                    ),
                    224,
                )
                result.append((i, item))
        return result

    with ThreadPoolExecutor(4) as pool:
        return [
            item
            for i, item in sorted(
                v for group in pool.map(load_ep, by_episode.items()) for v in group
            )
        ]


def infer_batch(model, pre, items, texts, noises, *, gradient=False):
    batch = pre(
        default_collate([dict(o, task=t) for o, t in zip(items, texts, strict=True)])
    )
    assert not batch[native.INFERENCE_KEYS[-1]].all(dim=1).any()
    b = {k: batch[k].cuda() for k in native.INFERENCE_KEYS}
    return infer_prepared(model, b, noises, gradient=gradient)


def infer_prepared(model, b, noise, *, gradient=False):
    ctx = nullcontext() if gradient else torch.no_grad()
    with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
        if not gradient:
            return model.policy.predict_action_chunk(b, noise=noise).float()
        # Unwrap only LeRobot's no_grad sampler decorator. Its actual ten native denoising steps,
        # prefix KV cache, attention masks and time steps stay identical to predict_action_chunk.
        model.eval()
        p = model.policy
        core = model.pi05_model
        imgs, masks = p._preprocess_images(b)
        step_fn = core.denoise_step

        def recompute(*, prefix_pad_masks, past_key_values, x_t, timestep):
            def one(x):
                return step_fn(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    x_t=x,
                    timestep=timestep,
                )

            return checkpoint(one, x_t, use_reentrant=False)

        with patch.object(core, "denoise_step", recompute):
            return (
                type(core)
                .sample_actions.__wrapped__(
                    core,
                    imgs,
                    masks,
                    b[native.INFERENCE_KEYS[-2]],
                    b[native.INFERENCE_KEYS[-1]],
                    noise=noise,
                )[..., :7]
                .float()
            )


def teacher_batch(model, pre, items, frames, batch, *, extra_seed=0):
    words = [numeric(c) for f in frames for c in conditions(f["context"])]
    obs = [o for o in items for _ in range(8)]
    noise = torch.cat([draw(f["seed"] + extra_seed).expand(8, -1, -1) for f in frames])
    out = [
        infer_batch(
            model, pre, obs[i : i + batch], words[i : i + batch], noise[i : i + batch]
        ).cpu()
        for i in range(0, len(words), batch)
    ]
    return torch.cat(out).reshape(len(frames), 8, 16, 7)


def aux_loss(model, pre, item, texts, seed, teacher):
    batch = pre(default_collate([dict(item, task=t) for t in texts]))
    b = {k: batch[k].cuda() for k in native.INFERENCE_KEYS}
    noise = draw(seed).expand(2, -1, -1).contiguous()
    # Two requests constitute one pair. Recompute denoiser activations in backward.
    result = infer_prepared(model, b, noise, gradient=True)
    target = teacher.cuda()
    return (
        (result[0, 1:9] - result[1, 1:9]) - (target[0, 1:9] - target[1, 1:9])
    ).square().mean(), result
