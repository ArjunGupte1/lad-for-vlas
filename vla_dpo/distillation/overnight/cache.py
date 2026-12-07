"""Persist lossless input observations and native teacher chunks in individually verified shards."""

from collections import defaultdict
import os
from pathlib import Path
import time
import sys
import numpy as np
import torch
from torch.utils.data import default_collate

from distillation.data import put, read, sha
from distillation.overnight.core import (
    decode,
    load,
    teacher_batch,
    native,
    EMA,
    STATS,
    numeric,
    infer_batch,
    draw,
)
from distillation.overnight.design import conditions, FLIPS, PHASES


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def run(root):
    d = read(root / "design.json")
    design_hash = sha(root / "design.json")
    frames = d["frames"]
    batch = read(root / "budget.json")["teacher_batch"]
    model, info, _, pre, post = load()
    torch.set_num_threads(2)
    started = time.monotonic()
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    all_parts = []
    signals = defaultdict(list)
    val = [i for i, f in enumerate(frames) if f["split"] == "validation"]
    # Two validation layouts, one frame of each phase per layout, additional seeds.
    multi = {
        next(i for i in val if frames[i]["start"] == s and frames[i]["phase"] == p)
        for s in d["starts"]
        for p in PHASES
    }
    # Discontinuous opening/closing trajectories can bifurcate under BF16 batch reduction.
    # Use native single-request generation for transition chunks and keep the surrounding
    # grasp/placement queries serial when the probe finds an unmatched gripper sign.
    probes = frames[: min(14, len(frames))]
    probes_obs = decode(probes)
    serial = teacher_batch(model, pre, probes_obs, probes, 1)
    batched = teacher_batch(model, pre, probes_obs, probes, batch)

    def transition(x):
        g = x[..., 6]
        return (g.amin(-1) < 0) & (g.amax(-1) > 0) | (g.abs().amin(-1) < 0.65)

    sign_diff = ((serial[..., 6] > 0) != (batched[..., 6] > 0)).any(-1)
    risky_phases = {
        probes[i]["phase"]
        for i in range(len(probes))
        if (sign_diff[i] & ~transition(batched[i])).any()
    }

    def corrected(items, fs, offset=0):
        z = teacher_batch(model, pre, items, fs, batch, extra_seed=offset)
        mask = transition(z)
        for i, f in enumerate(fs):
            if f["phase"] in risky_phases:
                mask[i] = True
            for c in torch.nonzero(mask[i], as_tuple=False).flatten().tolist():
                z[i, c] = infer_batch(
                    model,
                    pre,
                    [items[i]],
                    [numeric(conditions(f["context"])[c])],
                    draw(f["seed"] + offset),
                )[0].cpu()
        return z

    corrected_probe = corrected(probes_obs, probes)
    mismatch = (corrected_probe[..., 6] > 0) != (serial[..., 6] > 0)
    assert not mismatch.any()
    put(
        root / "batch-parity.json",
        dict(
            probes=len(probes) * 8,
            batch=batch,
            raw_sign_disagreements=int(
                (batched[..., 6].sign() != serial[..., 6].sign()).sum()
            ),
            corrected_sign_disagreements=int(mismatch.sum()),
            corrected_max_per_coord=(corrected_probe - serial)
            .abs()
            .reshape(-1, 7)
            .amax(0)
            .tolist(),
            risky_phases=sorted(risky_phases),
            policy="serial for crossing or low-confidence gripper chunks and residual audited phases; remaining native predictions batched",
        ),
    )
    for start in range(0, len(frames), 48):
        end = min(len(frames), start + 48)
        fs = frames[start:end]
        p = cache / f"shard-{start:05d}.npz"
        receipt = p.with_suffix(".json")
        if p.exists() and receipt.exists():
            rec = read(receipt)
            assert rec["design"] == design_hash and sha(p) == rec["sha256"]
        else:
            items = decode(fs)
            norm = corrected(items, fs)
            raw = post(norm.flatten(0, 1).cuda()).cpu().reshape_as(norm)
            # Audit one representative per command in every shard via native training normalization.
            roundtrip = pre(
                default_collate(
                    [dict(items[0], task="check", action=a) for a in raw[0]]
                )
            )["action"]
            torch.testing.assert_close(roundtrip, norm[0], atol=2e-5, rtol=0)
            arrays = dict(
                ids=np.arange(start, end),
                state=torch.stack([o["observation.state"] for o in items]).numpy(),
                physical=raw.numpy(),
                normalized=norm.numpy(),
                commands=np.asarray(
                    [conditions(f["context"]) for f in fs], dtype=np.int8
                ),
                seeds=np.array([f["seed"] for f in fs]),
            )
            for k in native.CAMERA_KEYS:
                x = torch.stack([it[k] for it in items])
                u = (x * 255).round().byte()
                assert torch.equal(u.float() / 255, x)
                arrays[k] = u.numpy()
            indices = [i for i in range(start, end) if i in multi]
            arrays["multiseed_ids"] = np.asarray(indices, dtype=np.int64)
            for offset in (1000000, 2000000):
                if indices:
                    arrays[f"seed_{offset}"] = corrected(
                        [items[i - start] for i in indices],
                        [frames[i] for i in indices],
                        offset,
                    ).numpy()
            atomic_npz(p, **arrays)
            rec = dict(
                path=p.name,
                start=start,
                end=end,
                design=design_hash,
                sha256=sha(p),
                bytes=p.stat().st_size,
            )
            put(receipt, rec)
        with np.load(p) as a:
            assert np.array_equal(a["ids"], np.arange(start, end))
            Z = a["normalized"]
            for j, f in enumerate(fs):
                if f["split"] == "train":
                    for axis, i, k in FLIPS:
                        signals[
                            (
                                axis,
                                f["phase"],
                                "triple"
                                if min(i, k) >= 6
                                else "isolated"
                                if min(i, k) >= 4
                                else "speed_height",
                            )
                        ].append(float(((Z[j, i, 1:9] - Z[j, k, 1:9]) ** 2).mean()))
        all_parts.append(rec)
        print(
            f"cache {end}/{len(frames)} observations ({end * 8} primary targets); {time.monotonic() - started:.0f}s",
            flush=True,
        )
    meta = dict(
        parts=all_parts,
        design=design_hash,
        source=EMA,
        stats=STATS,
        base=info["base_checkpoint_sha256"],
        axes=list(native.AXES),
        action_order=[
            "delta_x",
            "delta_y",
            "delta_z",
            "delta_roll",
            "delta_pitch",
            "delta_yaw",
            "gripper",
        ],
        slots=[1, 9],
        signal_by_phase=[
            dict(
                axis=k[0],
                phase=k[1],
                context=k[2],
                n=len(v),
                rms=float(np.sqrt(np.mean(v))),
            )
            for k, v in sorted(signals.items())
        ],
        extra_seed_offsets=[1000000, 2000000],
        multi_ids=sorted(multi),
        train_frames=sum(f["split"] == "train" for f in frames),
        validation_frames=len(val),
        elapsed=time.monotonic() - started,
    )
    put(root / "cache.json", meta)


class Store:
    """Load checksummed teacher-cache shards and align them to frozen observations."""
    def __init__(self, root):
        self.design = read(root / "design.json")
        self.meta = read(root / "cache.json")
        self.frames = self.design["frames"]
        assert (
            self.meta["design"] == sha(root / "design.json")
            and self.meta["source"] == EMA
            and self.meta["stats"] == STATS
        )
        n = len(self.frames)
        self.columns = {}
        self.extra = {}
        seen = []
        for rec in self.meta["parts"]:
            path = root / "cache" / rec["path"]
            assert sha(path) == rec["sha256"]
            with np.load(path) as a:
                ids = a["ids"]
                seen.extend(ids.tolist())
                assert np.array_equal(a["seeds"], [self.frames[i]["seed"] for i in ids])
                assert np.array_equal(
                    a["commands"], [conditions(self.frames[i]["context"]) for i in ids]
                )
                for k in (*native.CAMERA_KEYS, "state", "physical", "normalized"):
                    v = a[k]
                    if k not in self.columns:
                        self.columns[k] = np.empty((n, *v.shape[1:]), v.dtype)
                    self.columns[k][ids] = v
                if len(a["multiseed_ids"]):
                    for offset in self.meta["extra_seed_offsets"]:
                        for i, v in zip(a["multiseed_ids"], a[f"seed_{offset}"]):
                            self.extra[int(i), offset] = torch.from_numpy(v.copy())
        assert seen == list(range(n))
        self.train = [i for i, f in enumerate(self.frames) if f["split"] == "train"]

    def obs(self, i):
        return {
            **{
                k: torch.from_numpy(self.columns[k][i]).float() / 255
                for k in native.CAMERA_KEYS
            },
            "observation.state": torch.from_numpy(self.columns["state"][i]),
        }

    def target(self, i, c):
        return torch.from_numpy(self.columns["physical"][i, c])

    def norm(self, i, offset=0):
        return (
            self.extra[i, offset]
            if offset
            else torch.from_numpy(self.columns["normalized"][i])
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
