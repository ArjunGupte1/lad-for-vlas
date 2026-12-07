"""One deterministic ordinary update, optional matched delta, EMA, atomic save and exact resume."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from src.fpl_model.policy_data import PolicyCollator
from raw_bc.train import forward
from distillation.data import put, read, sha, SEED
from distillation.policy import token_check
from distillation.overnight.design import conditions, key, FLIPS
from distillation.overnight.core import (
    load,
    active,
    assets,
    numeric,
    decode,
    infer_batch,
    draw,
    aux_loss,
    EMA,
    STATS,
)


def event(folder, event, step, **metrics):
    record = dict(event=event, step=step, time=time.time(), **metrics)
    with (folder / "metrics.jsonl").open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f, flush=True)
    print(
        json.dumps(
            {k: v for k, v in record.items() if not isinstance(v, (dict, list))}
        ),
        flush=True,
    )


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])


def schedule(step, total, warm):
    if step <= warm:
        return step / warm
    return 0.1 + 0.45 * (
        1 + math.cos(math.pi * min(1.0, (step - warm) / (total - warm)))
    )


def ids_hash(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


class Training:
    """Train language LoRA on cached teacher actions, with exact RNG/state resume."""
    def __init__(self, root, folder, arm, store):
        self.root = root
        self.folder = folder
        self.arm = arm
        self.data = store
        self.d = store.design
        self.budget = read(root / "budget.json")
        self.total = self.d["updates"]
        self.epsteps = len(store.train) * 8 // 16
        self.model, self.info, self.names, self.pre, self.post = load()
        self.model.cuda()
        self.params = active(self.model, self.names)
        self.ema = {k: p.detach().clone().float() for k, p in self.params.items()}
        self.frozen = {
            n: (p.data_ptr(), p._version)
            for n, p in self.model.named_parameters()
            if n not in self.params
        }
        self.opt = torch.optim.AdamW(
            self.params.values(),
            lr=1e-4,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=1e-10,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.opt,
            lambda position: schedule(position + 1, self.total, self.budget["warmup"]),
        )
        self.collate = PolicyCollator(self.pre)
        self.order = None
        self.epoch = -1
        self.step = 0
        self.ordinary_digest = hashlib.sha256(b"overnight-fpl-ordinary-v1").hexdigest()
        self.micro = int(os.environ.get("DISTILL_MICRO", "4"))
        assert 16 % self.micro == 0
        self.source = assets()[0]
        # Include every implementation file that can affect sampling, loss, checkpointing or validation.
        code_dir = Path(__file__).resolve().parent
        sources = [
            code_dir / s
            for s in (
                "design.py",
                "core.py",
                "cache.py",
                "training.py",
                "validate.py",
            )
        ]
        sources.extend(
            [
                code_dir.parent / "policy.py",
                code_dir.parent / "data.py",
                code_dir.parents[1] / "raw_bc/train.py",
            ]
        )
        from src.fpl_model import eval_policy

        fpl_code = Path(eval_policy.__file__).resolve().parent
        scores = code_dir.parents[2] / "preference_pipeline"
        self.identity = dict(
            native_revision=self.d["native_revision"],
            native_source={
                n: sha(fpl_code / n)
                for n in (
                    "policy.py",
                    "policy_data.py",
                    "eval_policy.py",
                    "eval_protocol.py",
                    "eval_sim.py",
                )
            },
            scoring_source={
                str(p.relative_to(scores)): sha(p)
                for p in [
                    scores / "upstream_lock.json",
                    *(
                        scores / "perm_pipeline" / n
                        for n in (
                            "grid_calibration.py",
                            "trajectory_metrics.py",
                            "grid.py",
                            "storage.py",
                            "upstream.py",
                        )
                    ),
                ]
            },
            policy=EMA,
            base=self.info["base_checkpoint_sha256"],
            stats=STATS,
            design=sha(root / "design.json"),
            budget=sha(root / "budget.json"),
            cache=sha(root / "cache.json"),
            arm=arm,
            code={p.name: sha(p) for p in sources},
        )
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)

    def verify_init(self):
        proof = read(self.root / "parity.json")
        assert sha(self.root / "parity.npy") == proof["sha256"]
        f = proof["frame"]
        obs = decode([f])[0]
        z = infer_batch(
            self.model, self.pre, [obs], [numeric(proof["condition"])], draw(f["seed"])
        )[0].cpu()
        ref = torch.from_numpy(np.load(self.root / "parity.npy"))
        delta = (z - ref).abs()
        # The archived reference used native serial BF16 inference on an L40S.
        torch.testing.assert_close(z, ref, atol=2e-5, rtol=0)
        texts = [
            w["text"]
            for bank in self.d["words"].values()
            for words in bank.values()
            for w in words
        ]
        token = token_check(self.model, self.pre, obs, texts)
        put(self.folder / "token-audit.json", token)
        event(
            self.folder,
            "initial_parity",
            0,
            max_abs=delta.max().item(),
            texts=len(token),
            parameters=sum(p.numel() for p in self.params.values()),
        )

    def restore_order(self, epoch):
        self.epoch = epoch
        rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch, 100]))
        self.order = rng.permutation(len(self.data.train) * 8)
        self.shuffle_state = rng.bit_generator.state

    def word(self, i, c, epoch):
        cmd = conditions(self.data.frames[i]["context"])[c]
        words = self.d["words"]["train"][key(cmd)]
        # Per-target cyclic sequence, with a stable starting phase independent of pair/optimizer RNG.
        j = (self.data.frames[i]["seed"] * 65537 + c * 16381 + epoch) % len(words)
        return words[j]

    def next_batch(self, step):
        epoch, pos = divmod(step - 1, self.epsteps)
        if self.epoch != epoch:
            self.restore_order(epoch)
        selected = self.order[16 * pos : 16 * (pos + 1)].tolist()
        rows = [(self.data.train[j // 8], j % 8) for j in selected]
        words = [self.word(i, c, epoch) for i, c in rows]
        return rows, words

    def auxiliary(self, step):
        n = step // 4 - 1
        axis = n % 3
        flip = FLIPS[2 * axis + (n // 3) % 2]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, step, 908]))
        i = self.data.train[int(rng.integers(len(self.data.train)))]
        a, b = flip[1:]
        epoch = (step - 1) // self.epsteps
        words = [self.word(i, c, epoch) for c in (a, b)]
        return i, a, b, flip[0], words

    def update(self):
        """Take one seeded optimizer update and update the EMA and sampling receipt."""
        step = self.step + 1
        rows, words = self.next_batch(step)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        start = time.monotonic()
        # Generate a full ordinary batch of fresh native corruption draws before splitting into microbatches.
        # Separate generator stream per update guarantees identical draws across arms even with auxiliary passes.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(SEED + step * 104729)
            noise = self.model.pi05_model.sample_noise((16, 16, 32), "cuda")
            t = self.model.pi05_model.sample_time(16, "cuda")
        items = [
            dict(self.data.obs(i), task=w["text"], action=self.data.target(i, c))
            for (i, c), w in zip(rows, words)
        ]
        b = {k: v.cuda() for k, v in self.collate(items).items()}
        fm = 0.0
        dl = None
        aux_id = None
        aux_axis = None
        aux_s = None
        lr = self.opt.param_groups[0]["lr"]
        for j in range(0, 16, self.micro):
            sl = slice(j, j + self.micro)
            mini = {k: v[sl] for k, v in b.items()}
            l = forward(self.model, mini, noise[sl], t[sl]).mean() * self.micro / 16
            l.backward()
            fm += l.item()
        paired_grad = None
        if self.arm == "B" and step % 4 == 0:
            i, a, c, aux_axis, ww = self.auxiliary(step)
            frm = self.data.frames[i]
            t0 = time.monotonic()
            delta, _ = aux_loss(
                self.model,
                self.pre,
                self.data.obs(i),
                [w["text"] for w in ww],
                frm["seed"],
                self.data.norm(i)[[a, c]],
            )
            if step in (4, 8):
                # Autograd hooks see this backward's contribution before accumulation with BC.
                gradients = {}
                handles = []
                for layer in (0, 17):
                    name = next(
                        n
                        for n in self.params
                        if f".layers.{layer}.self_attn.v_proj.lora_B." in n
                    )

                    def capture(g, name=name):
                        gradients[name] = g.detach().float().norm().item()

                    handles.append(self.params[name].register_hook(capture))
                try:
                    delta.backward()
                finally:
                    for h in handles:
                        h.remove()
                assert len(gradients) == 2 and all(
                    math.isfinite(v) and v > 0 for v in gradients.values()
                )
                paired_grad = min(gradients.values())
            else:
                delta.backward()
            dl = delta.item()
            aux_s = time.monotonic() - t0
            aux_id = [i, a, c, *[w["prompt_id"] for w in ww]]
        if step == 1:
            probes = [
                next(
                    n
                    for n in self.params
                    if f".layers.{j}.self_attn.v_proj.lora_B." in n
                )
                for j in (0, 17)
            ]
            before = [self.params[n].detach().clone() for n in probes]
            grads = [self.params[n].grad.norm().item() for n in probes]
            assert all(math.isfinite(g) and g > 0 for g in grads)
        gn = torch.nn.utils.clip_grad_norm_(
            self.params.values(), 1.0, error_if_nonfinite=True
        ).item()
        self.opt.step()
        self.scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.ema.values()), list(self.params.values()), 0.01
            )
        if step == 1:
            changes = [
                (self.params[n].detach() - p).abs().max().item()
                for n, p in zip(probes, before)
            ]
            assert all(v > 0 for v in changes) and all(
                (p.data_ptr(), p._version) == self.frozen[n] and p.grad is None
                for n, p in self.model.named_parameters()
                if n in self.frozen
            )
            event(
                self.folder,
                "gradient_check",
                step,
                changes=changes,
                grads=grads,
                frozen=len(self.frozen),
            )
        batch_hash = ids_hash(rows)
        prompt_hash = ids_hash([w["prompt_id"] for w in words])
        chain = hashlib.sha256(bytes.fromhex(self.ordinary_digest))
        chain.update(bytes.fromhex(batch_hash))
        chain.update(bytes.fromhex(prompt_hash))
        chain.update(noise.detach().cpu().contiguous().numpy().tobytes())
        chain.update(t.detach().cpu().contiguous().numpy().tobytes())
        self.ordinary_digest = chain.hexdigest()
        self.step = step
        return dict(
            bc_loss=fm,
            delta_loss=dl,
            total_loss=fm + (dl or 0),
            lr=lr,
            gradient_norm=gn,
            paired_adapter_grad_min=paired_grad,
            aux_axis=aux_axis,
            aux_id=aux_id,
            aux_seconds=aux_s,
            batch_hash=batch_hash,
            prompt_hash=prompt_hash,
            ordinary_digest=self.ordinary_digest,
            elapsed=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            presentations=16 * step,
        )

    def save(self):
        """Atomically save native EMA weights plus exact optimizer/RNG resume state."""
        step = self.step
        out = self.folder / "checkpoints"
        out.mkdir(exist_ok=True)
        dst = out / f"step-{step:06d}"
        if dst.exists():
            return dst
        t = time.monotonic()
        tmp = out / (".writing-" + uuid.uuid4().hex)
        tmp.mkdir()
        pnames = dict(self.model.named_parameters())
        save_file(
            {
                n: (self.ema[n] if n in self.ema else pnames[n])
                .detach()
                .cpu()
                .contiguous()
                for n in self.names
            },
            str(tmp / "trainable_weights.safetensors"),
        )
        shutil.copyfile(
            self.source / "fpl_train_stats.json", tmp / "fpl_train_stats.json"
        )
        put(
            tmp / "fpl_policy.json",
            dict(
                self.info,
                distillation_step=step,
                arm=self.arm,
                weights="EMA",
                identity=self.identity,
            ),
        )
        if self.order is None:
            self.restore_order(0)
        torch.save(
            dict(
                step=step,
                epoch=self.epoch,
                ordinary_digest=self.ordinary_digest,
                order=self.order,
                shuffle_state=self.shuffle_state,
                next_ordinary_offset=(step % self.epsteps) * 16,
                paraphrase_cursor=step // self.epsteps,
                aux_cursor=step // 4 if self.arm == "B" else 0,
                identity=self.identity,
                raw={n: p.detach().cpu() for n, p in self.params.items()},
                optimizer=self.opt.state_dict(),
                scheduler=self.scheduler.state_dict(),
                rng=rng_state(),
            ),
            tmp / "resume.pt",
        )
        receipt = dict(
            step=step,
            native=sha(tmp / "trainable_weights.safetensors"),
            ordinary_digest=self.ordinary_digest,
            resume=sha(tmp / "resume.pt"),
            identity=self.identity,
            bytes=sum(f.stat().st_size for f in tmp.iterdir()),
            elapsed=time.monotonic() - t,
        )
        put(tmp / "receipt.json", receipt)
        tmp.rename(dst)
        put(
            self.folder / "latest.json",
            dict(step=step, path=str(dst), native=receipt["native"]),
        )
        event(
            self.folder,
            "checkpoint",
            step,
            seconds=receipt["elapsed"],
            bytes=receipt["bytes"],
            native=receipt["native"],
        )
        return dst

    def resume(self, path):
        """Resume a trusted local checkpoint after verifying its identity and hashes."""
        rc = read(path / "receipt.json")
        assert (
            rc["identity"] == self.identity
            and rc["native"] == sha(path / "trainable_weights.safetensors")
            and rc["resume"] == sha(path / "resume.pt")
        )
        x = torch.load(path / "resume.pt", map_location="cpu", weights_only=False)
        assert x["identity"] == self.identity
        w = load_file(str(path / "trainable_weights.safetensors"))
        assert set(w) == set(self.names)
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(x["raw"][n])
                self.ema[n].copy_(w[n])
        self.opt.load_state_dict(x["optimizer"])
        self.scheduler.load_state_dict(x["scheduler"])
        self.step = x["step"]
        self.ordinary_digest = x["ordinary_digest"]
        assert self.ordinary_digest == rc["ordinary_digest"]
        self.order = x["order"]
        self.epoch = x["epoch"]
        self.shuffle_state = x["shuffle_state"]
        assert (
            x["next_ordinary_offset"] == (self.step % self.epsteps) * 16
            and x["paraphrase_cursor"] == self.step // self.epsteps
            and x["aux_cursor"] == (self.step // 4 if self.arm == "B" else 0)
        )
        restore_rng(x["rng"])

    def use_ema(self):
        with torch.no_grad():
            for n, p in self.params.items():
                p.data, self.ema[n] = self.ema[n], p.data
