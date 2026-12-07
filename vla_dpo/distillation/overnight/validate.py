"""Judge absolute imitation and within-observation, single-axis flips on the executed action slots."""

from collections import defaultdict
import math
import time
import numpy as np
import torch
from distillation.overnight.core import infer_batch, draw
from distillation.overnight.design import conditions, key, FLIPS
from distillation.data import put


def evaluate(model, pre, store, budget, out, step, weights):
    started = time.monotonic()
    d = store.design
    model.eval()
    seen = defaultdict(int)
    frames = []
    for i, f in enumerate(store.frames):
        if f["split"] != "validation":
            continue
        group = f["start"], f["phase"]
        if seen[group] < budget["val_per_start_phase"]:
            frames.append(i)
        seen[group] += 1
    rows = []
    requests = []
    for i in frames:
        f = store.frames[i]
        for off in [0, *([1000000, 2000000] if i in store.meta["multi_ids"] else [])]:
            for fam in ["held", "familiar"] if not off else ["held"]:
                bank = d["words"]["validation" if fam == "held" else "train"]
                texts = [
                    bank[key(c)][(i * 17) % len(bank[key(c)])]
                    for c in conditions(f["context"])
                ]
                requests.append((i, off, fam, texts))
    nobs = max(1, budget["teacher_batch"] // 8)
    for start in range(0, len(requests), nobs):
        groups = requests[start : start + nobs]
        items = []
        words = []
        noise = []
        for i, off, _, ww in groups:
            items.extend([store.obs(i)] * 8)
            words.extend(w["text"] for w in ww)
            noise.append(draw(store.frames[i]["seed"] + off).expand(8, -1, -1))
        nn = torch.cat(noise)
        bs = budget["teacher_batch"]
        z = torch.cat(
            [
                infer_batch(
                    model, pre, items[j : j + bs], words[j : j + bs], nn[j : j + bs]
                ).cpu()
                for j in range(0, len(items), bs)
            ]
        ).reshape(len(groups), 8, 16, 7)
        for zz, (i, off, fam, ww) in zip(z, groups):
            f = store.frames[i]
            tt = store.norm(i, off)[:, 1:9].double()
            ss = zz[:, 1:9].double()
            for axis, a, b in FLIPS:
                dt = tt[a] - tt[b]
                ds = ss[a] - ss[b]
                correct = [float((ss[k] - tt[k]).square().mean()) for k in (a, b)]
                wrong = [
                    float((ss[k] - tt[l]).square().mean()) for k, l in ((a, b), (b, a))
                ]
                ranks = np.sign(np.array(wrong) - correct)
                rows.append(
                    dict(
                        axis=axis,
                        phase=f["phase"],
                        family=fam,
                        context=(
                            "isolated"
                            if a == 5
                            else "triple-" + str(f["context"])
                            if a == 7
                            else "speed_height"
                        ),
                        fixed_condition=(
                            ("high" if a == 0 else "low")
                            if axis == "speed"
                            else ("fast" if a == 0 else "slow")
                            if axis == "height"
                            else None
                        ),
                        offset=off,
                        frame=i,
                        prompts=[ww[a]["prompt_id"], ww[b]["prompt_id"]],
                        correct=sum(correct) / 2,
                        flipped=sum(wrong) / 2,
                        correct_directions=int(sum(ranks > 0)),
                        ties=int(sum(ranks == 0)),
                        both=int(min(ranks) > 0),
                        dot=float((dt * ds).mean()),
                        s2=float(ds.square().mean()),
                        t2=float(dt.square().mean()),
                    )
                )

    def reduce(rs):
        sumv = lambda k: sum(r[k] for r in rs)
        n = len(rs)
        t2 = sumv("t2")
        s2 = sumv("s2")
        return dict(
            pairs=n,
            directions=2 * n,
            ties=sumv("ties"),
            correct_directions=sumv("correct_directions"),
            accuracy=sumv("correct_directions") / (2 * n),
            both_correct=sumv("both"),
            both_accuracy=sumv("both") / n,
            gain=sumv("dot") / t2 if t2 else None,
            teacher_rms=math.sqrt(t2 / n),
            student_rms=math.sqrt(s2 / n),
            weak_teacher=math.sqrt(t2 / n) < 0.01,
            weak_teacher_pairs=sum(r["t2"] < 1e-4 for r in rs),
            correct_mse=sumv("correct") / n,
            flipped_mse=sumv("flipped") / n,
        )

    groups = defaultdict(list)
    for r in rows:
        a = r["axis"]
        if r["offset"] == 0:
            groups[f"{a}/wording/{r['family']}"].append(r)
            if r["family"] == "held":
                for k in (a, f"{a}/phase/{r['phase']}", f"{a}/context/{r['context']}"):
                    groups[k].append(r)
                if a == "acceleration" and r["context"].startswith("triple-"):
                    groups["acceleration/context/triple"].append(r)
                if a in ("speed", "height"):
                    groups[f"{a}/fixed/{r['fixed_condition']}"].append(r)
        if r["family"] == "held" and r["frame"] in store.meta["multi_ids"]:
            groups[f"{a}/seed/{r['offset']}"].append(r)
    metrics = {k: reduce(v) for k, v in groups.items()}
    put(
        out,
        dict(
            step=step,
            weights=weights,
            seconds=time.monotonic() - started,
            metrics=metrics,
            rows=rows,
        ),
    )
    return metrics
