# Evaluation protocol of the FPL policy (docs/fpl_model_training.md section 5): the prompts, the rollout jobs and the
# summary. Standard library only, so the simulator environment (numpy 1) and the policy environment (numpy 2) both
# import it.
from __future__ import annotations

import hashlib
import statistics

AXES = ("speed", "acceleration", "height")
# Sign that makes "higher is more of the axis": fewer steps is faster; more acceleration and more height are higher.
# (Checked on the database: rank correlation of each axis's z-score with its raw metric is -.999, +.992, +.947.)
ORIENTATION = {"speed": -1.0, "acceleration": 1.0, "height": 1.0}


PROMPT_SETS = ("fpl", "single", "intermediate", "pairs")
PAIRS = tuple((AXES[i], AXES[j]) for i in range(len(AXES)) for j in range(i + 1, len(AXES)))
LEVELS = {"low": -1.0, "high": 1.0}


# Prompt sets (axes a set does not name are at 0): fpl: all axes at -target / 0 / +target; single: each axis at
# -target / +target; intermediate: each axis at -intermediate_target / +intermediate_target; pairs: each pair of axes
# at (+-target, +-target).
def prompt_targets(target: float, intermediate_target: float, prompt_sets: list[str]) -> dict[str, dict[str, float]]:
    """Targets per prompt name, from the chosen prompt sets."""
    unknown = sorted(set(prompt_sets) - set(PROMPT_SETS))
    if unknown:
        raise ValueError(f"unknown prompt sets {unknown}; choose from {PROMPT_SETS}")
    zero = {axis: 0.0 for axis in AXES}
    prompts = {}
    if "fpl" in prompt_sets:
        prompts["all_neg"] = {axis: -target for axis in AXES}
        prompts["all_zero"] = dict(zero)
        prompts["all_pos"] = {axis: target for axis in AXES}
    for prompt_set, prefix, value in (("single", "", target), ("intermediate", "mid", intermediate_target)):
        if prompt_set in prompt_sets:
            for axis in AXES:
                for level, sign in LEVELS.items():
                    prompts[f"{axis}_{prefix}{level}"] = {**zero, axis: sign * value}
    if "pairs" in prompt_sets:
        for first, second in PAIRS:
            for first_level, first_sign in LEVELS.items():
                for second_level, second_sign in LEVELS.items():
                    prompts[f"{first}_{first_level}-{second}_{second_level}"] = {
                        **zero, first: first_sign * target, second: second_sign * target}
    return prompts


def rollout_jobs(start_ids: list[str], prompts: dict[str, dict[str, float]], num_seeds: int) -> list[dict]:
    """One job per start, prompt and seed."""
    return [
        {"job_id": f"{start_id}__{prompt}__seed{seed}", "start_id": start_id, "prompt": prompt,
         "targets": targets, "seed": seed}
        for start_id in start_ids for prompt, targets in prompts.items() for seed in range(num_seeds)
    ]


def noise_seed(job_id: str, chunk_index: int) -> int:
    """Seed of a chunk's flow-matching noise: fixed by the job and chunk, independent of worker scheduling."""
    digest = hashlib.sha256(f"{job_id}/{chunk_index}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def oriented(metrics: dict[str, float], axis: str) -> float:
    return ORIENTATION[axis] * metrics[axis]


def beats(high: dict | None, low: dict | None, axis: str, thresholds: dict[str, float]) -> bool:
    """High beats low on an axis by more than the tie threshold; a failed rollout (no metrics) never beats."""
    if high is None or low is None:
        return False
    return oriented(high, axis) - oriented(low, axis) > thresholds[axis]


def summarize(rows: list[dict], thresholds: dict[str, float], held_out_starts: list[str]) -> dict:
    """Success per prompt, mean metrics, and per-axis control in both protocols, for held-out and training starts."""
    def metrics_of(row: dict) -> dict | None:
        return row["raw_metrics"] if row["success"] else None

    groups = {"held_out": [row for row in rows if row["start_id"] in held_out_starts],
              "train": [row for row in rows if row["start_id"] not in held_out_starts]}
    summary = {}
    for group, group_rows in groups.items():
        if not group_rows:
            continue
        by_prompt: dict[str, list[dict]] = {}
        for row in group_rows:
            by_prompt.setdefault(row["prompt"], []).append(row)
        prompts = {}
        for prompt, prompt_rows in by_prompt.items():
            successful = [row for row in prompt_rows if row["success"]]
            prompts[prompt] = {
                "rollouts": len(prompt_rows),
                "success_rate": len(successful) / len(prompt_rows),
                "mean_metrics": ({axis: statistics.fmean(row["raw_metrics"][axis] for row in successful) for axis in AXES}
                                 if successful else None),
            }
        # Paired comparisons from the same start and seed.
        cells: dict[tuple[str, int], dict[str, dict | None]] = {}
        for row in group_rows:
            cells.setdefault((row["start_id"], row["seed"]), {})[row["prompt"]] = metrics_of(row)
        present = set(by_prompt)
        controls = {}
        if {"all_neg", "all_zero", "all_pos"} <= present:
            controls["all_axes"] = {}
            for axis in AXES:
                pos_beats_neg = [beats(cell["all_pos"], cell["all_neg"], axis, thresholds) for cell in cells.values()]
                # z_zero strictly between z_neg and z_pos in the axis's direction.
                monotone = [
                    beats(cell["all_pos"], cell["all_neg"], axis, thresholds)
                    and oriented(cell["all_neg"], axis) < oriented(cell["all_zero"], axis) < oriented(cell["all_pos"], axis)
                    if cell["all_zero"] is not None else False
                    for cell in cells.values()
                ]
                controls["all_axes"][axis] = {"pos_beats_neg": statistics.fmean(pos_beats_neg),
                                              "monotone": statistics.fmean(monotone)}
        for name, prefix in (("one_axis", ""), ("intermediate", "mid")):
            if not all(f"{axis}_{prefix}{level}" in present for axis in AXES for level in LEVELS):
                continue
            controls[name] = {}
            for axis in AXES:
                high_key, low_key = f"{axis}_{prefix}high", f"{axis}_{prefix}low"
                high_beats_low = [beats(cell[high_key], cell[low_key], axis, thresholds) for cell in cells.values()]
                # How much asking for this axis moves the others (oriented high - low, successful pairs only).
                pairs = [(cell[high_key], cell[low_key]) for cell in cells.values()
                         if cell[high_key] is not None and cell[low_key] is not None]
                controls[name][axis] = {
                    "high_beats_low": statistics.fmean(high_beats_low),
                    "mean_oriented_change": ({other: statistics.fmean(oriented(high, other) - oriented(low, other)
                                                                      for high, low in pairs) for other in AXES}
                                             if pairs else None),
                }
        if all(f"{first}_{a}-{second}_{b}" in present for first, second in PAIRS for a in LEVELS for b in LEVELS):
            # Each axis of a pair, high vs low, with the pair's other axis held at low and at high.
            controls["pairs"] = {}
            for first, second in PAIRS:
                key = lambda first_level, second_level: f"{first}_{first_level}-{second}_{second_level}"
                result = {}
                for other_level in LEVELS:
                    result[f"{first}_with_{second}_{other_level}"] = statistics.fmean(
                        beats(cell[key("high", other_level)], cell[key("low", other_level)], first, thresholds)
                        for cell in cells.values())
                    result[f"{second}_with_{first}_{other_level}"] = statistics.fmean(
                        beats(cell[key(other_level, "high")], cell[key(other_level, "low")], second, thresholds)
                        for cell in cells.values())
                controls["pairs"][f"{first}-{second}"] = result
        summary[group] = {"starts": sorted({row["start_id"] for row in group_rows}), "cells": len(cells),
                          "prompts": prompts, **controls}
    return summary
