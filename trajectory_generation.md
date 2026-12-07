# Trajectory Generation

The running example is the chocolate-pudding mission (`chocolate_pudding_114`, task:
*"Pick up the chocolate pudding and place it in the basket."*). In the example, every
trajectory starts from the same start state, `start_000000`. All numbers come from
the run `pudding_20261127_183248`.

## 1. Generate trajectories from preference combinations

LIBERO-PeRM's planner takes a **list** of preferences per rollout
(`execute_plan(low_pref2apply=[...])`) and merges them into one set of motion settings.
Each condition is one combination of settings.

- **A few start settings, many combinations.** Use a small number of start states
  (e.g. 3–5) and run every condition from each one. Comparisons are only made
  within a start, so they reflect how the task was performed, not where the
  objects started.
- **Combinations are what create multi-axis winners.** Single-preference
  conditions mostly trade one axis against another (see the empty three-axis round
  in step 3), so mixed settings are needed to get trajectories that win on several
  axes at once.
- **How to produce diverse trajectories is open.** Options include a grid over
  preference settings, intermediate values instead of only the extremes,
  different planner seeds, noise injected into actions, and policy rollouts (as
  FPL uses). Several of these can be tried.

```yaml
grid:
  speed:   [1.0, 1.5, 2.0]          # SpeedRange   → speed_scale
  acc_max: [null, 0.03]             # AccRange     → acc_max
  height:  [-0.18, 0.0, 0.1]        # HeightOffset → path_height_offset
# 3 × 2 × 3 = 18 conditions per start.
```

Examples of conditions:

| condition | preferences passed in |
|---|---|
| condition 1 | none (default motion) |
| condition 2 | speed 2.0 |
| condition 3 | acc_max 0.03 |
| condition 4 | height +0.1 |
| condition 5 | height −0.18 |
| condition 6 | speed 2.0, acc_max 0.03, height +0.1 |

The example run used conditions 1–5.

## 2. Score every trajectory on every axis

Each successful trajectory is replayed through deterministic scorers
(`trajectory_metrics.py`, which reuses LIBERO-PeRM's metric classes). Every
trajectory is scored on **every** axis, including axes its condition didn't target.

**Which metric to use for each axis is still open and needs to be reasoned about.**
For example:
- speed could be the number of steps or the mean end-effector velocity;
- smoothness could be the p95 acceleration or the jerk of the actions (FPL uses jerk);
- height could be the maximum or the mean height during transport.

Whatever is chosen, each axis must come down to **a single score per trajectory**.
With the current scorers the result is one row per trajectory:

| trajectory | generated with | speed (steps ↓) | smoothness (p95 accel ↓) | height (max EE z ↑) |
|---|---|---|---|---|
| $\tau_1$ | condition 1 | 210 | .00306 | .371 |
| $\tau_2$ | condition 2 | **155** | .00576 | .372 |
| $\tau_3$ | condition 3 | 211 | .00226 | .369 |
| $\tau_4$ | condition 4 | 263 | **.00225** | **.479** |
| $\tau_5$ | condition 5 | 189 | .00282 | .189 |

↓ means lower is better and ↑ means higher is better. Each axis is oriented this way
before comparing. From here on only the scores matter: the condition a trajectory
was generated with is not used for labels.

## 3. Turn scores into multi-axis preference pairs

Every pair of trajectories from the same start is compared on every axis. Two
scores closer than some tolerance count as a tie (`=`); **that tolerance still
needs to be determined**. The `=` entries below mark near-equal scores, for
illustration. With 5 trajectories there are 10 pairs:

| # | pair | speed | smoothness | height |
|---|---|---|---|---|
| 1 | $\tau_1$ vs $\tau_2$ | $\tau_2$ | $\tau_1$ | = |
| 2 | $\tau_1$ vs $\tau_3$ | = | $\tau_3$ | = |
| 3 | $\tau_1$ vs $\tau_4$ | $\tau_1$ | $\tau_4$ | $\tau_4$ |
| 4 | $\tau_1$ vs $\tau_5$ | $\tau_5$ | $\tau_5$ | $\tau_1$ |
| 5 | $\tau_2$ vs $\tau_3$ | $\tau_2$ | $\tau_3$ | = |
| 6 | $\tau_2$ vs $\tau_4$ | $\tau_2$ | $\tau_4$ | $\tau_4$ |
| 7 | $\tau_2$ vs $\tau_5$ | $\tau_2$ | $\tau_5$ | $\tau_2$ |
| 8 | $\tau_3$ vs $\tau_4$ | $\tau_3$ | = | $\tau_4$ |
| 9 | $\tau_3$ vs $\tau_5$ | $\tau_5$ | $\tau_3$ | $\tau_3$ |
| 10 | $\tau_4$ vs $\tau_5$ | $\tau_5$ | $\tau_4$ | $\tau_4$ |

This table is the input to multi-axis reward-model training. Each training round
picks a set of desired axes $S$ and keeps only the pairs where **one trajectory
wins on every axis in $S$**. Pairs with a tie or a split decision on $S$ are left out.
All 7 non-empty sets of axes:

| round: desired axes $S$ | pairs used ($\tau_w \succ \tau_l$) |
|---|---|
| $\{\text{speed}\}$ | all except #2: $\tau_2 \succ \tau_1$, $\tau_1 \succ \tau_4$, $\tau_5 \succ \tau_1$, $\tau_2 \succ \tau_3$, $\tau_2 \succ \tau_4$, $\tau_2 \succ \tau_5$, $\tau_3 \succ \tau_4$, $\tau_5 \succ \tau_3$, $\tau_5 \succ \tau_4$ |
| $\{\text{smoothness}\}$ | all except #8: $\tau_1 \succ \tau_2$, $\tau_3 \succ \tau_1$, $\tau_4 \succ \tau_1$, $\tau_5 \succ \tau_1$, $\tau_3 \succ \tau_2$, $\tau_4 \succ \tau_2$, $\tau_5 \succ \tau_2$, $\tau_3 \succ \tau_5$, $\tau_4 \succ \tau_5$ |
| $\{\text{height}\}$ | #3, #4, #6–#10: $\tau_4 \succ \tau_1$, $\tau_1 \succ \tau_5$, $\tau_4 \succ \tau_2$, $\tau_2 \succ \tau_5$, $\tau_4 \succ \tau_3$, $\tau_3 \succ \tau_5$, $\tau_4 \succ \tau_5$ |
| $\{\text{speed}, \text{smoothness}\}$ | #4: $\tau_5 \succ \tau_1$ |
| $\{\text{speed}, \text{height}\}$ | #7: $\tau_2 \succ \tau_5$ |
| $\{\text{smoothness}, \text{height}\}$ | #3, #6, #9, #10: $\tau_4 \succ \tau_1$, $\tau_4 \succ \tau_2$, $\tau_3 \succ \tau_5$, $\tau_4 \succ \tau_5$ |
| $\{\text{speed}, \text{smoothness}, \text{height}\}$ | none in this example; combined conditions such as condition 6 are needed |

Each pair that is kept becomes one training example: $(\tau_w, \tau_l, S)$. Both
trajectories come from the same start, so the comparison only reflects how the
task was performed, not where the objects started.

## 4. Write natural-language prompts for the desired axes

For each kept pair $(\tau_w, \tau_l, S)$, a frozen LLM receives the task and the
desired axes $S$, each with the direction $\tau_w$ wins on, and writes a prompt $x$
asking for that behavior. It never sees the trajectories or the scores.

| $S$ | pair | LLM input | prompt $x$ |
|---|---|---|---|
| $\{\text{speed}\}$ | $\tau_2 \succ \tau_1$ | task + "Move faster" | *Pick up the chocolate pudding and place it in the basket—we're in a bit of a hurry.* |
| $\{\text{smoothness}\}$ | $\tau_3 \succ \tau_1$ | task + "Avoid sudden acceleration" | *Pick up the chocolate pudding smoothly and place it in the basket so it doesn't get jostled.* |
| $\{\text{height}\}$ | $\tau_4 \succ \tau_1$ | task + "Move higher" | *There's plenty of room overhead, so lift the chocolate pudding high as you pick it up and place it in the basket.* |
| $\{\text{speed}, \text{smoothness}\}$ | $\tau_5 \succ \tau_1$ | task + "Move faster" + "Avoid sudden acceleration" | *Get the pudding into the basket quickly, but don't jerk it around.* |
| $\{\text{speed}, \text{height}\}$ | $\tau_2 \succ \tau_5$ | task + "Move faster" + "Move higher" | *Be quick, and keep the pudding high above the table on its way to the basket.* |
| $\{\text{smoothness}, \text{height}\}$ | $\tau_4 \succ \tau_1$ | task + "Avoid sudden acceleration" + "Move higher" | *Gently lift the pudding well clear of the table and set it in the basket.* |
| $\{\text{speed}, \text{smoothness}, \text{height}\}$ | none in this example | task + "Move faster" + "Avoid sudden acceleration" + "Move higher" | *(would be e.g.: Quickly but gently carry the pudding up high and into the basket.)* |

The single-axis prompts are the real rewrites from the example run. The multi-axis
prompts are illustrations. Every pair kept in a step-3 round gets a prompt; the
table shows one pair per round.

**Either direction can be requested.** If the prompt asks for the opposite of an
axis, the winner on that axis flips. For example, "keep it low" on height uses
$\tau_5 \succ \tau_4$, while "lift it high" uses $\tau_4 \succ \tau_5$. The same pair
of trajectories therefore produces one example for each direction.

**Paraphrases.** Several different system prompts can be used to have the LLM
paraphrase the request in different styles: explicit ("move quickly"), implicit
through context ("we're in a hurry"), or terse. Only a few paraphrases per
$(\text{pair}, S)$ are needed, e.g. 2–3, which is enough to give sufficient data
without near-duplicates. Some phrasings and axis combinations are held out for
evaluation.

The result is the DPO dataset $\mathcal{P}'$. Each row is one prompt with its
preferred and rejected trajectory:

```json
{"prompt": "Get the pudding into the basket quickly, but don't jerk it around.",
 "axes": {"speed": "+", "smoothness": "+"},
 "chosen": "tau_5", "rejected": "tau_1", "start_id": "start_000000"}
```

The policy is trained so that, conditioned on $x$, it prefers $\tau_w$ over $\tau_l$.
Both trajectories are scored under the same prompt $x$, and a frozen copy of the
score-conditioned policy $\pi_{\text{FPL}}$ serves as the reference $\pi_{\text{ref}}$.
