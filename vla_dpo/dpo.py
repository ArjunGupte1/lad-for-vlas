"""Offline DPO for trajectory preferences."""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
    *,
    ties: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean DPO loss and unscaled per-pair margins from flow errors."""
    if not beta > 0:
        raise ValueError("beta must be positive")
    errors = (policy_rejected, ref_chosen, ref_rejected)
    if policy_chosen.ndim != 1 or any(e.shape != policy_chosen.shape for e in errors):
        raise ValueError("all flow errors must have the same shape [batch]")
    if policy_chosen.numel() == 0:
        raise ValueError("at least one preference pair is required")

    margin = (ref_chosen - policy_chosen) - (ref_rejected - policy_rejected)
    logits = beta * margin
    losses = -F.logsigmoid(logits)
    if ties is not None:
        if ties.dtype != torch.bool or ties.shape != margin.shape:
            raise ValueError("ties must be a boolean mask of shape [batch]")
        # A tied row contributes the mean of the two possible winner losses.
        losses = torch.where(ties, 0.5 * (losses - F.logsigmoid(-logits)), losses)
    return losses.mean(), margin


@dataclass
class TrajectoryChunks:
    """One side of a batch of pairs. The first two axes are pair and chunk."""

    observations: torch.Tensor  # [B, C, observation_dim]
    actions: torch.Tensor        # [B, C, horizon, action_dim]
    noise: torch.Tensor          # same shape as actions
    times: torch.Tensor          # [B, C], one flow time per sampled chunk


class TinyVelocityPredictor(nn.Module):
    """CPU smoke-test policy with a learned embedding for each known prompt."""

    def __init__(self, prompts: Sequence[str], observation_dim: int, horizon: int,
                 action_dim: int):
        super().__init__()
        self.prompt_ids = {prompt: i for i, prompt in enumerate(dict.fromkeys(prompts))}
        self.embedding = nn.Embedding(len(self.prompt_ids), 8)
        chunk_dim = horizon * action_dim
        self.network = nn.Sequential(
            nn.Linear(8 + observation_dim + chunk_dim + 1, 32),
            nn.Tanh(),
            nn.Linear(32, chunk_dim),
        )

    def forward(self, prompts, observations, noisy_actions, times):
        ids = torch.tensor([self.prompt_ids[p] for p in prompts], device=observations.device)
        embeddings = self.embedding(ids)[:, None, :].expand(-1, observations.size(1), -1)
        features = torch.cat(
            (embeddings, observations, noisy_actions.flatten(2), times.unsqueeze(-1)), dim=-1
        )
        return self.network(features).reshape_as(noisy_actions)


def trajectory_errors(policy: nn.Module, reference: nn.Module, prompts: Sequence[str],
                      chunks: TrajectoryChunks) -> tuple[torch.Tensor, torch.Tensor]:
    """Score identical flow inputs with both models and average within each trajectory."""
    actions, noise, times = chunks.actions, chunks.noise, chunks.times
    if actions.ndim != 4 or actions.numel() == 0 or noise.shape != actions.shape:
        raise ValueError("actions and noise must have matching nonempty shape [B, C, H, A]")
    if times.shape != actions.shape[:2] or chunks.observations.shape[:2] != times.shape:
        raise ValueError("observations and times must align with the pair and chunk axes")
    if len(prompts) != actions.size(0):
        raise ValueError("one prompt is required per trajectory pair")

    # Noise at time zero, demonstrated action at time one.
    noisy_actions = torch.lerp(noise, actions, times[..., None, None])
    target = actions - noise

    def score(model):
        velocity = model(prompts, chunks.observations, noisy_actions, times)
        if velocity.shape != target.shape:
            raise ValueError("predicted velocity must match the action chunk shape")
        return (velocity - target).square().mean(dim=(1, 2, 3))

    with torch.no_grad():
        ref_error = score(reference)
    return score(policy), ref_error


def offline_training_step(
    policy: nn.Module, reference: nn.Module, optimizer: torch.optim.Optimizer,
    prompts: Sequence[str], chosen: TrajectoryChunks, rejected: TrajectoryChunks,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update the policy once and return the detached pre-update loss and margins.

    Supply an independent reference copy and an optimizer over the policy parameters.
    """
    reference.eval()
    policy_chosen, ref_chosen = trajectory_errors(policy, reference, prompts, chosen)
    policy_rejected, ref_rejected = trajectory_errors(policy, reference, prompts, rejected)
    loss, margin = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)
    apply_dpo_update(loss, optimizer)
    return loss.detach(), margin.detach()


def apply_dpo_update(loss: torch.Tensor, optimizer: torch.optim.Optimizer) -> torch.Tensor:
    """Take one step after checking the gradient norm, and return that norm."""
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return norm
