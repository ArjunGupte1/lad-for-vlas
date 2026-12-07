# FPL policy model: LeRobot's PI05Policy (a port of openpi's pi0.5) initialised from the openpi pi05_base checkpoint
# on the volume, with openpi's LoRA ranks on both Gemma towers, SigLIP frozen, and LeRobot's own pre-processing steps
# (quantile normalization with the database's training statistics, state tokens, PaliGemma tokenizer).
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import (
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from peft import LoraConfig
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from src.fpl_model.database import ACTION_NAMES, CAMERA_KEYS, STATE_NAMES

# Inputs the model reads from a pre-processed batch.
MODEL_INPUT_KEYS = (*CAMERA_KEYS, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, ACTION)
# Attention and MLP projections of the two Gemma towers (the SigLIP encoder is not adapted).
LORA_TARGET_MODULES = (
    r".*paligemma_with_expert\.(paligemma\.model\.language_model|gemma_expert\.model)\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
)
# openpi's LoRA freeze filter keeps these small modules fully trainable.
TRAINABLE_MODULES = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")
TRAINABLE_WEIGHTS_FILE = "trainable_weights.safetensors"
POLICY_INFO_FILE = "fpl_policy.json"
POLICY_STATS_FILE = "fpl_train_stats.json"


@dataclass
class PolicySettings:
    # folder with the openpi pi05_base weights converted to PyTorch (model.safetensors)
    base_checkpoint: str
    # folder with the PaliGemma tokenizer files
    tokenizer_dir: str
    chunk_size: int
    n_action_steps: int
    dtype: str
    gradient_checkpointing: bool
    tokenizer_max_length: int
    # openpi gemma_2b_lora / gemma_300m_lora
    vlm_lora_rank: int
    vlm_lora_alpha: float
    expert_lora_rank: int
    expert_lora_alpha: float


def pi05_config(settings: PolicySettings, image_size: int, device: str) -> PI05Config:
    """PI05 config for our cameras, FPL's 8-d state and 7-d actions; the third image slot is an empty camera."""
    input_features = {key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)) for key in CAMERA_KEYS}
    input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(len(STATE_NAMES),))
    return PI05Config(
        input_features=input_features,
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(len(ACTION_NAMES),))},
        chunk_size=settings.chunk_size,
        n_action_steps=settings.n_action_steps,
        dtype=settings.dtype,
        gradient_checkpointing=settings.gradient_checkpointing,
        tokenizer_max_length=settings.tokenizer_max_length,
        image_resolution=(image_size, image_size),
        # pi0.5 takes three images; our robot has no right wrist camera, so that slot is masked.
        empty_cameras=1,
        freeze_vision_encoder=True,
        device=device,
        # Recorded as the PEFT base; the weights are loaded by load_base_weights.
        pretrained_path=settings.base_checkpoint,
    )


def load_base_weights(policy: PI05Policy, checkpoint_dir: str) -> None:
    """Load openpi PyTorch weights with LeRobot's key mapping; fail on any key that is neither loaded nor tied."""
    # PI05Policy.from_pretrained would return a randomly initialised model on a loading error, so load explicitly.
    original = load_file(str(Path(checkpoint_dir) / "model.safetensors"))
    fixed = policy._fix_pytorch_state_dict_keys(original, policy.config)
    state_dict = {key if key.startswith("model.") else f"model.{key}": value for key, value in fixed.items()}
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise ValueError(f"{len(unexpected)} checkpoint keys not in the model, e.g. {unexpected[:5]}")
    # A tied weight (embed_tokens shares lm_head) is stored once; it is loaded if it shares storage with a loaded key.
    model_tensors = policy.state_dict(keep_vars=True)
    loaded_pointers = {model_tensors[key].data_ptr() for key in state_dict}
    not_loaded = [key for key in missing if model_tensors[key].data_ptr() not in loaded_pointers]
    if not_loaded:
        raise ValueError(f"{len(not_loaded)} model weights not in the checkpoint, e.g. {not_loaded[:5]}")


def lora_config(settings: PolicySettings) -> LoraConfig:
    """openpi's LoRA sizes: rank 16 on Gemma 2B, rank 32 on the Gemma 300M action expert, attention + MLP."""
    return LoraConfig(
        r=settings.vlm_lora_rank,
        lora_alpha=settings.vlm_lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGET_MODULES,
        rank_pattern={r".*gemma_expert.*": settings.expert_lora_rank},
        alpha_pattern={r".*gemma_expert.*": settings.expert_lora_alpha},
    )


class FplPolicy(nn.Module):
    """PEFT-wrapped PI05Policy with the HF Trainer interface: forward(**batch) -> {"loss"}."""

    def __init__(self, settings: PolicySettings, image_size: int, device: str):
        super().__init__()
        self.settings = settings
        self.image_size = image_size
        policy = PI05Policy(pi05_config(settings, image_size, device))
        load_base_weights(policy, settings.base_checkpoint)
        # LeRobot's PEFT entry point freezes every weight, then adds the LoRA adapters.
        self.policy = policy.wrap_with_peft(peft_config=lora_config(settings))
        for name, module in self.pi05_model.named_children():
            if name in TRAINABLE_MODULES:
                module.float().requires_grad_(True)
        # Adapters and the small modules train in fp32; the frozen weights stay in settings.dtype.
        for parameter in self.trainable_parameters().values():
            parameter.data = parameter.data.float()

    @property
    def pi05_model(self) -> nn.Module:
        """The PI05Pytorch module inside the PEFT wrapper."""
        return self.policy.base_model.model.model

    def forward(self, **batch) -> dict[str, torch.Tensor]:
        loss, _ = self.policy(batch)
        return {"loss": loss}

    def trainable_parameters(self) -> dict[str, nn.Parameter]:
        return {name: parameter for name, parameter in self.named_parameters() if parameter.requires_grad}

    def parameter_counts(self) -> dict[str, int]:
        lora = sum(parameter.numel() for name, parameter in self.trainable_parameters().items() if "lora_" in name)
        trainable = sum(parameter.numel() for parameter in self.trainable_parameters().values())
        return {"total": sum(parameter.numel() for parameter in self.parameters()), "trainable": trainable, "lora": lora}

    def save_trainable(self, output_dir: Path) -> None:
        """Only the trained weights (LoRA adapters and the small modules)."""
        output_dir.mkdir(parents=True, exist_ok=True)
        state = {name: parameter.detach().cpu().contiguous() for name, parameter in self.trainable_parameters().items()}
        save_file(state, str(output_dir / TRAINABLE_WEIGHTS_FILE))

    def load_trainable(self, weights: dict[str, torch.Tensor]) -> None:
        """Copy trained weights in; the names must match the trainable parameters exactly."""
        trainable = self.trainable_parameters()
        if set(weights) != set(trainable):
            raise ValueError(f"trainable weights mismatch: missing {sorted(set(trainable) - set(weights))[:5]}, "
                             f"unexpected {sorted(set(weights) - set(trainable))[:5]}")
        with torch.no_grad():
            for name, value in weights.items():
                trainable[name].copy_(value)

    def save_policy(self, output_dir: Path, train_stats_file: Path, policy_info: dict) -> None:
        """A trained policy without merging: the trained weights (fp32), the normalization statistics, and what
        load_policy needs to rebuild it on the same base checkpoint. Merging into the bf16 base weights would round
        the LoRA updates away."""
        self.save_trainable(output_dir)
        shutil.copy(train_stats_file, output_dir / POLICY_STATS_FILE)
        base_source = json.loads((Path(self.settings.base_checkpoint) / "source.json").read_text())
        (output_dir / POLICY_INFO_FILE).write_text(json.dumps({
            **policy_info,
            "settings": asdict(self.settings),
            "image_size": self.image_size,
            "base_checkpoint_sha256": base_source["model_sha256"],
        }, indent=2) + "\n")


def load_policy(policy_dir: Path, device: str) -> tuple[FplPolicy, dict]:
    """Rebuild a policy saved by save_policy: base checkpoint + LoRA wrapper, then the trained weights; fails if the
    base checkpoint is not the one it was trained on. Returns the policy in eval mode and its fpl_policy.json."""
    info = json.loads((policy_dir / POLICY_INFO_FILE).read_text())
    settings = PolicySettings(**info["settings"])
    base_sha256 = json.loads((Path(settings.base_checkpoint) / "source.json").read_text())["model_sha256"]
    if base_sha256 != info["base_checkpoint_sha256"]:
        raise ValueError(f"{settings.base_checkpoint} has model_sha256 {base_sha256}, "
                         f"the policy was trained on {info['base_checkpoint_sha256']}")
    policy = FplPolicy(settings, image_size=int(info["image_size"]), device=device)
    policy.load_trainable(load_file(str(policy_dir / TRAINABLE_WEIGHTS_FILE)))
    return policy.eval(), info


def normalization_stats(stats_file: Path) -> dict[str, dict[str, torch.Tensor]]:
    """Training-split statistics of state and action, as LeRobot's normalizer expects them."""
    stats = json.loads(stats_file.read_text())
    return {
        key: {name: torch.tensor(values, dtype=torch.float32) for name, values in stats[key].items() if name != "count"}
        for key in (OBS_STATE, ACTION)
    }


def make_preprocessor(policy: FplPolicy, stats_file: Path) -> PolicyProcessorPipeline:
    """LeRobot's PI05 input steps on a collated CPU batch: quantile-normalize state and action with the training
    statistics (a database's meta/fpl_train_stats.json or a saved policy's copy), write the state bins into the
    prompt, tokenize with the cached PaliGemma tokenizer."""
    config = policy.policy.config
    return PolicyProcessorPipeline(steps=[
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            # PI05's own mapping: images as they are, quantiles for state and action.
            norm_map=config.normalization_mapping,
            stats=normalization_stats(stats_file),
        ),
        # Bins of the 8 real state values only, as openpi (tokenize before padding); LeRobot's default pads to 32
        # first and would add 24 bins of the padded zeros to the prompt.
        Pi05PrepareStateTokenizerProcessorStep(max_state_dim=len(STATE_NAMES)),
        TokenizerProcessorStep(
            tokenizer=AutoTokenizer.from_pretrained(policy.settings.tokenizer_dir),
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
    ])


def make_postprocessor(policy: FplPolicy, stats_file: Path) -> PolicyProcessorPipeline:
    """LeRobot's PI05 output steps: undo the action's quantile normalization with the training statistics, move to
    the CPU."""
    config = policy.policy.config
    return PolicyProcessorPipeline(
        steps=[
            UnnormalizerProcessorStep(features=config.output_features, norm_map=config.normalization_mapping,
                                      stats=normalization_stats(stats_file)),
            DeviceProcessorStep(device="cpu"),
        ],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
