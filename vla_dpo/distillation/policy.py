"""Native teacher input helpers retained from the recorded English-BC recipe."""
import os
from pathlib import Path
import torch
from transformers import AutoTokenizer
from torch.utils.data import default_collate
from raw_bc.train import EMA as EMA, STATS as STATS
from src.fpl_model import eval_policy as native
from src.fpl_model.policy_data import build_prompt as build_prompt
SOURCE = Path(os.environ.get('FPL_CHECKPOINT', '/data/fpl_model_runs/pi05_fpl_pudding_grid_329_rm-68e8c608_n1092_lora16-32_H16_bs32_lr0.0001_steps11010_bf16_train900_v1_20261201-115604/final'))
DATA = Path(os.environ.get('PERM_TRAIN_ROOT', '/data/pudding_grid_329'))

__all__ = ['SOURCE', 'DATA', 'STATS', 'EMA', 'draw', 'native', 'build_prompt', 'token_check']


def draw(seed):
    generator = torch.Generator().manual_seed(native.noise_seed(str(seed), 0))
    return torch.randn((1, 16, 32), generator=generator).cuda()


def token_check(model, pre, obs, texts):
    tokenizer = AutoTokenizer.from_pretrained(model.settings.tokenizer_dir)
    rows = {}
    for text in sorted(set(texts)):
        b = pre(default_collate([dict(obs, task=text)]))
        mask = b[native.INFERENCE_KEYS[-1]][0]
        ids = b[native.INFERENCE_KEYS[-2]][0][mask.bool()].tolist()
        decoded = tokenizer.decode(ids)
        expected = tokenizer.decode(
            tokenizer.encode("Task: " + text, add_special_tokens=False)
        )
        # Compare using the tokenizer's own Unicode normalization.
        assert (
            not mask.all()
            and expected in decoded
            and "State:" in decoded
            and decoded.rstrip().endswith("Action:")
        ), (text, decoded)
        rows[text] = dict(ids=ids, decoded=decoded)
    assert len({tuple(r["ids"]) for r in rows.values()}) == len(rows)
    return rows
