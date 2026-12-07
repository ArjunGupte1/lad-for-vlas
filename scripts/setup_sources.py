#!/usr/bin/env python3
"""Retrieve the exact upstream FPL module without redistributing unlicensed source."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parents[1]


def main():
    """Download and verify the pinned reward-model implementation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fpl', action='store_true', required=True)
    parser.parse_args()
    receipt = json.loads((ROOT / 'third_party/sources.json').read_text())['fpl']
    destination = ROOT / 'third_party/fpl/state_reward_model.py'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        data = destination.read_bytes()
    else:
        with urlopen(receipt['url'], timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != receipt['sha256']:
        raise ValueError('FPL source checksum mismatch')
    destination.write_bytes(data)
    print('Pinned FPL source ready:', destination)


if __name__ == '__main__':
    main()
