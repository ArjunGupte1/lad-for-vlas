"""CLI for the current matched-start pipeline."""
import argparse
from importlib import import_module
import sys

COMMANDS = {
    'eval-download': 'evaluation_download',
    'eval-inference': 'evaluation_inference',
    'eval-set': 'evaluation_set',
    'eval-policy': 'evaluation_policy',
    'eval-rollout': 'evaluation_rollout',
    'eval-score': 'evaluation_scoring',
    'generate': 'generate',
    'convert-fpl': 'convert_fpl',
    'calibrate-ties': 'tie_thresholds',
    'prepare-hf': 'hf_dataset',
    'rewrite': 'rewrite',
    'calibrate': 'calibrate',
    'evaluate-trajectory': 'evaluate_trajectory',
    'convert-dpo': 'convert_dpo',
}


def main():
    parser = argparse.ArgumentParser(description='LIBERO-PeRM matched-start preference pipeline')
    parser.add_argument('command', choices=COMMANDS)
    if len(sys.argv) == 1 or sys.argv[1] in ('-h', '--help'):
        parser.print_help()
        return
    if sys.argv[1] not in COMMANDS:
        parser.error(f'unknown command: {sys.argv[1]}')
    module = COMMANDS[sys.argv.pop(1)]
    import_module('.' + module, __package__).main()


if __name__ == '__main__':
    main()
