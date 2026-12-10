"""Replay an archived genome on an explicitly selected route without retraining."""
import argparse
import json
from pathlib import Path
from .artifacts import replay
from .game import Rules
from .neat import Genome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('genome', type=Path)
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--output', type=Path, default=Path('replay.gif'))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    if args.output.exists():
        parser.error('output already exists')
    genome = Genome.deserialize(json.loads(args.genome.read_text()))
    result = replay(genome, args.seed, Rules(steps=args.steps), args.output, 'archived genome')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
