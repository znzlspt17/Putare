"""Command-line entry point."""
import argparse
import json
from pathlib import Path
from .pipeline import STAGES, run_stage


def main(argv=None):
    parser = argparse.ArgumentParser(prog='putare_ternary')
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    print(run_stage(args.stage, config, args.run_dir))


if __name__ == '__main__':
    main()
