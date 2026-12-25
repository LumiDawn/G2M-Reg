#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2mreg.evaluation.runner import evaluate


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate G2M-Reg on precomputed features"
    )
    parser.add_argument(
        "--dataset", required=True, choices=["3dmatch", "3dlomatch", "kitti"]
    )
    parser.add_argument("--descriptor", required=True, choices=["fpfh", "fcgf"])
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, help="Smoke subset; omitted means complete benchmark"
    )
    parser.add_argument("--output", help="Default: results/<dataset>_<descriptor>_<variant>.json")
    parser.add_argument("--variant", choices=["Full", "Fast"], default="Full")
    args = parser.parse_args()
    evaluate(
        args.dataset,
        args.descriptor,
        args.data_root,
        args.device,
        args.start,
        args.limit,
        args.output,
        args.variant,
    )


if __name__ == "__main__":
    main()
