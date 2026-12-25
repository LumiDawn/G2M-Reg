#!/usr/bin/env python3
"""Validate existing production features; convert a trusted benchmark pair list."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2mreg.datasets import build_dataset
from g2mreg.evaluation.runner import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, choices=["3dmatch", "3dlomatch", "kitti"]
    )
    parser.add_argument("--descriptor", required=True, choices=["fpfh", "fcgf"])
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--trusted_metadata_pickle",
        type=Path,
        help="Convert only an explicitly trusted benchmark pickle to JSON",
    )
    parser.add_argument("--check_pairs", type=int, default=2)
    args = parser.parse_args()
    if args.check_pairs < 1:
        parser.error("--check_pairs must be positive")
    if args.trusted_metadata_pickle:
        if args.dataset != "3dlomatch":
            parser.error("Metadata conversion is only for 3dlomatch")
        import pickle
        import numpy as np

        def plain(value):
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            return value

        payload = args.trusted_metadata_pickle.read_bytes()
        raw = pickle.loads(payload)
        # Only the production loader's fields are retained, in their original order.
        data = {
            key: plain(raw[key])
            for key in ("src", "tgt", "rot", "trans", "overlap")
            if key in raw
        }
        if not all(key in data for key in ("src", "tgt", "rot", "trans")):
            raise ValueError("Metadata must contain src, tgt, rot, trans")
        if len({len(value) for value in data.values()}) != 1:
            raise ValueError("Metadata fields have unequal lengths")
        data["_source_sha256"] = hashlib.sha256(payload).hexdigest()
        path = Path(args.data_root) / "metadata/3DLoMatch.json"
        serialized = json.dumps(data, allow_nan=False) + "\n"
        if path.exists() and path.read_text() != serialized:
            raise FileExistsError("Refusing to replace different metadata")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized)
    dataset = build_dataset(load_config(args.dataset), args.descriptor, args.data_root)
    for index in range(min(args.check_pairs, len(dataset))):
        dataset[index].validate()
    print(
        f"PASS: {args.dataset} / {args.descriptor}; {len(dataset)} pairs; checked {min(args.check_pairs, len(dataset))}"
    )


if __name__ == "__main__":
    main()
