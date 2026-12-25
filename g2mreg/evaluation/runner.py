"""Full evaluation with the frozen production pose metrics and thresholds."""

from pathlib import Path
import hashlib
import json
import platform
import time

import numpy as np
import torch
import yaml

from g2mreg.inference.pipeline import setup, run
from g2mreg.datasets import build_dataset
from g2mreg.evaluation.metrics import pose_errors
from g2mreg.utils.seed import set_seed


def load_config(dataset):
    path = Path(__file__).resolve().parents[2] / "configs" / f"{dataset}.yaml"
    if not path.is_file():
        import sysconfig

        path = (
            Path(sysconfig.get_path("data"))
            / "share/g2mreg/configs"
            / f"{dataset}.yaml"
        )
    with path.open() as stream:
        return yaml.safe_load(stream)


def evaluate_pair(dataset, index, matcher, config, device):
    set_seed(int(config["seed"]))
    sample = dataset[index]
    result = run(
        matcher,
        [
            sample.src_points,
            sample.tgt_points,
            sample.src_features,
            sample.tgt_features,
        ],
        matcher.budget,
    )
    pose = result["pose"]
    gt = sample.transform
    if pose.shape != (4, 4) or not bool(torch.isfinite(pose).all()):
        raise RuntimeError(f"Invalid pose for pair {index}")
    re_deg, te_cm = pose_errors(pose, gt)
    success = (
        re_deg < config["evaluation"]["rre_threshold_deg"]
        and te_cm < config["evaluation"]["rte_threshold_cm"]
    )
    selected = result["w"]
    polished = selected >= matcher.budget["detail"]
    return {
        "index": index,
        "pair_id": sample.pair_id,
        "success": bool(success),
        "RE": re_deg,
        "TE": te_cm,
        "runtime_seconds": float(result["ms"] / 1000),
        "selected_candidate": f"{'polished-parent' if polished else 'candidate'}:{selected}",
        "pose_sha256": hashlib.sha256(
            pose.detach().contiguous().cpu().numpy().tobytes()
        ).hexdigest(),
        "pose": pose.detach().cpu().tolist(),
    }


def evaluate(
    dataset_name,
    descriptor,
    data_root,
    device="cuda:0",
    start=0,
    limit=None,
    output=None,
    variant="Full",
):
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("The frozen production protocol requires a CUDA device")
    torch.cuda.set_device(torch.device(device))
    config = load_config(dataset_name)
    dataset = build_dataset(config, descriptor, data_root)
    end = len(dataset) if limit is None else min(len(dataset), start + limit)
    if not (0 <= start < end) or (limit is not None and limit < 1):
        raise ValueError("Requested pair range is empty or invalid")
    destination = Path(output or f"results/{dataset_name}_{descriptor}_{variant}.json")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}; choose --output")
    matcher = setup(config, descriptor, variant)
    # Production uses one excluded warm-up per worker and resets RNG per pair.
    evaluate_pair(dataset, 0, matcher, config, device)
    started = time.perf_counter()
    rows = []
    for index in range(start, end):
        rows.append(evaluate_pair(dataset, index, matcher, config, device))
        print(f'Pair {index + 1}/{end}: success={rows[-1]["success"]}', flush=True)
    elapsed = time.perf_counter() - started
    successful = [r for r in rows if r["success"]]
    mean = lambda key: (
        float(np.mean([r[key] for r in successful])) if successful else None
    )
    result = {
        "variant": variant,
        "dataset": dataset_name,
        "descriptor": descriptor,
        "pairs": len(rows),
        "total_dataset_pairs": len(dataset),
        "start": start,
        "end_exclusive": end,
        "partial": start != 0 or end != len(dataset),
        "RR": 100.0 * len(successful) / len(rows),
        "RE": mean("RE"),
        "TE": mean("TE"),
        "mean_runtime_seconds": float(np.mean([r["runtime_seconds"] for r in rows])),
        "evaluation_wall_seconds": elapsed,
        "units": {"RR": "percent", "RE": "degrees", "TE": "cm", "runtime": "seconds"},
        "runtime_definition": "single-pair matcher latency, synchronized CUDA, excludes loading and warm-up",
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(torch.device(device)),
        },
        "per_pair": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    for label, value in [
        ("Dataset", dataset_name),
        ("Descriptor", descriptor),
        ("Pairs", len(rows)),
        ("RR", result["RR"]),
        ("RE", result["RE"]),
        ("TE", result["TE"]),
        ("Mean runtime", result["mean_runtime_seconds"]),
    ]:
        print(f"{label}: {value}")
    print(f"Saved: {destination}")
    return result
