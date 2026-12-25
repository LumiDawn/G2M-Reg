"""Register one benchmark pair and save a self-contained interactive viewer."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import plotly.graph_objects as go
import torch
from g2mreg.datasets import build_dataset
from g2mreg.evaluation.runner import load_config, pose_errors
from g2mreg.inference.pipeline import setup, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["3dmatch", "3dlomatch", "kitti"], required=True
    )
    parser.add_argument("--descriptor", choices=["fpfh", "fcgf"], default="fpfh")
    parser.add_argument("--variant", choices=["Full", "Fast"], default="Full")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for registration.")
    cfg = load_config(args.dataset)
    db = build_dataset(cfg, args.descriptor, args.data_root)
    if not 0 <= args.index < len(db):
        parser.error(f"Index must be in [0, {len(db)-1}]")
    sample = db[args.index]
    matcher = setup(cfg, args.descriptor, args.variant)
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
    pred = result["pose"]
    re, te = pose_errors(pred, sample.transform)
    title = f"{args.dataset} / {args.descriptor} / {args.variant} / pair {args.index}"
    out = (
        args.output
        or Path("results")
        / f"{args.dataset}_{args.descriptor}_{args.variant}_{args.index}.html"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    print(title, pred.numpy(), sep="\n")
    print(f"RE {re:.3f} deg, TE {te:.3f} cm")
    np.savetxt(out.with_suffix(".txt"), pred.numpy(), fmt="%.10g")
    fig = go.Figure()

    def cloud(points, name, color):
        x, y, z = points.numpy().T
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                name=name,
                marker=dict(size=1.7, color=color, opacity=0.88),
                hoverinfo="skip",
            )
        )

    cloud(sample.tgt_points, "Target", "#0095cc")
    poses = {
        "Input": torch.eye(4),
        "Before ICP": result["final"][result["w"]].cpu(),
        "G2M-Reg": pred,
        "Ground truth": sample.transform,
    }
    buttons = []
    for j, (name, T) in enumerate(poses.items()):
        cloud(sample.src_points @ T[:3, :3].T + T[:3, 3], name, "#efa111")
        fig.data[-1].visible = j == 2
        buttons.append(
            dict(
                method="restyle",
                label=name,
                args=["visible", [True] + [k == j for k in range(4)]],
            )
        )
    axis = dict(visible=False)
    fig.update_layout(
        template="plotly_white",
        title=f"{title}     |     Final RE {re:.2f}°   TE {te:.2f} cm",
        scene=dict(
            aspectmode="data", xaxis=axis, yaxis=axis, zaxis=axis, uirevision="pose"
        ),
        legend=dict(orientation="h", x=0.01, y=0),
        margin=dict(l=8, r=8, b=12, t=120),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                active=2,
                x=0,
                xanchor="left",
                y=1.09,
                buttons=buttons,
            )
        ],
    )
    fig.write_html(
        str(out), include_plotlyjs=True, config=dict(displaylogo=False, scrollZoom=True)
    )
    print(out.resolve())


if __name__ == "__main__":
    main()
