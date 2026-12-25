# G2M-Reg

Training-free rigid point cloud registration from precomputed FPFH or FCGF features.
The estimator refines correspondences, ranks pose hypotheses using matching,
surface and structural evidence, and refines the selected alignment with multi-scale ICP.
Full and Fast use different computation budgets.

[Attribution](THIRD_PARTY.md)

## 1. Install

On Linux, run the following commands from the repository root. Tested with an RTX 3090,
Python 3.9 and PyTorch 2.5.1 (CUDA 12.4). Use an NVIDIA driver compatible
with this build. The Triton kernels require CUDA. No training or model download is needed.

~~~bash
nvidia-smi
conda create -n g2mreg python=3.9 -y
conda activate g2mreg
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch, triton; print(torch.cuda.get_device_name(0))"
~~~

## 2. Download test features

Download and extract these external archives using the links from
[SC²-PCR++](https://github.com/ZhiChen902/SC2-PCR-plusplus).
Point the commands below at the extracted directories. Use both descriptor sets.

| Benchmark | Test pairs | Files |
|---|---:|---|
| 3DMatch | 1,623 | [Indoor features and ground truth](https://drive.google.com/file/d/1kRwuTHlNPr9siENcEMddCO23Oaq0cz-X/view?usp=sharing) |
| 3DLoMatch | 1,781 | Same indoor features plus the [PointDSC pair list](https://github.com/XuyangBai/PointDSC/blob/master/misc/3DLoMatch.pkl) |
| KITTI | 555 | [Outdoor feature pairs](https://drive.google.com/drive/folders/1sxkHYjWHhSUE3IcvmZ2p1ziw1LqJqqfc?usp=sharing) |

[PointDSC features](https://drive.google.com/file/d/1zuf6NSD3-dHtTpk34iHtxAf8DQx3Y7RH/view?usp=sharing)
are an alternative indoor feature source. Check file names and supply matching
gt_result logs. Raw scans alone cannot be passed to these scripts.

~~~text
data/
  3DMatch/
    fragments/<scene>/cloud_bin_<id>_{fpfh,fcgf}.npz
    gt_result/<scene>-evaluation/gt.log
    metadata/3DLoMatch.json                 # generated below
  KITTI/
    fpfh_test/pair_0.npz ...
    fcgf_test/pair_0.npz ...
~~~

Indoor archives need xyz and feature arrays. KITTI pairs need xyz0, xyz1,
features0, features1 and gt_trans. Coordinates are in metres.

~~~bash
python tools/prepare_data.py --dataset 3dmatch --descriptor fpfh --data_root data/3DMatch
bash tools/prepare_low_overlap.sh data/3DMatch
python tools/prepare_data.py --dataset kitti --descriptor fcgf --data_root data/KITTI
~~~

The helper checks the SHA-256 of PointDSC metadata before converting to JSON.
If direct download fails, download the raw pickle from the link above and append
its local path to the helper command. Do not substitute a different pair ordering
or load unknown pickles. Validation reads two pairs by default.

## 3. Explore one registration

~~~bash
python tools/demo.py --dataset 3dlomatch --descriptor fpfh --index 1701 --data_root data/3DMatch
python tools/demo.py --dataset 3dmatch --descriptor fcgf --variant Fast --index 0 --data_root data/3DMatch
python tools/demo.py --dataset kitti --descriptor fcgf --index 0 --data_root data/KITTI
~~~

Open the HTML file in results/ locally in a WebGL browser. Drag to rotate,
scroll to zoom and switch between input, pre-ICP, final and ground truth.
Orange is the source and blue the target. The displayed errors refer to the final
estimate. The adjacent TXT file stores its 4 × 4 source-to-target matrix.
The viewer embeds the sampled points. Keep exported files local.

## 4. Evaluate

~~~bash
python tools/evaluate.py --dataset 3dmatch --descriptor fpfh --data_root data/3DMatch --limit 5 --output results/smoke.json
~~~

Omit --limit for all pairs. The first run compiles GPU kernels.
Each evaluation writes a JSON report and refuses to overwrite an existing file.
Use a new --output for repeat runs. Run the complete matrix with Bash:

~~~bash
for dataset in 3dmatch 3dlomatch kitti; do
  root=data/3DMatch
  if [ "$dataset" = kitti ]; then root=data/KITTI; fi
  for feature in fpfh fcgf; do
    for variant in Fast Full; do
      python tools/evaluate.py --dataset "$dataset" --descriptor "$feature" --variant "$variant" --data_root "$root" || exit 1
    done
  done
done
~~~

See configs/ for benchmark thresholds, g2mreg/datasets/ for input conventions,
g2mreg/core/ and g2mreg/inference/ for the estimator, and g2mreg/evaluation/
for metrics. Keep the same features and pair order when comparing runs.
