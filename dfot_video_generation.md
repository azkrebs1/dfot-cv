# Generating DFoT Videos for the Action-Conditioned Pipeline

This doc covers using the pretrained
[Diffusion Forcing Transformer](https://github.com/kwsong0113/diffusion-forcing-transformer)
(DFoT, ICML 2025) to produce per-clip videos that feed into our IDM consistency
and pseudo-labeling experiments. The DFoT repo is expected to live as a sibling
directory:

```
final_project/
├── action_conditioned_diffusion/   ← this repo
└── diffusion-forcing-transformer/  ← cloned from kwsong0113/diffusion-forcing-transformer
```

All commands below are run from inside `diffusion-forcing-transformer/`.

## Why these videos exist

For each test-set clip we want **two** 8-frame videos at the same fps and
resolution:

- a **DFoT prediction** conditioned on the clip's first and last frames + the
  clip's per-frame camera poses (interpolation mode), and
- the matching **ground truth** sub-clip.

Downstream:
1. Run inverse dynamics on consecutive frame pairs of *both* videos → recovered
   6D twists.
2. Compare to the dataset twists (`se3_log(relative_pose(P))`) for the same
   frames → faithfulness metric for DFoT's pose conditioning.
3. (Later) Same pipeline on action-conditioned DFoT outputs once we wire that
   in.

The three video sets must have **identical format** (no side-by-side concat, no
border annotations, same fps, same resolution) for the IDM comparison to be
apples-to-apples.

## One-time setup

### 1. Clone DFoT and build its env

```bash
conda create -y -n dfot python=3.10
conda activate dfot
# Match torch CUDA build to your driver — check `nvidia-smi` first.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
cd diffusion-forcing-transformer
pip install -r requirements.txt
# torchmetrics 0.11.4 imports pkg_resources, removed in setuptools 82+:
pip install "setuptools<81"
```

### 2. Patches

The upstream repo doesn't run cleanly on Windows or as a research baseline for
our pipeline. The following edits are **required**.

| File | Purpose |
|------|---------|
| `configurations/dataset_experiment/realestate10k_mini_video_generation.yaml` | Replace the broken Linux-symlink shim with the real content from `realestate10k_video_generation.yaml`. Without this, `algorithm.diffusion.training_schedule` is missing and the model fails to build. |
| `main.py:63` | Wrap `symlink_to(...)` in `try/except OSError` so the `latest-run` convenience symlink failure on Windows doesn't kill the run. |
| `datasets/video/base_video.py` (`load_metadata`) | On Windows, alias `pathlib.PosixPath = pathlib.WindowsPath` before `torch.load` so the upstream-pickled metadata can be unpickled. |
| `datasets/video/base_video.py` (`__getitem__`) | Print `[clip] dataloader_idx=… clip_id=… start=… end=… sampled_frames=…` for non-training splits. Lets us trace which clips were generated. |
| `utils/logging_utils.py` (`log_video`) | (a) Set wandb playback fps to 4. (b) Add `separate_videos: bool = False`; when True, save generated and ground-truth videos as separate wandb artifacts (no concat, no red borders). |
| `algorithms/dfot/dfot_video.py:783` | Pass `separate_videos=True` from `_log_videos` so validation outputs match the unconditioned/action-conditioned format. |
| `dump_clip_list.py` (new) | Standalone script to enumerate the deterministic clip selection without running DFoT. |

These patches are checked in on the working branch of our DFoT clone.

### 3. Wandb

DFoT's entry-point `main.py` requires a wandb entity even when wandb is
disabled. We use `wandb.entity=local wandb.mode=offline` for all runs. Offline
mode creates the logger object (so `_log_videos` actually fires) but doesn't
hit the network. Files land under `outputs/<date>/<time>/wandb/offline-run-*/`.

## The dataset

The `realestate10k_mini` config auto-downloads on first run (~1.7 GB) to
`data/real-estate-10k-mini/`:

- `test_256/<clip_id>.mp4` — preprocessed video at 10 fps, 256×256.
- `test_poses/<clip_id>.pt` — `(N, 18)` pose tensor, one row per mp4 frame
  (timestamp + intrinsics + 12-D extrinsic).
- `metadata/test.pt` — pickled list of clip metadata (auto-loaded, needs the
  Windows PosixPath patch).

The mini test set has 500 clips after filtering for length ≥ 22 source frames
(needed because we use `n_frames=8`, `frame_skip=3` ⇒ 22 source frames per
clip).

## Frame timing

DFoT samples `n_frames` frames at `frame_skip` source-frame spacing.

| Knob | Value | Meaning |
|------|-------|---------|
| `dataset.n_frames` | `8` | 8 frames per generated video |
| `dataset.frame_skip` | `3` | sample every 3rd source frame ⇒ 3.33 fps semantic |
| source mp4 fps | `10` | hardcoded `VideoPreprocessingMp4FPS` |
| total source span | `(8 - 1) * 3 + 1 = 22` source frames | ≈ 2.2 s of source motion |
| playback fps | `4` (patched) | 8 frames play in 2.0 s |

Note: 4 fps semantic is not exactly achievable from a 10 fps source (would need
`frame_skip=2.5`). `frame_skip=3` (3.33 fps semantic) is the closest integer.

## Workflow

### Step 1 — verify with a single clip

Confirms the env, patches, and download path before committing to a long run.
~1–3 minutes on a 3070.

```powershell
python -m main +name=interp_one `
  dataset=realestate10k_mini algorithm=dfot_video_pose `
  experiment=video_generation @diffusion/continuous `
  load=pretrained:DFoT_RE10K.ckpt `
  'experiment.tasks=[validation]' `
  experiment.validation.data.shuffle=False `
  dataset.frame_skip=3 dataset.n_frames=8 dataset.num_eval_videos=1 `
  experiment.validation.batch_size=1 `
  algorithm.tasks.prediction.enabled=False `
  algorithm.tasks.interpolation.enabled=True `
  algorithm.tasks.interpolation.history_guidance.name=vanilla `
  +algorithm.tasks.interpolation.history_guidance.guidance_scale=4.0 `
  algorithm.tasks.interpolation.max_batch_size=1 `
  wandb.mode=offline wandb.entity=local `
  'algorithm.logging.metrics=[lpips,mse,psnr,ssim]'
```

(Paste as one line; the backticks above are PowerShell line-continuation —
remove them on bash/zsh.)

Outputs land at
`outputs/<date>/<time>/wandb/offline-run-*/files/media/videos/interpolation_vis/`
as `video_0_gen_*.gif` and `video_0_gt_*.gif`.

### Step 2 — dump the clip list

Without running DFoT, enumerate the clip IDs and frame indices the next run
will use. Selection is deterministic with `shuffle=False` and `random.seed(0)`,
so this list is exactly what DFoT will iterate.

```powershell
python dump_clip_list.py --num 298 --out clip_list_298.txt
```

Each line:

```
<clip_id> <start_frame> <end_frame> <sampled_frame_indices>
```

The `i`-th line corresponds to `video_{i-1}_*.gif` in the DFoT output.

### Step 3 — full test set (298 clips)

Same command as step 1 with `dataset.num_eval_videos=298` and a higher
`max_num_videos` cap (the dataset_experiment override sets it to 256 by
default, which would silently drop 42 videos).

```powershell
python -m main +name=interp_298 `
  dataset=realestate10k_mini algorithm=dfot_video_pose `
  experiment=video_generation @diffusion/continuous `
  load=pretrained:DFoT_RE10K.ckpt `
  'experiment.tasks=[validation]' `
  experiment.validation.data.shuffle=False `
  dataset.frame_skip=3 dataset.n_frames=8 dataset.num_eval_videos=298 `
  experiment.validation.batch_size=1 `
  algorithm.tasks.prediction.enabled=False `
  algorithm.tasks.interpolation.enabled=True `
  algorithm.tasks.interpolation.history_guidance.name=vanilla `
  +algorithm.tasks.interpolation.history_guidance.guidance_scale=4.0 `
  algorithm.tasks.interpolation.max_batch_size=1 `
  wandb.mode=offline wandb.entity=local `
  'algorithm.logging.metrics=[lpips,mse,psnr,ssim]' `
  algorithm.logging.max_num_videos=298
```

Expected runtime on a single RTX 3070: **~6–7 hours** (≈80 s per clip
sampling + wandb encoding overhead). Run overnight.

## Output layout

After step 3:

```
outputs/<date>/<time>/wandb/offline-run-<id>/files/media/videos/interpolation_vis/
  video_0_gen_<step>_<hash>.gif      ← DFoT-generated
  video_0_gt_<step>_<hash>.gif       ← ground truth
  video_1_gen_<step>_<hash>.gif
  video_1_gt_<step>_<hash>.gif
  ...
  video_297_gen_<step>_<hash>.gif
  video_297_gt_<step>_<hash>.gif
```

596 files total (298 × 2). The hex hash is wandb-internal and meaningless;
identify a video by the leading `_<index>_` and `_gen` / `_gt` suffix.

The first and last frame of every `_gen` video are pixel-identical to the
matching `_gt` (interpolation mode replaces context-frame predictions with
ground truth — see `_sample_all_videos`). Only the middle 6 frames are
generated. This will also be true of the action-conditioned pipeline, so the
formats stay aligned.

## Mapping back to ground-truth poses

For each clip in `clip_list_298.txt`:

```python
import torch
from pathlib import Path

DATA = Path("../diffusion-forcing-transformer/data/real-estate-10k-mini")

with open("../diffusion-forcing-transformer/clip_list_298.txt") as f:
    next(f)  # skip header
    for line in f:
        clip_id, start, end, sampled = line.split()
        sampled = list(map(int, sampled.split(",")))
        poses = torch.load(DATA / "test_poses" / f"{clip_id}.pt", weights_only=False)
        gt_poses = poses[sampled]   # shape (8, 18)
        # Drop the 6 unused intrinsics columns to recover the 12-D extrinsic
        # the DFoT model conditioned on:
        gt_extrinsic = torch.cat([gt_poses[:, :4], gt_poses[:, 6:]], dim=-1)  # (8, 16)
```

These are the same poses DFoT used for conditioning during generation. Pair
them by index with `video_<i>_gen.gif` to compare predicted motion vs.
intended motion via the IDM.

## Known limitations

- Single-GPU 3070 runtime is ~80 s/clip; this is the bottleneck for any
  experimental iteration. For real iteration, move the DFoT job to MIT
  Engaging (GPU partition with `--gres=gpu:1`).
- FID/FVD/IS metrics are unstable below ~50 samples; we drop them via
  `algorithm.logging.metrics=[lpips,mse,psnr,ssim]`. Re-add them only when the
  sample count is high enough.
- DFoT conditions on **camera poses**, not 6D twists. The IDM produces twists.
  Convert via `pose_t = pose_{t-1} @ se3_exp(twist_{t-1})` before re-feeding.
