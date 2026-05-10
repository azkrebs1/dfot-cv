"""
Dump the clip IDs and frame ranges that the 10-video interpolation run uses.

Builds the same dataset config as the DFoT command (deterministic via shuffle=False
and seed=0), iterates over the first N dataloader indices, and writes a txt file
with one line per clip:

    clip_id start_frame end_frame sampled_frame_indices

Usage:
    python dump_clip_list.py                  # 10 clips, frame_skip=3, n_frames=8
    python dump_clip_list.py --num 20         # 20 clips
    python dump_clip_list.py --out my.txt     # custom output path
"""

from __future__ import annotations
import argparse
from pathlib import Path

from hydra import compose, initialize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=10)
    parser.add_argument("--frame_skip", type=int, default=3)
    parser.add_argument("--n_frames", type=int, default=8)
    parser.add_argument("--out", default="clip_list.txt")
    args = parser.parse_args()

    overrides = [
        "+name=dump",
        "dataset=realestate10k_mini",
        "algorithm=dfot_video_pose",
        "experiment=video_generation",
        f"dataset.num_eval_videos={args.num}",
        f"dataset.frame_skip={args.frame_skip}",
        f"dataset.n_frames={args.n_frames}",
        "wandb.entity=local",
        "wandb.mode=disabled",
    ]

    with initialize(version_base=None, config_path="configurations"):
        cfg = compose(config_name="config", overrides=overrides)

    # Defer dataset import until after Hydra has set up paths.
    from datasets.video.realestate10k_mini import (
        RealEstate10KMiniAdvancedVideoDataset,
    )

    ds = RealEstate10KMiniAdvancedVideoDataset(cfg.dataset, split="test")

    out_path = Path(args.out)
    with out_path.open("w") as f:
        f.write("# clip_id start_frame end_frame sampled_frames\n")
        for i in range(min(args.num, len(ds))):
            video_idx, clip_idx = ds.get_clip_location(i)
            meta = ds.metadata[video_idx]
            video_length = ds.video_length(meta)
            start = clip_idx
            end = min(clip_idx + ds.n_frames, video_length)
            sampled = list(range(start, end, ds.frame_skip))
            clip_id = Path(meta["video_paths"]).stem
            line = f"{clip_id} {start} {end} {','.join(map(str, sampled))}"
            print(line)
            f.write(line + "\n")

    print(f"\nWrote {out_path.resolve()}")


if __name__ == "__main__":
    main()
