#!/usr/bin/env python3
"""Prepare a FolderClipDataset from LOCAL source mp4s (no downloads).

Reproduces the R11 part-1 prep exactly as r11_prep_driver.py ran it on
Colab, minus MiDaS depth (depth is DiT conditioning only; train_vae never
reads it) and minus chunking/conveyor banking:

  prepare_clips.py --source urls (file://...) --frames 65
      --width 720 --height 1280 --crop center
      --min-sharpness 0 --min-motion 0 --max-motion 1000 --min-aesthetic 0

i.e. per source: decode, center temporal window of 65 frames at native
fps (even stride, select_frame_indices), center aspect-crop to 720x1280
portrait, area-resize, too-dark floor (mean < 25) + quality filters with
the zeroed thresholds above, content-hash dedupe. Output: flat dir of
clip_NNNNNN.npy uint8 (65,1280,720,3) + manifest.jsonl
{file, caption, caption_source: "filename", source_url: "file://..."}.

Usage:
  python scripts/prepare_local_clips.py --src-dir /kaggle/working/src \
      --manifest r11_part1_manifest.jsonl --out /kaggle/working/data
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prepare_clips import build_clip, caption_from_filename, content_hash, decode_video

# The exact zeroed quality thresholds r11_prep_driver.py passed.
R11_THRESHOLDS = {
    "sharpness_min": 0.0,
    "motion_min": 0.0,
    "motion_max": 1000.0,
    "aesthetic_min": 0.0,
}


def prepare(src_dir: str, entries: list[dict], out: str,
            frames: int = 65, width: int = 720, height: int = 1280) -> dict:
    os.makedirs(out, exist_ok=True)
    kept = 0
    reasons: dict[str, int] = {}
    seen: set[str] = set()
    manifest_path = os.path.join(out, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for n, e in enumerate(entries, start=1):
            path = os.path.join(src_dir, e["file"])
            try:
                decoded = decode_video(path, want_frames=frames)
            except Exception as exc:  # noqa: BLE001 - per-clip, keep going
                reasons["decode_error"] = reasons.get("decode_error", 0) + 1
                print(f"[{n}/{len(entries)}] skip decode {e['file']}: {exc}",
                      flush=True)
                continue
            clip, reason = build_clip(
                decoded, frames, width, resize_method="area",
                thresholds=dict(R11_THRESHOLDS), crop="center",
                out_w=width, out_h=height)
            if clip is None:
                reasons[reason] = reasons.get(reason, 0) + 1
                print(f"[{n}/{len(entries)}] skip {e['file']}: {reason}",
                      flush=True)
                continue
            h = content_hash(clip)
            if h in seen:
                reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                continue
            seen.add(h)
            kept += 1
            name = f"clip_{kept:06d}.npy"
            np.save(os.path.join(out, name), clip)
            rec = {"file": name,
                   "caption": caption_from_filename(e["file"]),
                   "caption_source": "filename",
                   "source_url": f"file://{path}"}
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            if kept % 25 == 0:
                print(f"[{n}/{len(entries)}] kept {kept}", flush=True)
    report = {"kept": kept, "seen": len(entries), "reasons": reasons,
              "frames": frames, "width": width, "height": height,
              "depth": False}
    with open(os.path.join(out, "prep_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"kept {kept}/{len(entries)} clips -> {out}  skipped {reasons}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--manifest", required=True,
                    help="pool manifest jsonl; each line has a 'file' mp4 name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=65)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=1280)
    args = ap.parse_args()
    with open(args.manifest, encoding="utf-8") as f:
        entries = [json.loads(l) for l in f if l.strip()]
    report = prepare(args.src_dir, entries, args.out,
                     args.frames, args.width, args.height)
    if report["kept"] == 0:
        sys.exit("error: no clips kept")


if __name__ == "__main__":
    main()
