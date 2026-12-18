#!/usr/bin/env python3
"""Harvest crowded-scene Pexels clips for Vidgin VAE part-2 (Sheroz 2026-12-18).

Reuses harvest_urls.py page parsing, but fixes its variant choice for the
R11 geometry: harvest_urls.choose_variant prefers 360p (tiny-training era);
VAE prep needs a portrait-croppable source >=720 wide, so here we prefer
the smallest variant whose short side is >=720 (hd_720_1280 / hd_1080_1920
style names), falling back to the largest available.

Output: crowded_manifest.jsonl with {file, source_url, query} entries in the
same shape prepare_local_clips.py consumes, plus crowded_urls.txt.
Dedupe: against an existing manifest (--exclude-manifest, R11 part-1) by
Pexels video ID extracted from source_url, and within the harvest itself.

License: Pexels License — free to use, attribution not required but kept
here via source_url per clip. Do not redistribute the raw clips as stock.

Usage:
  python scripts/harvest_crowded.py --target 300 \
      --exclude-manifest r11_part1_manifest.jsonl --out-dir crowded_src
  # then download each source_url to <out-dir>/<file> (curl), tar, upload
  # to Drive link-shared, fill IDs into kaggle_vae130_crowded_t4x2.ipynb
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harvest_urls import extract_pexels_urls, fetch, pexels_page_url  # noqa: E402

QUERIES = [
    "crowd of people walking", "busy city street people", "crowded market",
    "people crossing street crowd", "train station crowd", "festival crowd",
    "busy shopping street", "crowded beach people", "people queue city",
    "rush hour pedestrians", "street market people", "concert crowd",
    "airport terminal people", "busy sidewalk", "crowd timelapse city",
]
VID_RE = re.compile(r"video-files/(\d+)/")
DIMS_RE = re.compile(r"_(\d+)_(\d+)_")


def choose_hd_variant(variants: list[str]) -> str | None:
    """Smallest variant with short side >=720; else largest available."""
    scored = []
    for v in variants:
        m = DIMS_RE.search(v)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            scored.append((min(w, h), v))
    if not scored:
        return variants[0] if variants else None
    ok = [s for s in scored if s[0] >= 720]
    return (min(ok) if ok else max(scored))[1]


def excluded_ids(path: str | None) -> set[str]:
    ids: set[str] = set()
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                url = json.loads(line).get("source_url", "")
            except json.JSONDecodeError:
                continue
            m = VID_RE.search(url)
            if m:
                ids.add(m.group(1))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--pages", type=int, default=8, help="pages per query")
    ap.add_argument("--exclude-manifest", default=None)
    ap.add_argument("--out-dir", default="crowded_src")
    ap.add_argument("--delay", type=float, default=0.5)
    args = ap.parse_args()

    seen = excluded_ids(args.exclude_manifest)
    print(f"excluding {len(seen)} existing Pexels IDs")
    entries: list[dict] = []
    for query in QUERIES:
        for page in range(1, args.pages + 1):
            if len(entries) >= args.target:
                break
            try:
                html = fetch(pexels_page_url(query, page))
            except Exception as e:  # noqa: BLE001
                print(f"[warn] {query!r} p{page}: {e}", file=sys.stderr)
                continue
            for vid, variants in extract_pexels_urls(html).items():
                if vid in seen or len(entries) >= args.target:
                    continue
                v = choose_hd_variant(variants)
                if not v:
                    continue
                seen.add(vid)
                entries.append({
                    "file": f"crowded_{vid}.mp4",
                    "source_url": f"https://videos.pexels.com/video-files/{vid}/{vid}-{v}.mp4",
                    "query": query,
                })
            time.sleep(args.delay)
        print(f"{query!r}: total {len(entries)}", flush=True)
        if len(entries) >= args.target:
            break

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "crowded_manifest.jsonl"), "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(args.out_dir, "crowded_urls.txt"), "w") as f:
        for e in entries:
            f.write(e["source_url"] + "\n")
    print(f"wrote {len(entries)} entries -> {args.out_dir}/crowded_manifest.jsonl")
    print("next: curl-download each source_url to <out-dir>/<file>, tar+split,")
    print("upload to Drive link-shared, fill IDs into the crowded notebook.")


if __name__ == "__main__":
    main()
