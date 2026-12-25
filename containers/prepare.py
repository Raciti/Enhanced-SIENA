#!/usr/bin/env python3
"""Download and SHA-256-verify official FreeSurfer assets for Docker builds.

Pure Python standard library (works on Linux, macOS, and WSL without Docker).
Downloaded files are cached under .cache/enhanced-siena-assets/.

Examples:
    python3 containers/prepare.py                        # Fetch all assets (SynthSeg + SuperSynth)
    python3 containers/prepare.py --target synthseg      # Fetch only SynthSeg v2 assets (~215 MB)
    python3 containers/prepare.py --target supersynth    # Fetch only SuperSynth assets (~1.07 GB)
    python3 containers/prepare.py --target siena-ss-supersynth
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "containers/common/assets.lock.json"
CACHE_DIR = ROOT / ".cache/enhanced-siena-assets"

TARGET_TO_GROUPS = {
    "all": ("synthseg", "supersynth"),
    "synthseg": ("synthseg",),
    "supersynth": ("supersynth",),
    "siena-vanilla": (),
    "siena-f1": (),
    "siena-f3": (),
    "siena-ss": (),
    "siena-seg": ("synthseg",),
    "siena-ss-seg": ("synthseg",),
    "siena-supersynth": ("supersynth",),
    "siena-ss-supersynth": ("supersynth",),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def download_verified(name: str, url: str, dest: Path, expected_sha: str, expected_size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        actual = sha256_file(dest)
        if actual == expected_sha:
            print(f"[ok]       {name} (cached, sha256 verified)", flush=True)
            return
        raise ValueError(
            f"Cached file checksum mismatch for {dest}:\n"
            f"  expected: {expected_sha}\n"
            f"  actual:   {actual}\n"
            f"Remove the corrupted file and rerun prepare.py."
        )

    size_mb = expected_size / (1024 * 1024)
    print(f"[download] {name} ({size_mb:.1f} MB) ...", flush=True)
    tmp = dest.with_name(dest.name + ".download")
    try:
        urllib.request.urlretrieve(url, tmp)
        actual = sha256_file(tmp)
        if actual != expected_sha:
            raise ValueError(
                f"Downloaded file checksum mismatch for {name} ({url}):\n"
                f"  expected: {expected_sha}\n"
                f"  actual:   {actual}"
            )
        tmp.replace(dest)
        print(f"[verified] {name}", flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--target",
        nargs="+",
        choices=tuple(TARGET_TO_GROUPS.keys()),
        default=["all"],
        help="Asset group(s) or container variant(s) to prepare (default: all).",
    )
    args = parser.parse_args()

    spec = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    groups: list[str] = []
    for target in args.target:
        for group in TARGET_TO_GROUPS[target]:
            if group not in groups:
                groups.append(group)

    if not groups:
        print("No external model downloads are required for the selected target(s).", flush=True)
        return 0

    selected_files: list[str] = []
    for group in groups:
        for rel in spec["groups"][group]:
            if rel not in selected_files:
                selected_files.append(rel)

    for rel in selected_files:
        item = spec["files"][rel]
        download_verified(
            name=rel,
            url=item["url"],
            dest=CACHE_DIR / rel,
            expected_sha=item["sha256"],
            expected_size=item["size"],
        )

    print(f"\nAll requested assets verified under {CACHE_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
