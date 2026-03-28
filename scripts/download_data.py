#!/usr/bin/env python3
"""Download crossword puzzle data for ccross training.

Usage:
    # Download clue-answer CSV only (~100MB):
    python scripts/download_data.py --clues-only --output data/raw

    # Also organize a local .puz archive:
    python scripts/download_data.py --output data/raw --puz-dir /path/to/puz/archive

Data sources:
    Clue-answer pairs: cryptics.georgeho.org/data/clues.csv
        ~500k cryptic and standard clue-answer pairs in CSV format.
        Columns: clue, answer, definition, puzzle_date, source, ...

    .puz grids: point --puz-dir at any local directory of .puz files.
        Free .puz archives exist on GitHub (search "crossword puz archive").
        The XD corpus (github.com/century-arcade/xd) is large but uses .xd format;
        tools to convert .xd → .puz exist separately.
"""
import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

CLUE_CSV_URL = "https://cryptics.georgeho.org/data/clues.csv"


def download_file(url: str, dest: Path) -> None:
    print(f"  Downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        while chunk := resp.read(65536):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100 * downloaded // total
                print(f"\r  {pct:3d}%  {downloaded:>10,} / {total:,} bytes", end="", flush=True)
    print(f"\n  Saved to {dest}")


def organize_puz_files(src: Path, dest: Path) -> int:
    """Recursively copy .puz files from src into dest (flat layout)."""
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for puz_file in src.rglob("*.puz"):
        target = dest / puz_file.name
        if not target.exists():
            shutil.copy2(puz_file, target)
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="data/raw",
                        help="Root output directory (default: data/raw)")
    parser.add_argument("--clues-only", action="store_true",
                        help="Only download the clue-answer CSV; skip .puz organization")
    parser.add_argument("--puz-dir", default=None,
                        help="Local directory of .puz files to organize into --output/puzzles/")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # 1. Clue-answer CSV
    clues_dest = output / "clues.csv"
    if clues_dest.exists():
        print(f"[skip] {clues_dest} already exists — delete it to re-download")
    else:
        print("[1/2] Downloading clue-answer CSV...")
        try:
            download_file(CLUE_CSV_URL, clues_dest)
        except Exception as exc:
            print(f"\n[error] Download failed: {exc}", file=sys.stderr)
            print(f"  Manual download: {CLUE_CSV_URL}", file=sys.stderr)
            return 1

    if args.clues_only:
        print("\nDone. Run without --clues-only and with --puz-dir to add puzzle grids.")
        return 0

    # 2. .puz files
    puz_dest = output / "puzzles"
    if args.puz_dir:
        src = Path(args.puz_dir)
        if not src.is_dir():
            print(f"[error] --puz-dir '{src}' is not a directory", file=sys.stderr)
            return 1
        print(f"[2/2] Organizing .puz files from {src} ...")
        count = organize_puz_files(src, puz_dest)
        print(f"[ok]  Copied {count} new .puz files to {puz_dest}/")
    else:
        print("[2/2] No --puz-dir given — skipping .puz organization.")
        print("      Re-run with --puz-dir /path/to/archive when you have puzzle files.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
