#!/usr/bin/env python3
"""Download crossword puzzle data for ccross training.

Usage:
    # Download clue-answer TSV (~88 MB zip → 254 MB TSV, 7.6M pairs):
    python scripts/download_data.py --clues-only --output data/raw

    # Download both clue pairs and full puzzle grids:
    python scripts/download_data.py --output data/raw

    # Skip puzzles, skip clues, just print what would happen:
    python scripts/download_data.py --dry-run

Data sources:
    Clue-answer pairs: xd.saul.pw/xd-clues.zip
        7,575,926 clue-answer pairs from 42 publishers (NYT, LAT, WSJ, etc.)
        Columns: pubid, year, answer, clue  (tab-separated)
        Extracts to: data/raw/xd-clues.tsv

    Full puzzle grids: xd.saul.pw/xd-puzzles.zip
        86,628 complete puzzles in .xd format (plain-text grid + clues + answers)
        Extracts to: data/raw/xd-puzzles/ (one .xd file per puzzle)
        Used for GNN training (Phase 3). Requires an .xd parser (see Phase 3 plan).

Alternative clue source (no unzip needed):
    huggingface.co/datasets/albertxu/CrosswordQA — 6.78M pairs as CSV
    wget "https://huggingface.co/datasets/albertxu/CrosswordQA/resolve/main/train.csv"
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

XD_CLUES_URL = "https://xd.saul.pw/xd-clues.zip"
XD_PUZZLES_URL = "https://xd.saul.pw/xd-puzzles.zip"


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


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    print(f"  Extracting {zip_path.name} ...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    print(f"  Extracted to {dest_dir}/")


def download_clues(output: Path) -> bool:
    """Download and extract xd-clues.zip → output/xd-clues.tsv"""
    tsv_dest = output / "xd-clues.tsv"
    if tsv_dest.exists():
        print(f"[skip] {tsv_dest} already exists — delete it to re-download")
        return True

    zip_dest = output / "xd-clues.zip"
    if not zip_dest.exists():
        print("[1/2] Downloading clue-answer pairs (xd-clues.zip, ~88 MB)...")
        try:
            download_file(XD_CLUES_URL, zip_dest)
        except Exception as exc:
            print(f"\n[error] Download failed: {exc}", file=sys.stderr)
            print(f"  Manual: wget {XD_CLUES_URL}", file=sys.stderr)
            return False

    print("[1/2] Extracting clues...")
    extract_zip(zip_dest, output / "_xd_clues_tmp")
    # The zip extracts to xd/clues.tsv inside the temp dir
    extracted = output / "_xd_clues_tmp" / "xd" / "clues.tsv"
    if not extracted.exists():
        # Fallback: search for any .tsv in the extracted content
        matches = list((output / "_xd_clues_tmp").rglob("*.tsv"))
        if not matches:
            print(f"[error] Could not find clues.tsv inside {zip_dest}", file=sys.stderr)
            return False
        extracted = matches[0]

    extracted.rename(tsv_dest)
    (output / "_xd_clues_tmp").rmdir() if (output / "_xd_clues_tmp").exists() else None
    zip_dest.unlink(missing_ok=True)
    print(f"[ok]  Clue-answer pairs saved to {tsv_dest}")
    print(f"      Columns: pubid, year, answer, clue  (tab-separated, ~7.6M rows)")
    return True


def download_puzzles(output: Path) -> bool:
    """Download and extract xd-puzzles.zip → output/xd-puzzles/"""
    puzzles_dir = output / "xd-puzzles"
    if puzzles_dir.exists() and any(puzzles_dir.iterdir()):
        print(f"[skip] {puzzles_dir}/ already exists and is non-empty")
        return True

    zip_dest = output / "xd-puzzles.zip"
    if not zip_dest.exists():
        print("[2/2] Downloading full puzzle grids (xd-puzzles.zip, ~178 MB)...")
        try:
            download_file(XD_PUZZLES_URL, zip_dest)
        except Exception as exc:
            print(f"\n[error] Download failed: {exc}", file=sys.stderr)
            print(f"  Manual: wget {XD_PUZZLES_URL}", file=sys.stderr)
            return False

    print("[2/2] Extracting puzzles...")
    extract_zip(zip_dest, puzzles_dir)
    zip_dest.unlink(missing_ok=True)
    count = sum(1 for _ in puzzles_dir.rglob("*.xd"))
    print(f"[ok]  {count} .xd puzzle files in {puzzles_dir}/")
    print(f"      Format: plain-text grid + clues + answers per file")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", default="data/raw",
                        help="Root output directory (default: data/raw)")
    parser.add_argument("--clues-only", action="store_true",
                        help="Only download clue-answer TSV; skip puzzle grids")
    parser.add_argument("--puzzles-only", action="store_true",
                        help="Only download puzzle grids; skip clue TSV")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be downloaded without downloading")
    args = parser.parse_args()

    if args.dry_run:
        print("Would download:")
        if not args.puzzles_only:
            print(f"  {XD_CLUES_URL}  →  {args.output}/xd-clues.tsv  (~88 MB zip)")
        if not args.clues_only:
            print(f"  {XD_PUZZLES_URL}  →  {args.output}/xd-puzzles/  (~178 MB zip)")
        return 0

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if not args.puzzles_only:
        if not download_clues(output):
            return 1

    if not args.clues_only:
        if not download_puzzles(output):
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
