"""Download Oracle's Elixir yearly pro match CSVs from their public Google Drive folder.

Usage:
    python -m draft_analysis.data.download            # all years not yet downloaded
    python -m draft_analysis.data.download 2025 2026  # only these years
    python -m draft_analysis.data.download --force 2026  # re-download (the current year's file updates daily)
"""
import argparse

import gdown

from draft_analysis.paths import RAW_OE_DIR

FOLDER_URL = "https://drive.google.com/drive/folders/1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH"


def main():
    parser = argparse.ArgumentParser(description="Download Oracle's Elixir match data CSVs.")
    parser.add_argument("years", nargs="*", type=int, help="years to download (default: all)")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()

    RAW_OE_DIR.mkdir(parents=True, exist_ok=True)
    files = gdown.download_folder(FOLDER_URL, skip_download=True, quiet=True)
    for f in files:
        year = int(f.path[:4])  # filenames look like "2025_LoL_esports_match_data_from_OraclesElixir.csv"
        if args.years and year not in args.years:
            continue
        dest = RAW_OE_DIR / f.path
        if dest.exists() and not args.force:
            print(f"skip {dest.name} (already downloaded)")
            continue
        gdown.download(id=f.id, output=str(dest), quiet=False)


if __name__ == "__main__":
    main()
