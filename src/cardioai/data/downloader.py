"""
CardioAI - PhysioNet PTB-XL Dataset Downloader
==============================================
Provides automated, verified downloads of PTB-XL metadata files and 100 Hz ECG waveforms
from PhysioNet. Supports both lightweight stratified sampling and full 100 Hz archive
extraction (records100/, 21,799 clinical 12-lead ECG recordings).
"""

import argparse
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional
import pandas as pd
from tqdm import tqdm


PHYSIONET_PTBXL_BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
PHYSIONET_PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)

METADATA_FILES = [
    {
        "filename": "ptbxl_database.csv",
        "description": "Primary clinical metadata, patient demographics, and diagnostic codes",
        "expected_min_bytes": 6_000_000,  # ~6.5 MB
    },
    {
        "filename": "scp_statements.csv",
        "description": "SCP-ECG statement mappings, diagnostic classes, and statement types",
        "expected_min_bytes": 5_000,      # ~9 KB
    },
]


class DownloadProgressBar(tqdm):
    """Integrates tqdm progress bar with urllib.request."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, output_path: Path, description: str = "") -> Path:
    """Downloads a single file from a given URL with progress indication."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=output_path.name, leave=True) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

    return output_path


def download_ptbxl_metadata(target_dir: Optional[Path] = None, force: bool = False) -> dict[str, Path]:
    """Downloads PTB-XL metadata files (ptbxl_database.csv, scp_statements.csv)."""
    if target_dir is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        target_dir = repo_root / "data" / "raw" / "ptbxl"

    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_paths = {}

    for item in METADATA_FILES:
        filename = item["filename"]
        desc = item["description"]
        expected_min = item["expected_min_bytes"]
        file_path = target_dir / filename
        file_url = PHYSIONET_PTBXL_BASE_URL + filename

        if file_path.is_file() and file_path.stat().st_size >= expected_min and not force:
            print(f"[+] Found existing valid file: {file_path.name} ({file_path.stat().st_size / (1024 * 1024):.2f} MB). Skipping download.")
            downloaded_paths[filename] = file_path
        else:
            print(f"\n[*] Downloading: {filename} ({desc})")
            download_file(file_url, file_path, desc)
            if file_path.stat().st_size < expected_min:
                raise RuntimeError(
                    f"Downloaded file {filename} is smaller than expected ({file_path.stat().st_size} bytes). Download may be corrupted."
                )
            downloaded_paths[filename] = file_path

    return downloaded_paths


def download_record_pair(
    filename_relative: str,
    target_dir: Path,
    force: bool = False,
    retries: int = 3,
) -> bool:
    """
    Downloads the .hea and .dat files for a single PTB-XL record with exponential backoff.
    filename_relative example: 'records100/00000/00001_lr'
    """
    for ext in [".hea", ".dat"]:
        rel_path = f"{filename_relative}{ext}"
        local_path = target_dir / rel_path
        local_path.parent.mkdir(parents=True, exist_ok=True)

        if local_path.is_file() and local_path.stat().st_size > 0 and not force:
            continue

        remote_url = f"{PHYSIONET_PTBXL_BASE_URL}{rel_path}"
        downloaded = False
        for attempt in range(1, retries + 1):
            try:
                urllib.request.urlretrieve(remote_url, filename=local_path)
                if local_path.is_file() and local_path.stat().st_size > 0:
                    downloaded = True
                    break
            except Exception as exc:
                if attempt == retries:
                    print(f"[-] Failed downloading {rel_path} after {retries} attempts: {exc}")
                else:
                    time.sleep(0.5 * attempt)
        if not downloaded:
            return False
    return True


def download_ptbxl_waveforms_sample(
    records_df: pd.DataFrame,
    target_dir: Optional[Path] = None,
    records_per_fold: int = 25,
    max_workers: int = 6,
    force: bool = False,
) -> List[str]:
    """
    Downloads a stratified sample of 100 Hz waveform records across all 10 folds
    to ensure both training (folds 1-8) and test (folds 9-10) sets have local waveform data.
    """
    if target_dir is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        target_dir = repo_root / "data" / "raw" / "ptbxl"

    sampled_records = []
    for fold in sorted(records_df["strat_fold"].unique()):
        fold_records = records_df[records_df["strat_fold"] == fold]
        n_take = min(records_per_fold, len(fold_records))
        sampled = fold_records.sample(n=n_take, random_state=42)
        sampled_records.extend(sampled["filename_lr"].tolist())

    total_records = len(sampled_records)
    print(f"\n[*] Initiating download of {total_records} 100 Hz ECG records ({records_per_fold} per fold)...")
    print(f"[*] Target directory: {target_dir}")

    downloaded = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_record_pair, rec, target_dir, force): rec
            for rec in sampled_records
        }
        with tqdm(total=total_records, desc="Downloading Waveforms", unit="record") as pbar:
            for future in as_completed(futures):
                if future.result():
                    downloaded += 1
                pbar.update(1)

    print(f"\n[+] Successfully verified/downloaded {downloaded}/{total_records} records.")
    return sampled_records


def download_full_ptbxl_100hz(
    target_dir: Optional[Path] = None,
    keep_zip: bool = False,
    force: bool = False,
) -> int:
    """
    Downloads the official PTB-XL v1.0.3 ZIP archive from PhysioNet and extracts
    all 100 Hz waveform records (records100/) into target_dir.

    Skips 500 Hz records (records500/) to keep disk usage compact (~600 MB).
    Returns the number of extracted .dat records under records100/.
    """
    if target_dir is None:
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        target_dir = repo_root / "data" / "raw" / "ptbxl"

    target_dir.mkdir(parents=True, exist_ok=True)
    records100_dir = target_dir / "records100"

    existing_dat = list(records100_dir.rglob("*.dat")) if records100_dir.is_dir() else []
    if len(existing_dat) >= 21700 and not force:
        print(f"[+] Full 100 Hz dataset already present ({len(existing_dat)} .dat files). Skipping download.")
        return len(existing_dat)

    zip_path = target_dir / "ptb-xl-1.0.3.zip"
    if not zip_path.is_file() or force:
        print("\n[*] Downloading official PTB-XL v1.0.3 archive (~1.75 GB) from PhysioNet...")
        print(f"    Source: {PHYSIONET_PTBXL_ZIP_URL}")
        print(f"    Temp Zip: {zip_path}")
        download_file(PHYSIONET_PTBXL_ZIP_URL, zip_path, "Full PTB-XL v1.0.3 Archive")

    print("\n[*] Extracting 100 Hz records (records100/) from archive (skipping 500 Hz)...")
    extracted_files = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.infolist()
            if not m.is_dir() and ("records100/" in m.filename or m.filename.endswith(".csv"))
        ]
        for member in tqdm(members, desc="Extracting records100", unit="file"):
            if "records100/" in member.filename:
                rel = member.filename[member.filename.index("records100/"):]
            else:
                rel = Path(member.filename).name
            dest_path = target_dir / rel
            if dest_path.is_file() and dest_path.stat().st_size == member.file_size and not force:
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_files += 1

    if not keep_zip and zip_path.is_file():
        print(f"[*] Removing temporary archive {zip_path.name} to free disk space...")
        zip_path.unlink()

    total_dat = len(list(records100_dir.rglob("*.dat")))
    print(f"[+] Extraction complete! Newly extracted: {extracted_files} files | Total 100 Hz .dat records: {total_dat}")
    return total_dat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CardioAI PTB-XL Dataset Downloader")
    parser.add_argument("--sample", type=int, default=25, help="Number of records per fold to sample (default: 25)")
    parser.add_argument("--full-100hz", action="store_true", help="Download and extract all 21,799 100 Hz records from official ZIP")
    parser.add_argument("--keep-zip", action="store_true", help="Keep downloaded ZIP file after extraction")
    parser.add_argument("--all-metadata", action="store_true", help="Download only metadata files")
    args = parser.parse_args()

    print("=" * 70)
    print(" CardioAI - PTB-XL Dataset & Waveform Downloader")
    print("=" * 70)

    try:
        meta_paths = download_ptbxl_metadata()
        if args.full_100hz:
            download_full_ptbxl_100hz(keep_zip=args.keep_zip)
        elif not args.all_metadata:
            db_path = meta_paths["ptbxl_database.csv"]
            df = pd.read_csv(db_path, index_col="ecg_id")
            download_ptbxl_waveforms_sample(df, records_per_fold=args.sample)
        print("\n[SUCCESS] Dataset setup complete.")
    except Exception as exc:
        print(f"\n[-] Error: {exc}", file=sys.stderr)
        sys.exit(1)
