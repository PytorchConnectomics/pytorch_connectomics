"""
Data download utilities for PyTorch Connectomics.

Provides automatic download of tutorial datasets from HuggingFace.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Sequence
from urllib.error import URLError
from urllib.request import urlretrieve

# Dataset registry with download information
DATASETS: dict[str, dict[str, Any]] = {
    "lucchi": {
        "name": "Lucchi++ Mitochondria Segmentation",
        "url": (
            "https://huggingface.co/pytc/tutorial/resolve/main/mito_lucchi%2B%2B/lucchi%2B%2B.zip"
        ),
        "filename": "lucchi++.zip",
        "extract_dir": "lucchi++",
        "extract_to_dataset_dir": True,
        "description": "EM images with mitochondria annotations from Lucchi et al.",
        "size": "~211 MiB",
        "files": [
            "datasets/lucchi++/train_im.h5",
            "datasets/lucchi++/train_mito.h5",
            "datasets/lucchi++/test_im.h5",
            "datasets/lucchi++/test_mito.h5",
        ],
    },
    "lucchi++": {  # Alias for lucchi
        "name": "Lucchi++ Mitochondria Segmentation",
        "url": (
            "https://huggingface.co/pytc/tutorial/resolve/main/mito_lucchi%2B%2B/lucchi%2B%2B.zip"
        ),
        "filename": "lucchi++.zip",
        "extract_dir": "lucchi++",
        "extract_to_dataset_dir": True,
        "description": "EM images with mitochondria annotations from Lucchi et al.",
        "size": "~211 MiB",
        "files": [
            "datasets/lucchi++/train_im.h5",
            "datasets/lucchi++/train_mito.h5",
            "datasets/lucchi++/test_im.h5",
            "datasets/lucchi++/test_mito.h5",
        ],
    },
    "snemi": {
        "name": "SNEMI3D Neuron Segmentation",
        # The three EM volumes come from Zenodo record 7142003, repacked flat
        # (the Zenodo archive nests them under image/ and seg/) and joined by
        # test-labels.h5, which the challenge withheld from that release.
        "url": "https://huggingface.co/pytc/tutorial/resolve/main/neuron_snemi/snemi.zip",
        "filename": "snemi.zip",
        "extract_dir": "SNEMI",
        "extract_to_dataset_dir": True,
        "description": "SNEMI3D neuron segmentation challenge dataset",
        "size": "~190 MiB",
        "files": [
            "datasets/SNEMI/train-input.tif",
            "datasets/SNEMI/train-labels.tif",
            "datasets/SNEMI/test-input.tif",
            "datasets/SNEMI/test-labels.h5",
        ],
    },
    "mitoem": {
        "name": "MitoEM Mitochondria Segmentation",
        "url": "https://huggingface.co/datasets/pytc/tutorial/resolve/main/MitoEM.zip",
        "filename": "MitoEM.zip",
        "archive_dir": "MitoEM",
        "extract_dir": "mitoem",
        "description": "MitoEM large-scale mitochondria 3D segmentation",
        "size": "~2 GB",
    },
    "cremi": {
        "name": "CREMI Synaptic Cleft Detection",
        "url": "https://huggingface.co/datasets/pytc/tutorial/resolve/main/CREMI.zip",
        "filename": "CREMI.zip",
        "archive_dir": "CREMI",
        "extract_dir": "cremi",
        "description": "CREMI synaptic cleft detection challenge",
        "size": "~500 MB",
    },
}


def _progress_hook(count, block_size, total_size):
    """Display download progress."""
    percent = min(100, count * block_size * 100 // total_size)
    bar_length = 40
    filled = int(bar_length * percent // 100)
    bar = "=" * filled + "-" * (bar_length - filled)
    sys.stdout.write(f"\r[{bar}] {percent}%")
    sys.stdout.flush()


def download_dataset(
    dataset_name: str,
    base_dir: Path = Path("."),
    force: bool = False,
) -> bool:
    """
    Download and extract a tutorial dataset.

    Args:
        dataset_name: Name of dataset (e.g., "lucchi", "snemi")
        base_dir: Base directory to download to (default: current directory)
        force: Force re-download even if exists

    Returns:
        True if successful, False otherwise
    """
    if dataset_name not in DATASETS:
        print(f"ERROR: Unknown dataset: {dataset_name}")
        print(f"   Available datasets: {', '.join(DATASETS.keys())}")
        return False

    dataset_info = DATASETS[dataset_name]
    output_dir = base_dir / "datasets"
    extract_path = output_dir / dataset_info["extract_dir"]

    # Check if already exists
    if extract_path.exists() and not force:
        print(f"Dataset '{dataset_name}' already exists at {extract_path}")
        print("   Use force=True to re-download")
        return True

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {dataset_info['name']}")
    print(f"   Size: {dataset_info['size']}")
    print(f"   URL: {dataset_info['url']}")

    zip_path = output_dir / dataset_info["filename"]

    try:
        urlretrieve(dataset_info["url"], zip_path, reporthook=_progress_hook)
        print()  # New line after progress bar
    except URLError as e:
        print(f"\nERROR: Download failed: {e}")
        return False
    except KeyboardInterrupt:
        print("\nDownload cancelled")
        if zip_path.exists():
            zip_path.unlink()
        return False

    # Extract
    extract_root = extract_path if dataset_info.get("extract_to_dataset_dir") else output_dir
    extract_root.mkdir(parents=True, exist_ok=True)

    print(f"Extracting to {extract_root}...")
    try:
        if zip_path.suffix == ".zip":
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_root)
        elif zip_path.suffix in [".tar", ".gz", ".tgz"]:
            with tarfile.open(zip_path, "r:*") as tf:
                tf.extractall(extract_root)
        else:
            print(f"ERROR: Unknown archive format: {zip_path.suffix}")
            return False
    except Exception as e:
        print(f"ERROR: Extraction failed: {e}")
        return False

    # Rename archive directory to canonical name if needed
    archive_dir = dataset_info.get("archive_dir")
    if (
        archive_dir
        and archive_dir != dataset_info["extract_dir"]
        and not dataset_info.get("extract_to_dataset_dir")
    ):
        archive_path = output_dir / archive_dir
        if archive_path.exists():
            if extract_path.exists():
                shutil.rmtree(extract_path)
            archive_path.rename(extract_path)

    # Clean up archive
    zip_path.unlink()

    print(f"Dataset '{dataset_name}' ready at {extract_path}")
    return True


def list_datasets():
    """Print available datasets."""
    print("Available Tutorial Datasets:\n")
    for name, info in DATASETS.items():
        if name.endswith("++"):  # Skip aliases
            continue
        print(f"  {name}")
        print(f"    {info['description']}")
        print(f"    Size: {info['size']}")
        print()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for downloading PyTorch Connectomics datasets."""
    parser = argparse.ArgumentParser(
        description="Download datasets for PyTorch Connectomics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  pytc-download lucchi++
  pytc-download snemi mitoem
  pytc-download all
  pytc-download --list
        """,
    )
    parser.add_argument(
        "datasets", nargs="*", help="Dataset name(s) to download, or 'all' for all datasets"
    )
    parser.add_argument("--list", "-l", action="store_true", help="List available datasets")
    parser.add_argument(
        "--output",
        "-o",
        default=".",
        help="Base directory (default: current dir, datasets saved to <output>/datasets/)",
    )
    parser.add_argument(
        "--force", "-f", action="store_true", help="Force re-download even if dataset exists"
    )

    args = parser.parse_args(argv)

    if args.list:
        list_datasets()
        return 0

    if not args.datasets:
        parser.print_help()
        return 1

    datasets = args.datasets
    if "all" in datasets:
        datasets = list(DATASETS.keys())

    success = True
    for name in datasets:
        print(f"\n{'=' * 60}")
        if not download_dataset(name, Path(args.output), args.force):
            success = False

    return 0 if success else 1
