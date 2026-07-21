"""
Download the Yelp Academic Dataset via Kaggle Hub.

The first call fetches (and caches) the dump; later calls reuse the local cache.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import kagglehub

import config

REQUIRED_FILES = (
    "yelp_academic_dataset_business.json",
    "yelp_academic_dataset_review.json",
    "yelp_academic_dataset_user.json",
)


def _find_file(root: Path, filename: str) -> Path:
    """Locate ``filename`` under ``root`` (handles nested Kaggle layouts)."""
    direct = root / filename
    if direct.is_file():
        return direct
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under {root}. "
            "Re-run download or check the Kaggle dataset contents."
        )
    return matches[0]


@lru_cache(maxsize=1)
def ensure_dataset() -> Path:
    """
    Ensure the Yelp dataset is available locally and return its root folder.

    Prefer an existing local ``archive/`` folder (if complete), otherwise
    download via ``kagglehub.dataset_download``. Requires a Kaggle account
    with the dataset terms accepted and API credentials configured (see README).
    """
    local_archive = config.PROJECT_ROOT / "archive"
    if local_archive.is_dir() and all(
        (local_archive / name).is_file() for name in REQUIRED_FILES
    ):
        print(f"Using local dataset folder: {local_archive}")
        return local_archive

    print(f"Resolving Kaggle dataset: {config.KAGGLE_DATASET}")
    root = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    print(f"Dataset path: {root}")

    missing = [name for name in REQUIRED_FILES if not list(root.rglob(name))]
    if missing:
        raise FileNotFoundError(
            "Dataset download succeeded but required files are missing: "
            + ", ".join(missing)
        )
    return root


def dataset_paths() -> dict[str, Path]:
    """Return absolute paths to the business / review / user JSON files."""
    root = ensure_dataset()
    return {
        "business": _find_file(root, "yelp_academic_dataset_business.json"),
        "review": _find_file(root, "yelp_academic_dataset_review.json"),
        "user": _find_file(root, "yelp_academic_dataset_user.json"),
    }


if __name__ == "__main__":
    paths = dataset_paths()
    for key, path in paths.items():
        print(f"{key}: {path} ({path.stat().st_size / 1e9:.2f} GB)")
