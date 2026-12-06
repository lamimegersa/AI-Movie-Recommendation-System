"""Utilities for downloading and loading the MovieLens ml-latest-small dataset."""

from pathlib import Path
import shutil
import ssl
import urllib.request
import zipfile
import pandas as pd

# Default paths anchored relative to the project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "ml-latest-small"
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def download_movielens(data_dir: Path = DATA_DIR) -> Path:
    """Download and extract the MovieLens ml-latest-small dataset if missing.

    Args:
        data_dir: Directory where the dataset folder will be extracted.

    Returns:
        Path to the extracted `ml-latest-small` directory.
    """
    dataset_dir = data_dir / "ml-latest-small"
    expected_files = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")

    # Skip downloading if all expected CSV files are already present
    if all((dataset_dir / filename).exists() for filename in expected_files):
        return dataset_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ml-latest-small.zip"

    print(f"Downloading MovieLens dataset from {MOVIELENS_URL}...")
    # Use certifi's CA bundle when available so HTTPS works reliably on Windows
    try:
        import certifi
        ssl_context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ssl_context = ssl.create_default_context()

    with urllib.request.urlopen(MOVIELENS_URL, context=ssl_context) as response:
        with open(zip_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)

    print(f"Extracting dataset to {data_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(data_dir)

    # Remove the zip archive after extraction to keep the workspace clean
    zip_path.unlink(missing_ok=True)
    return dataset_dir


def load_raw_data(dataset_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load the core MovieLens CSV files into Pandas DataFrames.

    Args:
        dataset_dir: Optional path to the extracted dataset directory.
            If omitted, downloads/uses the default `data/ml-latest-small` path.

    Returns:
        Dictionary mapping dataset names (`movies`, `ratings`, `tags`, `links`)
        to their corresponding DataFrames.
    """
    if dataset_dir is None:
        dataset_dir = download_movielens()

    return {
        "movies": pd.read_csv(dataset_dir / "movies.csv"),
        "ratings": pd.read_csv(dataset_dir / "ratings.csv"),
        "tags": pd.read_csv(dataset_dir / "tags.csv"),
        "links": pd.read_csv(dataset_dir / "links.csv"),
    }


def preview_raw_data(datasets: dict[str, pd.DataFrame]) -> None:
    """Print shape, columns, missing-value counts, and sample rows for each table."""
    for name, df in datasets.items():
        print("=" * 60)
        print(f"Dataset: {name}.csv | Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
        print(f"Columns: {list(df.columns)}")
        missing = df.isna().sum()
        non_zero_missing = missing[missing > 0]
        if non_zero_missing.empty:
            print("Missing values: None")
        else:
            print(f"Missing values:\n{non_zero_missing.to_string()}")
        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))
        print()


if __name__ == "__main__":
    raw_datasets = load_raw_data()
    preview_raw_data(raw_datasets)
