"""Tests for Stage 1: MovieLens dataset download and loading."""

import unittest
from src.data_loader import DATASET_DIR, load_raw_data


class TestDataLoader(unittest.TestCase):
    def test_load_raw_data_returns_expected_tables_and_columns(self) -> None:
        datasets = load_raw_data(DATASET_DIR)

        self.assertEqual(set(datasets.keys()), {"movies", "ratings", "tags", "links"})
        self.assertEqual(list(datasets["movies"].columns), ["movieId", "title", "genres"])
        self.assertEqual(
            list(datasets["ratings"].columns),
            ["userId", "movieId", "rating", "timestamp"],
        )
        self.assertEqual(
            list(datasets["tags"].columns),
            ["userId", "movieId", "tag", "timestamp"],
        )
        self.assertEqual(len(datasets["movies"]), 9742)
        self.assertEqual(len(datasets["ratings"]), 100836)
        self.assertEqual(len(datasets["tags"]), 3683)


if __name__ == "__main__":
    unittest.main()
