"""Tests for Stage 2: MovieLens data preprocessing."""

import unittest
import pandas as pd
from src.preprocessing import (
    extract_title_and_year,
    load_processed_movies,
    preprocess_movies,
)


class TestPreprocessing(unittest.TestCase):
    def test_extract_title_and_year(self) -> None:
        self.assertEqual(
            extract_title_and_year("Toy Story (1995)"),
            ("Toy Story", 1995),
        )
        self.assertEqual(
            extract_title_and_year("Seven (a.k.a. Se7en) (1995)"),
            ("Seven (a.k.a. Se7en)", 1995),
        )
        self.assertEqual(
            extract_title_and_year("Ready Player One"),
            ("Ready Player One", None),
        )

    def test_preprocess_movies_handles_cleaning_merging_and_features(self) -> None:
        raw_data = {
            "movies": pd.DataFrame(
                [
                    {"movieId": 1, "title": "Toy Story (1995)", "genres": "Adventure|Comedy"},
                    {"movieId": 2, "title": "Unrated Movie", "genres": "(no genres listed)"},
                    {"movieId": 3, "title": "Toy Story (1995)", "genres": "Comedy"},
                ]
            ),
            "ratings": pd.DataFrame(
                [
                    {"userId": 10, "movieId": 1, "rating": 4.0, "timestamp": 1},
                    {"userId": 11, "movieId": 1, "rating": 5.0, "timestamp": 2},
                    {"userId": 12, "movieId": 3, "rating": 3.0, "timestamp": 3},
                ]
            ),
            "tags": pd.DataFrame(
                [
                    {"userId": 10, "movieId": 1, "tag": "Pixar", "timestamp": 1},
                    {"userId": 11, "movieId": 1, "tag": "pixar", "timestamp": 2},
                    {"userId": 12, "movieId": 1, "tag": "fun", "timestamp": 3},
                ]
            ),
        }

        result = preprocess_movies(raw_data)

        # Duplicate raw title should be collapsed to the higher-rated movieId=1
        self.assertEqual(len(result), 2)
        self.assertEqual(list(result["movieId"]), [1, 2])

        toy_story = result.loc[result["movieId"] == 1].iloc[0]
        self.assertEqual(toy_story["title"], "Toy Story")
        self.assertEqual(toy_story["year"], 1995)
        self.assertEqual(toy_story["genres"], "Adventure, Comedy")
        self.assertEqual(toy_story["tags"], "Pixar, fun")
        self.assertEqual(toy_story["avg_rating"], 4.5)
        self.assertEqual(toy_story["rating_count"], 2)
        self.assertEqual(toy_story["combined_features"], "adventure comedy pixar fun")

        unrated = result.loc[result["movieId"] == 2].iloc[0]
        self.assertTrue(pd.isna(unrated["year"]))
        self.assertEqual(unrated["genres"], "")
        self.assertEqual(unrated["avg_rating"], 0.0)
        self.assertEqual(unrated["rating_count"], 0)
        self.assertEqual(unrated["combined_features"], "")

    def test_load_processed_movies_on_real_dataset(self) -> None:
        df = load_processed_movies()
        self.assertEqual(len(df), 9737)
        self.assertEqual(df["title"].isna().sum(), 0)
        self.assertTrue((df["rating_count"] >= 0).all())
        self.assertTrue((df["avg_rating"] >= 0.0).all())


if __name__ == "__main__":
    unittest.main()
