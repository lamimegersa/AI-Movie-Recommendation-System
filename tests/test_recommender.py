"""Tests for Stage 3: TF-IDF and cosine similarity movie recommender."""

import unittest
import pandas as pd
from src.preprocessing import load_processed_movies
from src.recommender import (
    RECOMMENDATION_COLUMNS,
    MovieRecommender,
    recommend_movies,
)


def _sample_movies_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "movieId": 1,
                "title": "Space Adventure",
                "raw_title": "Space Adventure (2001)",
                "year": 2001,
                "genres": "Action, Sci-Fi",
                "tags": "space, robots",
                "avg_rating": 4.4,
                "rating_count": 120,
                "combined_features": "action sci-fi space robots",
            },
            {
                "movieId": 2,
                "title": "Galaxy Quest Two",
                "raw_title": "Galaxy Quest Two (2005)",
                "year": 2005,
                "genres": "Action, Sci-Fi",
                "tags": "space, aliens",
                "avg_rating": 4.1,
                "rating_count": 90,
                "combined_features": "action sci-fi space aliens",
            },
            {
                "movieId": 3,
                "title": "Matrix, The",
                "raw_title": "Matrix, The (1999)",
                "year": 1999,
                "genres": "Action, Sci-Fi, Thriller",
                "tags": "cyberpunk, simulation",
                "avg_rating": 4.7,
                "rating_count": 300,
                "combined_features": "action sci-fi thriller cyberpunk simulation",
            },
            {
                "movieId": 4,
                "title": "Romantic Paris",
                "raw_title": "Romantic Paris (2010)",
                "year": 2010,
                "genres": "Comedy, Romance",
                "tags": "love, paris",
                "avg_rating": 3.5,
                "rating_count": 40,
                "combined_features": "comedy romance love paris",
            },
            {
                "movieId": 5,
                "title": "Empty Features Film",
                "raw_title": "Empty Features Film (2015)",
                "year": 2015,
                "genres": "",
                "tags": "",
                "avg_rating": 3.0,
                "rating_count": 1,
                "combined_features": "",
            },
        ]
    )


class TestRecommender(unittest.TestCase):
    def test_recommend_returns_similar_movies_excluding_favorites(self) -> None:
        df = _sample_movies_df()
        recs = recommend_movies(df, favorites=["Space Adventure"], top_n=2)

        self.assertEqual(list(recs.columns), RECOMMENDATION_COLUMNS)
        self.assertEqual(len(recs), 2)
        self.assertNotIn(1, recs["movieId"].tolist())
        # Galaxy Quest Two shares action, sci-fi, and space, so it must rank #1
        self.assertEqual(recs.iloc[0]["title"], "Galaxy Quest Two")
        self.assertGreater(
            recs.iloc[0]["similarity_score"],
            recs.iloc[1]["similarity_score"],
        )

    def test_recommend_supports_ids_and_leading_article_titles(self) -> None:
        recommender = MovieRecommender(_sample_movies_df())

        by_id = recommender.recommend([1], top_n=2)
        by_article = recommender.recommend(["The Matrix"], top_n=2)

        self.assertEqual(by_id.iloc[0]["movieId"], 2)
        self.assertNotIn(3, by_article["movieId"].tolist())
        self.assertIn(1, by_article["movieId"].tolist())

    def test_edge_cases(self) -> None:
        recommender = MovieRecommender(_sample_movies_df())

        empty_favs = recommender.recommend([], top_n=5)
        unknown_favs = recommender.recommend(["Nonexistent Movie"], top_n=5)
        empty_features = recommender.recommend([5], top_n=5)

        self.assertTrue(empty_favs.empty)
        self.assertEqual(list(empty_favs.columns), RECOMMENDATION_COLUMNS)
        self.assertTrue(unknown_favs.empty)
        self.assertTrue(empty_features.empty)

        with self.assertRaises(ValueError):
            recommender.recommend([1], top_n=0)

    def test_real_dataset_recommendations(self) -> None:
        movies = load_processed_movies()
        recommender = MovieRecommender(movies)
        recs = recommender.recommend(["Toy Story", "Finding Nemo"], top_n=5)

        self.assertEqual(len(recs), 5)
        self.assertTrue((recs["similarity_score"] > 0).all())
        self.assertTrue(recs["similarity_score"].is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main()
