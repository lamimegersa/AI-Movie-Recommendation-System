"""Tests for Stage 4-6: Catalog filtering, persistence, and Streamlit UI."""

from pathlib import Path
import tempfile
import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.catalog import extract_all_genres, filter_movies, paginate_movies

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _sample_catalog() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "movieId": 1,
                "title": "Toy Story",
                "raw_title": "Toy Story (1995)",
                "year": pd.array([1995], dtype="Int64")[0],
                "genres": "Adventure, Animation, Comedy",
                "tags": "pixar, fun",
                "avg_rating": 4.2,
                "rating_count": 200,
                "combined_features": "adventure animation comedy pixar fun",
            },
            {
                "movieId": 2,
                "title": "Matrix, The",
                "raw_title": "Matrix, The (1999)",
                "year": pd.array([1999], dtype="Int64")[0],
                "genres": "Action, Sci-Fi, Thriller",
                "tags": "cyberpunk",
                "avg_rating": 4.5,
                "rating_count": 300,
                "combined_features": "action sci-fi thriller cyberpunk",
            },
            {
                "movieId": 3,
                "title": "Silent Mystery",
                "raw_title": "Silent Mystery (2018)",
                "year": pd.array([2018], dtype="Int64")[0],
                "genres": "",
                "tags": "",
                "avg_rating": 2.5,
                "rating_count": 5,
                "combined_features": "",
            },
        ]
    )


class TestCatalogHelpers(unittest.TestCase):
    def test_extract_all_genres(self) -> None:
        genres = extract_all_genres(_sample_catalog())
        self.assertEqual(
            genres,
            ["Action", "Adventure", "Animation", "Comedy", "Sci-Fi", "Thriller"],
        )

    def test_filter_by_title_and_genre_and_rating(self) -> None:
        df = _sample_catalog()

        # Supports natural title search ("the matrix" -> "Matrix, The")
        by_natural_title = filter_movies(df, search_query="the matrix")
        self.assertEqual(list(by_natural_title["movieId"]), [2])

        by_genre = filter_movies(df, selected_genres=["Action", "Sci-Fi"])
        self.assertEqual(list(by_genre["movieId"]), [2])

        by_rating = filter_movies(df, min_rating=4.3)
        self.assertEqual(list(by_rating["movieId"]), [2])

    def test_sort_and_pagination(self) -> None:
        df = _sample_catalog()
        sorted_az = filter_movies(df, sort_option="Title (A-Z)")
        self.assertEqual(
            list(sorted_az["title"]),
            ["Matrix, The", "Silent Mystery", "Toy Story"],
        )

        page_1, current, total = paginate_movies(df, page=1, page_size=2)
        self.assertEqual((len(page_1), current, total), (2, 1, 2))
        page_2, current, total = paginate_movies(df, page=99, page_size=2)
        self.assertEqual((len(page_2), current, total), (1, 2, 2))


class TestStreamlitApp(unittest.TestCase):
    def test_app_renders_filters_favorites_recommendations_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_file = str(Path(tmpdir) / "user_preferences.json")

            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.session_state["prefs_path"] = prefs_file
            at.run()

            self.assertFalse(at.exception)
            self.assertEqual(at.title[0].value, "🎬 AI Movie Recommendation System")

            # Filter via sidebar search input for "The Matrix"
            at.sidebar.text_input[0].set_value("The Matrix").run()
            self.assertFalse(at.exception)
            self.assertGreaterEqual(int(at.metric[0].value.replace(",", "")), 1)

            # Click View Details on the first card
            view_buttons = [
                btn for btn in at.button if btn.key and btn.key.startswith("browse_details_")
            ]
            self.assertTrue(view_buttons)
            expected_id = int(view_buttons[0].key.split("browse_details_")[1])
            view_buttons[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["selected_movie_id"], expected_id)

            # Favorite the movie and verify recommendations appear
            fav_buttons = [
                btn for btn in at.button if btn.key and btn.key.startswith("browse_fav_")
            ]
            self.assertTrue(fav_buttons)
            fav_movie_id = int(fav_buttons[0].key.split("browse_fav_")[1])
            fav_buttons[0].click().run()
            self.assertFalse(at.exception)
            self.assertIn(fav_movie_id, at.session_state["favorite_ids"])
            self.assertIn(fav_movie_id, at.session_state["favorites_multiselect"])
            self.assertEqual(at.metric[2].value, "1")
            self.assertEqual(len(at.progress), 6)

            # Rate the selected movie 5 stars (feedback index 4 -> 5 stars)
            self.assertTrue(at.feedback)
            at.feedback[0].set_value(4).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["user_ratings"][expected_id], 5)
            self.assertEqual(at.metric[3].value, "1")

            # Start a brand new session pointing to the same file to verify persistence
            reloaded = AppTest.from_file(APP_PATH, default_timeout=30)
            reloaded.session_state["prefs_path"] = prefs_file
            reloaded.run()
            self.assertFalse(reloaded.exception)
            self.assertIn(fav_movie_id, reloaded.session_state["favorite_ids"])
            self.assertEqual(reloaded.session_state["user_ratings"][expected_id], 5)

    def test_empty_search_reset_and_missing_movie_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_file = str(Path(tmpdir) / "user_preferences.json")

            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.session_state["prefs_path"] = prefs_file
            at.session_state["selected_movie_id"] = 99999999
            at.run()
            self.assertFalse(at.exception)
            # Stale selected_movie_id safely falls back to a valid movieId
            self.assertNotEqual(at.session_state["selected_movie_id"], 99999999)

            # Search with no matching results and reset via empty-state button
            at.sidebar.text_input[0].set_value("zzzznonexistentmoviezzzz").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, "0")

            reset_buttons = [
                btn for btn in at.button if btn.key == "empty_state_reset_filters"
            ]
            self.assertEqual(len(reset_buttons), 1)
            reset_buttons[0].click().run()
            self.assertFalse(at.exception)
            self.assertGreater(int(at.metric[0].value.replace(",", "")), 9000)


if __name__ == "__main__":
    unittest.main()
