"""Tests for Stage 6: Local JSON persistence for favorites and ratings."""

from pathlib import Path
import tempfile
import unittest

from src.storage import load_user_preferences, save_user_preferences


class TestStorage(unittest.TestCase):
    def test_missing_file_returns_empty_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_path = Path(tmpdir) / "missing.json"
            favs, ratings, had_error = load_user_preferences(prefs_path)
            self.assertEqual(favs, [])
            self.assertEqual(ratings, {})
            self.assertFalse(had_error)

    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_path = Path(tmpdir) / "nested" / "prefs.json"
            ok = save_user_preferences([1, 2571, 1], {1: 5, 2571: 4}, prefs_path)
            self.assertTrue(ok)
            self.assertTrue(prefs_path.exists())

            favs, ratings, had_error = load_user_preferences(
                prefs_path, valid_movie_ids={1, 2571, 318}
            )
            self.assertEqual(favs, [1, 2571])
            self.assertEqual(ratings, {1: 5, 2571: 4})
            self.assertFalse(had_error)

    def test_corrupted_json_returns_safe_defaults_with_error_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_path = Path(tmpdir) / "bad.json"
            prefs_path.write_text("{not valid json", encoding="utf-8")

            favs, ratings, had_error = load_user_preferences(prefs_path)
            self.assertEqual(favs, [])
            self.assertEqual(ratings, {})
            self.assertTrue(had_error)

    def test_sanitizes_unknown_ids_and_out_of_range_ratings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_path = Path(tmpdir) / "dirty.json"
            prefs_path.write_text(
                '{"favorite_ids": [1, "bad", 999], "user_ratings": {"1": 5, "2": 9, "999": 4}}',
                encoding="utf-8",
            )

            favs, ratings, had_error = load_user_preferences(
                prefs_path, valid_movie_ids={1, 2}
            )
            self.assertFalse(had_error)
            self.assertEqual(favs, [1])
            self.assertEqual(ratings, {1: 5})


if __name__ == "__main__":
    unittest.main()
