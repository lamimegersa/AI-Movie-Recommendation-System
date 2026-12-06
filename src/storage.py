"""Local JSON persistence for user favorite movies and star ratings."""

from collections.abc import Iterable
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREFS_PATH = PROJECT_ROOT / "user_data" / "user_preferences.json"


def _sanitize_favorites(
    raw_favorites: object,
    valid_movie_ids: set[int] | None = None,
) -> list[int]:
    """Keep unique integer movieIds, optionally filtering to known catalog IDs."""
    if not isinstance(raw_favorites, list):
        return []

    cleaned: list[int] = []
    seen: set[int] = set()
    for item in raw_favorites:
        try:
            movie_id = int(item)
        except (TypeError, ValueError):
            continue
        if valid_movie_ids is not None and movie_id not in valid_movie_ids:
            continue
        if movie_id not in seen:
            seen.add(movie_id)
            cleaned.append(movie_id)
    return cleaned


def _sanitize_ratings(
    raw_ratings: object,
    valid_movie_ids: set[int] | None = None,
) -> dict[int, int]:
    """Keep valid integer movieId -> star rating (1 to 5) mappings."""
    if not isinstance(raw_ratings, dict):
        return {}

    cleaned: dict[int, int] = {}
    for raw_id, raw_stars in raw_ratings.items():
        try:
            movie_id = int(raw_id)
            stars = int(raw_stars)
        except (TypeError, ValueError):
            continue
        if valid_movie_ids is not None and movie_id not in valid_movie_ids:
            continue
        if 1 <= stars <= 5:
            cleaned[movie_id] = stars
    return cleaned


def load_user_preferences(
    filepath: Path = DEFAULT_PREFS_PATH,
    valid_movie_ids: Iterable[int] | None = None,
) -> tuple[list[int], dict[int, int], bool]:
    """Load saved favorites and ratings from a local JSON file.

    Args:
        filepath: Path to the JSON preferences file.
        valid_movie_ids: Optional iterable of valid catalog movieIds used to
            discard stale IDs safely.

    Returns:
        Tuple `(favorite_ids, user_ratings, had_load_error)`. Missing files
        return `([], {}, False)`. Corrupted JSON returns `([], {}, True)`.
    """
    if not filepath.exists():
        return [], {}, False

    try:
        content = filepath.read_text(encoding="utf-8")
        data = json.loads(content)
    except (OSError, json.JSONDecodeError):
        return [], {}, True

    if not isinstance(data, dict):
        return [], {}, True

    valid_set = {int(mid) for mid in valid_movie_ids} if valid_movie_ids is not None else None
    favorites = _sanitize_favorites(data.get("favorite_ids", []), valid_set)
    ratings = _sanitize_ratings(data.get("user_ratings", {}), valid_set)
    return favorites, ratings, False


def save_user_preferences(
    favorite_ids: Iterable[int],
    user_ratings: dict[int, int],
    filepath: Path = DEFAULT_PREFS_PATH,
) -> bool:
    """Persist favorite movieIds and 1-5 star ratings to a local JSON file.

    Returns:
        True when saved successfully, False if an OS write error occurred.
    """
    clean_favorites = _sanitize_favorites(list(favorite_ids))
    clean_ratings = _sanitize_ratings(user_ratings)

    payload = {
        "favorite_ids": clean_favorites,
        "user_ratings": {str(mid): stars for mid, stars in sorted(clean_ratings.items())},
    }

    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return True
    except OSError:
        return False
