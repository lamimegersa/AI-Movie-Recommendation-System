"""Catalog browsing, searching, filtering, sorting, and pagination helpers."""

from collections.abc import Sequence
import math
import pandas as pd

SORT_OPTIONS = (
    "Most Popular",
    "Highest Rated",
    "Newest First",
    "Title (A-Z)",
)


def _to_natural_title(title: str) -> str:
    """Convert trailing articles like 'Matrix, The' to 'The Matrix' for search."""
    text = str(title).strip()
    for suffix in (", The", ", A", ", An"):
        if text.endswith(suffix):
            article = suffix[2:]
            base = text[: -len(suffix)].strip()
            return f"{article} {base}"
    return text


def extract_all_genres(movies_df: pd.DataFrame) -> list[str]:
    """Return a sorted list of all unique genres in the catalog."""
    genres: set[str] = set()
    for entry in movies_df["genres"].dropna().astype(str):
        for genre in entry.split(","):
            cleaned = genre.strip()
            if cleaned:
                genres.add(cleaned)
    return sorted(genres)


def filter_movies(
    movies_df: pd.DataFrame,
    search_query: str = "",
    selected_genres: Sequence[str] | None = None,
    min_rating: float = 0.0,
    sort_option: str = "Most Popular",
) -> pd.DataFrame:
    """Filter and sort the movies catalog for browsing."""
    filtered = movies_df.copy()

    query = " ".join(search_query.strip().lower().split())
    if query:
        raw_lower = filtered["raw_title"].astype(str).str.lower()
        natural_lower = filtered["title"].astype(str).apply(_to_natural_title).str.lower()
        mask = raw_lower.str.contains(query, regex=False) | natural_lower.str.contains(
            query, regex=False
        )
        filtered = filtered[mask]

    if selected_genres:
        required = {g.strip().lower() for g in selected_genres if g.strip()}
        if required:
            def _has_all_genres(genre_str: str) -> bool:
                movie_genres = {
                    part.strip().lower()
                    for part in str(genre_str).split(",")
                    if part.strip()
                }
                return required.issubset(movie_genres)

            filtered = filtered[filtered["genres"].fillna("").apply(_has_all_genres)]

    if min_rating > 0.0:
        filtered = filtered[filtered["avg_rating"] >= float(min_rating)]

    if sort_option == "Highest Rated":
        filtered = filtered.sort_values(
            by=["avg_rating", "rating_count", "title"],
            ascending=[False, False, True],
        )
    elif sort_option == "Newest First":
        filtered = filtered.sort_values(
            by=["year", "rating_count", "title"],
            ascending=[False, False, True],
            na_position="last",
        )
    elif sort_option == "Title (A-Z)":
        filtered = filtered.sort_values(
            by=["title", "year"],
            ascending=[True, True],
            na_position="last",
        )
    else:
        filtered = filtered.sort_values(
            by=["rating_count", "avg_rating", "title"],
            ascending=[False, False, True],
        )

    return filtered.reset_index(drop=True)


def paginate_movies(
    movies_df: pd.DataFrame,
    page: int = 1,
    page_size: int = 18,
) -> tuple[pd.DataFrame, int, int]:
    """Return one page of movies along with `(current_page, total_pages)`."""
    if page_size < 1:
        raise ValueError("page_size must be at least 1.")

    total_rows = len(movies_df)
    total_pages = max(1, math.ceil(total_rows / page_size))
    current_page = max(1, min(int(page), total_pages))

    start = (current_page - 1) * page_size
    end = start + page_size
    return movies_df.iloc[start:end].copy(), current_page, total_pages
