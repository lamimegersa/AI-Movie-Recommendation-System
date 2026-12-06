"""Data preprocessing utilities for cleaning and enriching MovieLens data."""

import re
import pandas as pd
from src.data_loader import load_raw_data

# Matches a 4-digit year in parentheses at the end of a title, e.g. "Toy Story (1995)"
YEAR_PATTERN = re.compile(r"\s*\((\d{4})\)\s*$")


def extract_title_and_year(raw_title: str) -> tuple[str, int | None]:
    """Split a raw MovieLens title into a clean title and release year.

    Args:
        raw_title: Movie title string, usually ending in `(YYYY)`.

    Returns:
        Tuple of `(clean_title, year)` where `year` is `None` if not present.
    """
    text = str(raw_title).strip()
    match = YEAR_PATTERN.search(text)
    if not match:
        return text, None

    year = int(match.group(1))
    clean_title = YEAR_PATTERN.sub("", text).strip()
    return clean_title, year


def _aggregate_ratings(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Compute average rating and rating count per movieId."""
    if ratings_df.empty:
        return pd.DataFrame(columns=["movieId", "avg_rating", "rating_count"])

    stats = (
        ratings_df.groupby("movieId", as_index=False)["rating"]
        .agg(avg_rating="mean", rating_count="count")
    )
    stats["avg_rating"] = stats["avg_rating"].round(2)
    return stats


def _join_unique_tags(series: pd.Series) -> str:
    """Combine tags for one movie, deduplicating case-insensitively."""
    seen: set[str] = set()
    unique_tags: list[str] = []
    for value in series:
        tag = str(value).strip()
        if not tag or tag.lower() == "nan":
            continue
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            unique_tags.append(tag)
    return ", ".join(unique_tags)


def _aggregate_tags(tags_df: pd.DataFrame) -> pd.DataFrame:
    """Combine all user tags per movieId into a clean comma-separated string."""
    if tags_df.empty:
        return pd.DataFrame(columns=["movieId", "tags"])

    cleaned = tags_df.dropna(subset=["tag"]).copy()
    cleaned["tag"] = cleaned["tag"].astype(str).str.strip()
    cleaned = cleaned[cleaned["tag"] != ""]
    if cleaned.empty:
        return pd.DataFrame(columns=["movieId", "tags"])

    return (
        cleaned.groupby("movieId", as_index=False)["tag"]
        .agg(_join_unique_tags)
        .rename(columns={"tag": "tags"})
    )


def _clean_genres(raw_genres: str) -> str:
    """Convert pipe-separated genres into comma-separated text, hiding placeholders."""
    text = str(raw_genres).strip()
    if not text or text == "(no genres listed)" or text.lower() == "nan":
        return ""
    parts = [part.strip() for part in text.split("|") if part.strip()]
    return ", ".join(parts)


def _build_combined_features(genres: str, tags: str) -> str:
    """Build normalized lowercase text combining genres and tags for TF-IDF."""
    genre_tokens = genres.replace(",", " ")
    tag_tokens = tags.replace(",", " ")
    combined = f"{genre_tokens} {tag_tokens}".lower()
    # Collapse extra whitespace into single spaces
    return " ".join(combined.split())


def preprocess_movies(raw_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Clean MovieLens tables and return one enriched row per unique movie.

    Steps:
        1. Clean titles and extract `year` as a nullable integer (`Int64`).
        2. Clean `genres` (converting `(no genres listed)` to empty string).
        3. Compute `avg_rating` and `rating_count` from `ratings`.
        4. Aggregate unique user `tags` per movie from `tags`.
        5. Deduplicate identical raw titles (keeping the higher-rated entry).
        6. Build `combined_features` from genres and tags for Stage 3 TF-IDF.
    """
    movies_df = raw_data["movies"].dropna(subset=["movieId", "title"]).copy()
    movies_df["raw_title"] = movies_df["title"].astype(str).str.strip()

    parsed = movies_df["raw_title"].apply(extract_title_and_year)
    movies_df["title"] = parsed.apply(lambda item: item[0])
    movies_df["year"] = pd.array(
        [item[1] for item in parsed],
        dtype="Int64",
    )
    movies_df["genres"] = movies_df["genres"].fillna("").apply(_clean_genres)

    rating_stats = _aggregate_ratings(raw_data["ratings"])
    tag_stats = _aggregate_tags(raw_data["tags"])

    merged = movies_df.merge(rating_stats, on="movieId", how="left")
    merged = merged.merge(tag_stats, on="movieId", how="left")

    merged["avg_rating"] = merged["avg_rating"].fillna(0.0).astype(float)
    merged["rating_count"] = merged["rating_count"].fillna(0).astype(int)
    merged["tags"] = merged["tags"].fillna("")

    # Remove the few duplicate movie entries in MovieLens, keeping the most-rated one
    merged = (
        merged.sort_values(
            by=["rating_count", "movieId"],
            ascending=[False, True],
        )
        .drop_duplicates(subset=["raw_title"], keep="first")
        .sort_values("movieId")
        .reset_index(drop=True)
    )

    merged["combined_features"] = merged.apply(
        lambda row: _build_combined_features(row["genres"], row["tags"]),
        axis=1,
    )

    columns = [
        "movieId",
        "title",
        "raw_title",
        "year",
        "genres",
        "tags",
        "avg_rating",
        "rating_count",
        "combined_features",
    ]
    return merged[columns]


def load_processed_movies() -> pd.DataFrame:
    """Load raw MovieLens tables and return the preprocessed movies DataFrame."""
    return preprocess_movies(load_raw_data())


if __name__ == "__main__":
    processed_df = load_processed_movies()
    print(f"Processed movies: {len(processed_df):,} rows x {processed_df.shape[1]} columns")
    print(f"Missing years: {processed_df['year'].isna().sum()}")
    print(f"Movies with tags: {(processed_df['tags'] != '').sum():,}")
    print(f"Movies with ratings: {(processed_df['rating_count'] > 0).sum():,}")
    print("\nSample rows:")
    preview_cols = [
        "movieId",
        "title",
        "year",
        "genres",
        "avg_rating",
        "rating_count",
        "combined_features",
    ]
    print(processed_df[preview_cols].head(8).to_string(index=False))
