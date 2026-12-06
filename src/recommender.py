"""Content-based movie recommendation engine using TF-IDF and cosine similarity."""

from collections.abc import Sequence
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import load_processed_movies

RECOMMENDATION_COLUMNS = [
    "movieId",
    "title",
    "raw_title",
    "year",
    "genres",
    "tags",
    "avg_rating",
    "rating_count",
    "similarity_score",
]


def _normalize_title_query(title: str) -> str:
    """Normalize a title string, moving leading 'The/A/An' to MovieLens suffix style."""
    cleaned = " ".join(str(title).strip().lower().split())
    for article in ("the ", "a ", "an "):
        if cleaned.startswith(article):
            rest = cleaned[len(article) :]
            return f"{rest}, {article.strip()}"
    return cleaned


class MovieRecommender:
    """Content-based recommender built on TF-IDF vectors and cosine similarity."""

    def __init__(self, movies_df: pd.DataFrame) -> None:
        if movies_df.empty:
            raise ValueError("movies_df cannot be empty.")

        self.movies_df = movies_df.reset_index(drop=True).copy()
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )
        feature_text = self.movies_df["combined_features"].fillna("").astype(str)
        self.tfidf_matrix = self.vectorizer.fit_transform(feature_text)

        # Lookup maps for fast movie resolution by ID or title
        self._id_to_index: dict[int, int] = {
            int(movie_id): idx
            for idx, movie_id in enumerate(self.movies_df["movieId"])
        }
        self._title_to_index: dict[str, int] = {}
        for idx, row in self.movies_df.iterrows():
            for candidate in (row["raw_title"], row["title"]):
                key = str(candidate).strip().lower()
                if key and key not in self._title_to_index:
                    self._title_to_index[key] = idx

    def _resolve_indices(self, favorites: Sequence[int | str]) -> list[int]:
        """Resolve a sequence of movieIds or titles into unique DataFrame indices."""
        indices: list[int] = []
        seen: set[int] = set()

        for item in favorites:
            idx: int | None = None
            if isinstance(item, (int, np.integer)):
                idx = self._id_to_index.get(int(item))
            else:
                query = " ".join(str(item).strip().lower().split())
                idx = self._title_to_index.get(query)
                if idx is None:
                    idx = self._title_to_index.get(_normalize_title_query(query))

            if idx is not None and idx not in seen:
                seen.add(idx)
                indices.append(idx)

        return indices

    def recommend(
        self,
        favorites: Sequence[int | str],
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Recommend top N movies similar to the given favorite movies.

        Args:
            favorites: Sequence of `movieId` integers or movie title strings.
            top_n: Number of recommendations to return (must be >= 1).

        Returns:
            DataFrame of recommended movies sorted by `similarity_score` descending.
            Returns an empty DataFrame with standard columns if no valid favorites
            match or if selected favorites have no text features.
        """
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        if not favorites:
            return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

        fav_indices = self._resolve_indices(favorites)
        if not fav_indices:
            return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

        # Average the TF-IDF vectors of all selected favorites into one user profile
        user_profile = np.asarray(self.tfidf_matrix[fav_indices].mean(axis=0))
        if np.linalg.norm(user_profile) == 0.0:
            return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

        scores = cosine_similarity(user_profile, self.tfidf_matrix).ravel()

        candidates = self.movies_df.copy()
        candidates["similarity_score"] = np.round(scores, 4)

        # Exclude the favorite movies themselves from recommendations
        candidates = candidates.drop(index=fav_indices)

        # Sort by similarity first; break exact ties using popularity and rating
        recommendations = (
            candidates.sort_values(
                by=["similarity_score", "rating_count", "avg_rating"],
                ascending=[False, False, False],
            )
            .head(top_n)
            .reset_index(drop=True)
        )
        return recommendations[RECOMMENDATION_COLUMNS]


def recommend_movies(
    movies_df: pd.DataFrame,
    favorites: Sequence[int | str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Convenience function to fit a recommender and return top N recommendations."""
    recommender = MovieRecommender(movies_df)
    return recommender.recommend(favorites=favorites, top_n=top_n)


if __name__ == "__main__":
    movies = load_processed_movies()
    engine = MovieRecommender(movies)

    demo_sets = [
        ["Toy Story"],
        ["The Matrix"],
        ["Toy Story", "Finding Nemo"],
    ]

    for favs in demo_sets:
        print("=" * 72)
        print(f"Favorites: {favs}")
        recs = engine.recommend(favs, top_n=5)
        print(
            recs[["movieId", "title", "year", "genres", "avg_rating", "similarity_score"]]
            .to_string(index=False)
        )
        print()
