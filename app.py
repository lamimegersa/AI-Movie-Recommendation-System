"""Streamlit web interface for the AI Movie Recommendation System."""

import html
from pathlib import Path
import pandas as pd
import streamlit as st

from src.catalog import (
    SORT_OPTIONS,
    extract_all_genres,
    filter_movies,
    paginate_movies,
)
from src.preprocessing import load_processed_movies
from src.recommender import MovieRecommender
from src.storage import (
    DEFAULT_PREFS_PATH,
    load_user_preferences,
    save_user_preferences,
)

PAGE_SIZE = 18

st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
)


def _inject_custom_styles() -> None:
    """Apply lightweight, theme-friendly CSS styling for badges and cards."""
    st.markdown(
        """
        <style>
        .genre-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            margin: 0.1rem 0.25rem 0.25rem 0;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            background-color: rgba(120, 130, 160, 0.16);
            border: 1px solid rgba(120, 130, 160, 0.28);
        }
        .match-badge {
            display: inline-block;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background-color: rgba(46, 160, 67, 0.16);
            border: 1px solid rgba(46, 160, 67, 0.35);
            margin-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading MovieLens catalog...")
def get_movies_data() -> pd.DataFrame:
    """Load and cache the preprocessed MovieLens dataset."""
    return load_processed_movies()


@st.cache_resource(show_spinner="Building TF-IDF recommendation model...")
def get_recommender(_movies_df: pd.DataFrame) -> MovieRecommender:
    """Fit and cache the TF-IDF content-based recommender once per session."""
    return MovieRecommender(_movies_df)


def _get_prefs_path() -> Path:
    """Return the active JSON path for saving user preferences."""
    return Path(st.session_state.get("prefs_path", DEFAULT_PREFS_PATH))


def _persist_preferences() -> None:
    """Save current favorites and ratings to disk, surfacing a warning on error."""
    saved = save_user_preferences(
        favorite_ids=st.session_state.get("favorite_ids", []),
        user_ratings=st.session_state.get("user_ratings", {}),
        filepath=_get_prefs_path(),
    )
    if not saved:
        st.session_state["storage_warning"] = (
            "Could not save your preferences to disk. Changes remain active for this session."
        )
    else:
        st.session_state.pop("storage_warning", None)


def _init_session_state(movies_df: pd.DataFrame) -> None:
    """Initialize session state and load persisted local preferences once."""
    if "prefs_loaded" not in st.session_state:
        valid_ids = set(movies_df["movieId"].astype(int).tolist())
        favorites, ratings, had_error = load_user_preferences(
            filepath=_get_prefs_path(),
            valid_movie_ids=valid_ids,
        )
        st.session_state["favorite_ids"] = favorites
        st.session_state["favorites_multiselect"] = list(favorites)
        st.session_state["user_ratings"] = ratings
        st.session_state["prefs_loaded"] = True
        if had_error:
            st.session_state["storage_warning"] = (
                "Saved preferences file was unreadable and has been reset safely."
            )

    if "browse_page" not in st.session_state:
        st.session_state["browse_page"] = 1
    if "selected_movie_id" not in st.session_state and not movies_df.empty:
        st.session_state["selected_movie_id"] = int(movies_df.iloc[0]["movieId"])
    if "favorite_ids" not in st.session_state:
        st.session_state["favorite_ids"] = []
    if "favorites_multiselect" not in st.session_state:
        st.session_state["favorites_multiselect"] = list(
            st.session_state["favorite_ids"]
        )
    if "user_ratings" not in st.session_state:
        st.session_state["user_ratings"] = {}


def _toggle_favorite(movie_id: int) -> None:
    """Add or remove a movieId from favorites, sync multiselect, and persist."""
    favorites = list(st.session_state.get("favorite_ids", []))
    if movie_id in favorites:
        favorites.remove(movie_id)
    else:
        favorites.append(movie_id)
    st.session_state["favorite_ids"] = favorites
    st.session_state["favorites_multiselect"] = list(favorites)
    _persist_preferences()


def _sync_favorites_from_multiselect() -> None:
    """Update canonical favorite_ids when user edits the multiselect widget."""
    st.session_state["favorite_ids"] = list(
        st.session_state.get("favorites_multiselect", [])
    )
    _persist_preferences()


def _save_star_rating(movie_id: int, widget_key: str) -> None:
    """Save or clear a 1-5 star rating from st.feedback('stars') and persist."""
    selected_idx = st.session_state.get(widget_key)
    ratings = dict(st.session_state.get("user_ratings", {}))
    if selected_idx is None:
        ratings.pop(movie_id, None)
    else:
        ratings[movie_id] = int(selected_idx) + 1
    st.session_state["user_ratings"] = ratings
    _persist_preferences()


def _clear_rating(movie_id: int) -> None:
    """Remove the user's personal rating for a movie and persist."""
    ratings = dict(st.session_state.get("user_ratings", {}))
    ratings.pop(movie_id, None)
    st.session_state["user_ratings"] = ratings
    st.session_state.pop(f"rating_stars_{movie_id}", None)
    _persist_preferences()


def _clear_all_favorites() -> None:
    """Clear all saved favorites and persist."""
    st.session_state["favorite_ids"] = []
    st.session_state["favorites_multiselect"] = []
    _persist_preferences()


def _clear_all_ratings() -> None:
    """Clear all saved user ratings and persist."""
    for mid in list(st.session_state.get("user_ratings", {}).keys()):
        st.session_state.pop(f"rating_stars_{mid}", None)
    st.session_state["user_ratings"] = {}
    _persist_preferences()


def _reset_filters() -> None:
    """Reset sidebar search and filter controls back to defaults."""
    st.session_state["search_query_input"] = ""
    st.session_state["genre_filter_input"] = []
    st.session_state["min_rating_input"] = 0.0
    st.session_state["sort_option_input"] = SORT_OPTIONS[0]
    st.session_state["browse_page"] = 1


def _format_year(year_value: object) -> str:
    """Format nullable movie year cleanly for display."""
    return str(int(year_value)) if pd.notna(year_value) else "Unknown"


def _format_movie_option(row: pd.Series) -> str:
    """Format a movie label for dropdown selection."""
    year_label = f" ({int(row['year'])})" if pd.notna(row["year"]) else ""
    return f"{row['title']}{year_label}  [#{int(row['movieId'])}]"


def _format_rating(avg_rating: float, rating_count: int) -> str:
    """Format rating text consistently across cards and details."""
    if rating_count == 0:
        return "No community ratings yet"
    return f"⭐ {avg_rating:.2f} / 5.0 ({rating_count:,} ratings)"


def _format_user_stars(stars: int) -> str:
    """Format a 1-5 user rating with star icons."""
    return f"{'★' * stars}{'☆' * (5 - stars)} ({stars}/5)"


def _render_genre_pills(genres_str: str) -> None:
    """Render movie genres as clean pill badges."""
    if not genres_str:
        st.caption("No genres listed")
        return

    pills = "".join(
        f"<span class='genre-pill'>{html.escape(g.strip())}</span>"
        for g in genres_str.split(",")
        if g.strip()
    )
    st.markdown(pills, unsafe_allow_html=True)


def _render_movie_card(row: pd.Series, key_prefix: str = "browse") -> None:
    """Render one responsive movie card inside a bordered container."""
    movie_id = int(row["movieId"])
    year_str = _format_year(row["year"])
    rating_str = _format_rating(float(row["avg_rating"]), int(row["rating_count"]))
    is_fav = movie_id in st.session_state["favorite_ids"]
    user_rating = st.session_state["user_ratings"].get(movie_id)

    with st.container(border=True):
        st.subheader(f"{row['title']} ({year_str})")
        _render_genre_pills(str(row["genres"]))
        st.write(rating_str)
        if user_rating is not None:
            st.caption(f"Your rating: {_format_user_stars(user_rating)}")

        btn_left, btn_right = st.columns(2)
        with btn_left:
            if st.button(
                "🔍 Details",
                key=f"{key_prefix}_details_{movie_id}",
                use_container_width=True,
            ):
                st.session_state["selected_movie_id"] = movie_id
                st.toast(f"Selected '{row['title']}' — open the Movie Details tab!")
        with btn_right:
            fav_label = "💔 Remove" if is_fav else "❤️ Favorite"
            st.button(
                fav_label,
                key=f"{key_prefix}_fav_{movie_id}",
                on_click=_toggle_favorite,
                args=(movie_id,),
                use_container_width=True,
            )


def _render_recommendations_tab(
    movies_df: pd.DataFrame,
    recommender: MovieRecommender,
    labels: dict[int, str],
    sorted_ids: list[int],
) -> None:
    """Render the AI Recommendations tab with multi-select favorites and scores."""
    st.subheader("AI Movie Recommendations")
    st.write(
        "Pick one or more favorite movies below (or click **❤️ Favorite** while "
        "browsing), and our TF-IDF + cosine similarity model will find similar films."
    )

    ctrl_left, ctrl_right = st.columns([3, 1])
    with ctrl_left:
        st.multiselect(
            "Select your favorite movies",
            options=sorted_ids,
            format_func=lambda mid: labels[mid],
            key="favorites_multiselect",
            on_change=_sync_favorites_from_multiselect,
            placeholder="Type a movie title to add favorites...",
        )
    with ctrl_right:
        top_n = st.slider(
            "Recommendations",
            min_value=5,
            max_value=10,
            value=6,
            help="Choose between 5 and 10 recommended movies.",
        )

    favorite_ids = st.session_state["favorite_ids"]
    if not favorite_ids:
        st.info(
            "No favorite movies selected yet. Choose at least one favorite movie "
            "above or click **❤️ Favorite** on any movie card to see personalized "
            "recommendations."
        )
        return

    recs_df = recommender.recommend(favorite_ids, top_n=top_n)
    if recs_df.empty:
        st.warning(
            "The selected movie(s) do not have enough genre or tag metadata to "
            "compute similarity. Try adding another favorite movie!"
        )
        return

    st.markdown(f"#### Top {len(recs_df)} Similar Movies")
    rec_rows = [row for _, row in recs_df.iterrows()]
    for start_idx in range(0, len(rec_rows), 2):
        cols = st.columns(2)
        for col_offset, (col, row) in enumerate(
            zip(cols, rec_rows[start_idx : start_idx + 2])
        ):
            rank = start_idx + col_offset + 1
            movie_id = int(row["movieId"])
            score = float(row["similarity_score"])
            pct = score * 100
            is_fav = movie_id in favorite_ids
            user_rating = st.session_state["user_ratings"].get(movie_id)

            with col:
                with st.container(border=True):
                    st.markdown(
                        f"**#{rank}. {row['title']} ({_format_year(row['year'])})**"
                    )
                    st.markdown(
                        f"<span class='match-badge'>Similarity: {pct:.1f}% ({score:.4f})</span>",
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(score, 0.0), 1.0))
                    _render_genre_pills(str(row["genres"]))
                    st.write(
                        _format_rating(
                            float(row["avg_rating"]), int(row["rating_count"])
                        )
                    )
                    if row["tags"]:
                        st.caption(f"Tags: {row['tags']}")
                    if user_rating is not None:
                        st.caption(f"Your rating: {_format_user_stars(user_rating)}")

                    act_left, act_right = st.columns(2)
                    with act_left:
                        if st.button(
                            "🔍 Details",
                            key=f"rec_details_{movie_id}",
                            use_container_width=True,
                        ):
                            st.session_state["selected_movie_id"] = movie_id
                            st.toast(
                                f"Selected '{row['title']}' — open the Movie Details tab!"
                            )
                    with act_right:
                        st.button(
                            "💔 Remove" if is_fav else "❤️ Favorite",
                            key=f"rec_fav_{movie_id}",
                            on_click=_toggle_favorite,
                            args=(movie_id,),
                            use_container_width=True,
                        )


def _render_movie_details(
    movies_df: pd.DataFrame,
    labels: dict[int, str],
    sorted_ids: list[int],
) -> None:
    """Render the Movie Details tab with favorite toggle and 1-5 star rating."""
    st.subheader("Movie Details & Rating")
    if movies_df.empty or not sorted_ids:
        st.info("No movies are available to inspect.")
        return

    default_id = st.session_state.get("selected_movie_id", sorted_ids[0])
    if default_id not in labels:
        st.warning("Previously selected movie was not found; showing the top movie.")
        default_id = sorted_ids[0]

    selected_id = st.selectbox(
        "Choose a movie to inspect",
        options=sorted_ids,
        index=sorted_ids.index(default_id),
        format_func=lambda mid: labels[mid],
    )
    st.session_state["selected_movie_id"] = selected_id

    matches = movies_df.loc[movies_df["movieId"] == selected_id]
    if matches.empty:
        st.error("Selected movie could not be found in the catalog.")
        return

    movie = matches.iloc[0]
    is_fav = selected_id in st.session_state["favorite_ids"]
    user_rating = st.session_state["user_ratings"].get(selected_id)

    with st.container(border=True):
        left_col, right_col = st.columns([2, 1])
        with left_col:
            st.markdown(f"### {movie['title']}")
            st.write(f"**Release Year:** {_format_year(movie['year'])}")
            st.write("**Genres:**")
            _render_genre_pills(str(movie["genres"]))
            tags_text = movie["tags"] if movie["tags"] else "No community tags yet"
            st.write(f"**Community Tags:** {tags_text}")

            st.divider()
            st.write("**Rate this movie (1–5 stars):**")
            rating_key = f"rating_stars_{selected_id}"
            default_idx = user_rating - 1 if user_rating is not None else None
            st.feedback(
                "stars",
                key=rating_key,
                default=default_idx,
                on_change=_save_star_rating,
                args=(selected_id, rating_key),
            )
            if user_rating is not None:
                st.success(f"Your rating: {_format_user_stars(user_rating)}")
                st.button(
                    "Clear My Rating",
                    key=f"clear_rating_{selected_id}",
                    on_click=_clear_rating,
                    args=(selected_id,),
                )

        with right_col:
            avg_display = (
                f"{movie['avg_rating']:.2f} / 5.0"
                if int(movie["rating_count"]) > 0
                else "N/A"
            )
            st.metric("Average Rating", avg_display)
            st.metric("Number of Ratings", f"{int(movie['rating_count']):,}")
            st.caption(f"MovieLens ID: #{int(movie['movieId'])}")
            st.button(
                "💔 Remove from Favorites" if is_fav else "❤️ Add to Favorites",
                key=f"details_fav_{selected_id}",
                on_click=_toggle_favorite,
                args=(selected_id,),
                use_container_width=True,
            )


def _render_my_activity_tab(movies_df: pd.DataFrame) -> None:
    """Render the user's saved favorite movies and personal ratings."""
    st.subheader("My Favorites & Personal Ratings")
    st.caption(
        f"Your favorites and ratings are automatically saved locally to `{_get_prefs_path().name}`."
    )
    fav_ids = st.session_state["favorite_ids"]
    user_ratings = st.session_state["user_ratings"]

    fav_col, rate_col = st.columns(2)

    with fav_col:
        header_l, header_r = st.columns([3, 1])
        header_l.markdown(f"#### ❤️ Favorite Movies ({len(fav_ids)})")
        if fav_ids:
            header_r.button(
                "Clear All",
                key="clear_all_favs_btn",
                on_click=_clear_all_favorites,
                use_container_width=True,
            )
        if not fav_ids:
            st.info("You have not added any favorite movies yet.")
        else:
            fav_rows = movies_df[movies_df["movieId"].isin(fav_ids)]
            for _, row in fav_rows.iterrows():
                mid = int(row["movieId"])
                with st.container(border=True):
                    st.write(f"**{row['title']} ({_format_year(row['year'])})**")
                    _render_genre_pills(str(row["genres"]))
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button(
                            "🔍 Details",
                            key=f"mylist_details_{mid}",
                            use_container_width=True,
                        ):
                            st.session_state["selected_movie_id"] = mid
                            st.toast(f"Selected '{row['title']}'")
                    with c2:
                        st.button(
                            "Remove",
                            key=f"mylist_remove_fav_{mid}",
                            on_click=_toggle_favorite,
                            args=(mid,),
                            use_container_width=True,
                        )

    with rate_col:
        r_header_l, r_header_r = st.columns([3, 1])
        r_header_l.markdown(f"#### ⭐ Rated Movies ({len(user_ratings)})")
        if user_ratings:
            r_header_r.button(
                "Clear All",
                key="clear_all_ratings_btn",
                on_click=_clear_all_ratings,
                use_container_width=True,
            )
        if not user_ratings:
            st.info("You have not rated any movies yet. Rate movies in Movie Details!")
        else:
            rated_rows = movies_df[movies_df["movieId"].isin(user_ratings.keys())]
            for _, row in rated_rows.iterrows():
                mid = int(row["movieId"])
                stars = user_ratings[mid]
                with st.container(border=True):
                    st.write(f"**{row['title']} ({_format_year(row['year'])})**")
                    st.write(f"Your Rating: {_format_user_stars(stars)}")
                    st.caption(
                        _format_rating(
                            float(row["avg_rating"]), int(row["rating_count"])
                        )
                    )
                    st.button(
                        "Clear Rating",
                        key=f"mylist_clear_rate_{mid}",
                        on_click=_clear_rating,
                        args=(mid,),
                    )


def main() -> None:
    _inject_custom_styles()

    try:
        movies_df = get_movies_data()
        recommender = get_recommender(movies_df)
    except Exception as exc:
        st.error(
            "Unable to load the MovieLens dataset or build the recommendation model. "
            f"Please check your local `data/` folder or internet connection. ({exc})"
        )
        st.stop()

    all_genres = extract_all_genres(movies_df)
    _init_session_state(movies_df)

    if st.session_state.get("storage_warning"):
        st.warning(st.session_state["storage_warning"])

    sorted_catalog = movies_df.sort_values(
        by=["rating_count", "title"],
        ascending=[False, True],
    ).reset_index(drop=True)
    sorted_ids = sorted_catalog["movieId"].astype(int).tolist()
    labels = {
        int(row["movieId"]): _format_movie_option(row)
        for _, row in sorted_catalog.iterrows()
    }

    st.title("🎬 AI Movie Recommendation System")
    st.caption(
        "Browse the MovieLens catalog, pick your favorite movies, get TF-IDF "
        "content-based recommendations, and rate films."
    )

    with st.sidebar:
        st.header("Filter & Search")
        search_query = st.text_input(
            "Search by title",
            key="search_query_input",
            placeholder="e.g. Toy Story, Matrix, Inception",
        )
        selected_genres = st.multiselect(
            "Filter by genre",
            options=all_genres,
            key="genre_filter_input",
            placeholder="Select one or more genres",
        )
        min_rating = st.slider(
            "Minimum average rating",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.5,
            key="min_rating_input",
        )
        sort_option = st.selectbox(
            "Sort movies by",
            options=list(SORT_OPTIONS),
            key="sort_option_input",
        )
        view_mode = st.radio(
            "Display layout",
            options=["Cards", "Table"],
            horizontal=True,
        )
        st.button(
            "Reset Filters",
            key="sidebar_reset_filters",
            on_click=_reset_filters,
            use_container_width=True,
        )
        st.divider()
        st.caption(
            f"❤️ Favorites: **{len(st.session_state['favorite_ids'])}**  |  "
            f"⭐ Rated: **{len(st.session_state['user_ratings'])}**"
        )

    filter_signature = (search_query, tuple(selected_genres), min_rating, sort_option)
    if st.session_state.get("last_filter_signature") != filter_signature:
        st.session_state["browse_page"] = 1
        st.session_state["last_filter_signature"] = filter_signature

    filtered_df = filter_movies(
        movies_df,
        search_query=search_query,
        selected_genres=selected_genres,
        min_rating=min_rating,
        sort_option=sort_option,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Matching Movies", f"{len(filtered_df):,}")
    rated_subset = filtered_df[filtered_df["rating_count"] > 0]
    mean_rating = (
        f"{rated_subset['avg_rating'].mean():.2f}"
        if not rated_subset.empty
        else "N/A"
    )
    col2.metric("Average Catalog Rating", mean_rating)
    col3.metric("Favorites Selected", f"{len(st.session_state['favorite_ids'])}")
    col4.metric("Your Ratings", f"{len(st.session_state['user_ratings'])}")

    browse_tab, rec_tab, details_tab, mylist_tab = st.tabs(
        [
            "🎬 Browse Movies",
            "✨ Recommendations",
            "🔍 Movie Details",
            "⭐ My Favorites & Ratings",
        ]
    )

    with browse_tab:
        if filtered_df.empty:
            st.warning(
                "No movies match your current search and filter settings. "
                "Try clearing your search text or removing a genre filter."
            )
            st.button(
                "Reset All Filters",
                key="empty_state_reset_filters",
                on_click=_reset_filters,
            )
        else:
            page_df, current_page, total_pages = paginate_movies(
                filtered_df,
                page=st.session_state["browse_page"],
                page_size=PAGE_SIZE,
            )
            st.session_state["browse_page"] = current_page

            if view_mode == "Table":
                table_df = page_df[
                    ["title", "year", "genres", "avg_rating", "rating_count"]
                ].copy()
                table_df["year"] = table_df["year"].apply(_format_year)
                table_df["genres"] = table_df["genres"].replace("", "No genres listed")
                table_df.columns = [
                    "Title",
                    "Year",
                    "Genres",
                    "Avg Rating",
                    "Ratings",
                ]
                st.dataframe(table_df, use_container_width=True, hide_index=True)
            else:
                cards = [row for _, row in page_df.iterrows()]
                for start_idx in range(0, len(cards), 3):
                    cols = st.columns(3)
                    for col, row in zip(cols, cards[start_idx : start_idx + 3]):
                        with col:
                            _render_movie_card(row, key_prefix="browse")

            nav_left, nav_mid, nav_right = st.columns([1, 2, 1])
            with nav_left:
                if st.button(
                    "⬅ Previous",
                    disabled=current_page <= 1,
                    use_container_width=True,
                ):
                    st.session_state["browse_page"] = current_page - 1
                    st.rerun()
            with nav_mid:
                st.markdown(
                    f"<div style='text-align:center; padding-top:0.4rem;'>"
                    f"Page <b>{current_page}</b> of <b>{total_pages}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with nav_right:
                if st.button(
                    "Next ➡",
                    disabled=current_page >= total_pages,
                    use_container_width=True,
                ):
                    st.session_state["browse_page"] = current_page + 1
                    st.rerun()

    with rec_tab:
        _render_recommendations_tab(movies_df, recommender, labels, sorted_ids)

    with details_tab:
        _render_movie_details(movies_df, labels, sorted_ids)

    with mylist_tab:
        _render_my_activity_tab(movies_df)


if __name__ == "__main__":
    main()
