"""Streamlit web interface for the AI Movie Recommendation System."""

import pandas as pd
import streamlit as st

from src.catalog import (
    SORT_OPTIONS,
    extract_all_genres,
    filter_movies,
    paginate_movies,
)
from src.preprocessing import load_processed_movies

PAGE_SIZE = 18

st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
)


@st.cache_data(show_spinner="Loading MovieLens catalog...")
def get_movies_data() -> pd.DataFrame:
    """Load and cache the preprocessed MovieLens dataset."""
    return load_processed_movies()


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
        return "No ratings yet"
    return f"⭐ {avg_rating:.2f} / 5.0 ({rating_count:,} ratings)"


def _render_movie_card(row: pd.Series) -> None:
    """Render one responsive movie card inside a bordered container."""
    movie_id = int(row["movieId"])
    year_str = _format_year(row["year"])
    genres_str = row["genres"] if row["genres"] else "No genres listed"
    rating_str = _format_rating(float(row["avg_rating"]), int(row["rating_count"]))

    with st.container(border=True):
        st.subheader(f"{row['title']} ({year_str})")
        st.caption(genres_str)
        st.write(rating_str)
        if st.button("View Details", key=f"view_details_{movie_id}", use_container_width=True):
            st.session_state["selected_movie_id"] = movie_id
            st.toast(f"Selected '{row['title']}' — open the Movie Details tab!")


def _render_movie_details(movies_df: pd.DataFrame) -> None:
    """Render the Movie Details tab for inspecting any movie in the catalog."""
    st.subheader("Movie Details")
    if movies_df.empty:
        st.info("No movies are available to inspect.")
        return

    sorted_catalog = movies_df.sort_values(
        by=["rating_count", "title"],
        ascending=[False, True],
    ).reset_index(drop=True)

    movie_ids = sorted_catalog["movieId"].astype(int).tolist()
    labels = {
        int(row["movieId"]): _format_movie_option(row)
        for _, row in sorted_catalog.iterrows()
    }

    default_id = st.session_state.get("selected_movie_id", movie_ids[0])
    if default_id not in labels:
        default_id = movie_ids[0]

    selected_id = st.selectbox(
        "Choose a movie to inspect",
        options=movie_ids,
        index=movie_ids.index(default_id),
        format_func=lambda mid: labels[mid],
    )
    st.session_state["selected_movie_id"] = selected_id

    movie = sorted_catalog.loc[sorted_catalog["movieId"] == selected_id].iloc[0]

    with st.container(border=True):
        left_col, right_col = st.columns([2, 1])
        with left_col:
            st.markdown(f"### {movie['title']}")
            st.write(f"**Release Year:** {_format_year(movie['year'])}")
            genres_text = movie["genres"] if movie["genres"] else "No genres listed"
            st.write(f"**Genres:** {genres_text}")
            tags_text = movie["tags"] if movie["tags"] else "No community tags yet"
            st.write(f"**Community Tags:** {tags_text}")

        with right_col:
            avg_display = (
                f"{movie['avg_rating']:.2f} / 5.0"
                if int(movie["rating_count"]) > 0
                else "N/A"
            )
            st.metric("Average Rating", avg_display)
            st.metric("Number of Ratings", f"{int(movie['rating_count']):,}")
            st.caption(f"MovieLens ID: #{int(movie['movieId'])}")


def main() -> None:
    movies_df = get_movies_data()
    all_genres = extract_all_genres(movies_df)

    if "browse_page" not in st.session_state:
        st.session_state["browse_page"] = 1
    if "selected_movie_id" not in st.session_state and not movies_df.empty:
        st.session_state["selected_movie_id"] = int(movies_df.iloc[0]["movieId"])

    st.title("🎬 AI Movie Recommendation System")
    st.caption(
        "Browse the MovieLens catalog, search by title, filter by genre, "
        "and inspect detailed movie metadata."
    )

    with st.sidebar:
        st.header("Filter & Search")
        search_query = st.text_input(
            "Search by title",
            placeholder="e.g. Toy Story, Matrix, Inception",
        )
        selected_genres = st.multiselect(
            "Filter by genre",
            options=all_genres,
            placeholder="Select one or more genres",
        )
        min_rating = st.slider(
            "Minimum average rating",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.5,
        )
        sort_option = st.selectbox("Sort movies by", options=list(SORT_OPTIONS))
        view_mode = st.radio(
            "Display layout",
            options=["Cards", "Table"],
            horizontal=True,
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

    col1, col2, col3 = st.columns(3)
    col1.metric("Matching Movies", f"{len(filtered_df):,}")
    rated_subset = filtered_df[filtered_df["rating_count"] > 0]
    mean_rating = (
        f"{rated_subset['avg_rating'].mean():.2f}"
        if not rated_subset.empty
        else "N/A"
    )
    col2.metric("Average Catalog Rating", mean_rating)
    col3.metric(
        "Active Genre Filters",
        ", ".join(selected_genres) if selected_genres else "All Genres",
    )

    browse_tab, details_tab = st.tabs(["🎬 Browse Movies", "🔍 Movie Details"])

    with browse_tab:
        if filtered_df.empty:
            st.warning("No movies match your current search and filter settings.")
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
                            _render_movie_card(row)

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

    with details_tab:
        _render_movie_details(movies_df)


if __name__ == "__main__":
    main()
