# 🎬 AI Movie Recommendation System

A lightweight, 100% free, local content-based movie recommendation web app built with **Python**, **Pandas**, **Scikit-learn**, and **Streamlit** using the **MovieLens `ml-latest-small`** dataset (no paid APIs required).

---

## Features

- **Browse & Paginate:** Explore 9,737 movies in responsive card or table layouts with title, release year, genres, and average community rating.
- **Search & Filter:** Search by title (supports natural titles like `"The Matrix"` as well as `"Matrix, The"`), filter by multiple genres, filter by minimum average rating, and sort by popularity, rating, release year, or title.
- **AI Content-Based Recommendations:** Select one or more favorite movies (via multi-select or card buttons) to get **5–10 similar movies** powered by **TF-IDF vectorization** and **cosine similarity**, complete with similarity scores and match progress bars.
- **Movie Details & 1–5 Star Ratings:** Inspect full movie metadata (genres, community tags, average rating, rating count) and rate movies from 1 to 5 stars.
- **Local Persistence:** Automatically saves your favorites and star ratings to `user_data/user_preferences.json` so your choices stay intact across restarts.

---

## Tech Stack

- **Python 3.10+** (verified on Python 3.14.3 on Windows 10)
- **Pandas** for data loading, cleaning, grouping, and merging
- **Scikit-learn** for `TfidfVectorizer` and `cosine_similarity`
- **Streamlit** for the interactive web interface
- **Dataset:** [MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/) (downloaded automatically on first run)

---

## Project Structure

```text
ML/
├── app.py                     # Main Streamlit web application
├── requirements.txt           # Core dependencies (pandas, scikit-learn, streamlit)
├── README.md                  # Project documentation and run instructions
├── data/                      # Downloaded MovieLens CSVs (ignored by git)
├── user_data/                 # Saved local preferences JSON (ignored by git)
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Downloads and loads MovieLens CSV tables
│   ├── preprocessing.py       # Cleans titles/years, merges ratings & tags, builds combined_features
│   ├── recommender.py         # TF-IDF + cosine similarity recommendation engine
│   ├── catalog.py             # Search, genre filtering, sorting, and pagination helpers
│   └── storage.py             # Safe local JSON save/load for favorites and ratings
└── tests/
    ├── test_data_loader.py
    ├── test_preprocessing.py
    ├── test_recommender.py
    ├── test_storage.py
    └── test_catalog_and_ui.py # Unit tests + Streamlit AppTest integration tests
```

---

## How to Run on Windows 10

Open **PowerShell** or **Command Prompt** inside the project folder (`AI-Movie-Recommendation-System`):

### 1. Create and Activate a Virtual Environment

In **PowerShell**:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt: `.venv\Scripts\activate.bat`.)*

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the Streamlit App

```powershell
streamlit run app.py
```

On the first run, the app automatically downloads and extracts `ml-latest-small.zip` (~1 MB) into `data/ml-latest-small/` and opens the web app in your browser at `http://localhost:8501`.

### 4. Run the Automated Tests (Optional)

```powershell
python -m unittest discover -s tests -v
```

You can also run the terminal previews for individual pipeline stages:
```powershell
python -m src.data_loader
python -m src.preprocessing
python -m src.recommender
```

---

## How the Recommendation Engine Works

1. **Preprocessing (`src/preprocessing.py`):** Extracts release years from titles, merges 100,836 ratings into `avg_rating` and `rating_count`, merges unique community tags, and combines genres + tags into one clean `combined_features` text string per movie.
2. **TF-IDF Vectorization (`src/recommender.py`):** Converts `combined_features` into weighted numeric vectors (`TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`), giving rare tags like `"pixar"` or `"cyberpunk"` higher weight than common words like `"drama"`.
3. **Cosine Similarity:** Averages your selected favorite movies' TF-IDF vectors into a single taste profile and computes cosine similarity against all 9,737 movies in milliseconds.

---

## Future Improvements

- **Collaborative Filtering:** Add user-based or matrix-factorization recommendations (e.g., SVD on `ratings.csv`) so the model also learns *"people who liked Movie A also liked Movie B"*—not just genre/tag overlap.
- **Hybrid Model:** Blend content-based TF-IDF scores with collaborative filtering scores and a Bayesian weighted rating (so obscure 1-vote 5.0 movies don't outrank acclaimed classics, and cold-start movies without tags still get strong recommendations).
- **Rich Metadata & Deployment:** Fetch movie posters and plot summaries (e.g., from TMDB API) for richer cards and descriptions, and deploy free on **Streamlit Community Cloud** directly from this GitHub repository.
