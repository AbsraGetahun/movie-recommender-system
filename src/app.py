# app.py - Movie Recommender System Web App
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

# Set page config
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    """Load and cache the movie data"""
    # Load movies
    movies = pd.read_csv('../data/ml-100k/u.item', sep='|', encoding='latin-1',
                        names=['movie_id', 'title', 'release_date', 'video_release_date',
                               'imdb_url', 'unknown', 'Action', 'Adventure', 'Animation',
                               'Children', 'Comedy', 'Crime', 'Documentary', 'Drama',
                               'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
                               'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'])
    
    # Load ratings
    ratings = pd.read_csv('../data/ml-100k/u.data', sep='\t',
                         names=['user_id', 'movie_id', 'rating', 'timestamp'])
    
    # Create user-item matrix
    user_item_matrix = ratings.pivot_table(
        index='user_id',
        columns='movie_id',
        values='rating',
        fill_value=0
    )
    
    return movies, ratings, user_item_matrix

# Load data
movies, ratings, user_item_matrix = load_data()

# Title and description
st.title("🎬 Movie Recommendation System")
st.markdown("""
This system uses collaborative filtering to recommend movies based on user preferences.
Select a user ID to see personalized recommendations!
""")

# Sidebar for controls
with st.sidebar:
    st.header("⚙️ Controls")
    
    # User selection
    user_id = st.selectbox(
        "Select User ID",
        options=list(range(1, 944)),
        index=0,
        help="Choose a user ID (1-943) to get recommendations"
    )
    
    # Algorithm selection
    algorithm = st.radio(
        "Recommendation Algorithm",
        ["User-User Collaborative Filtering", "Item-Item Collaborative Filtering", "Hybrid (Popularity + CF)"],
        index=0
    )
    
    # Number of recommendations
    num_recs = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10,
        help="How many movies to recommend"
    )
    
    st.markdown("---")
    st.markdown("### 📊 Dataset Info")
    st.write(f"**Users:** {user_item_matrix.shape[0]}")
    st.write(f"**Movies:** {user_item_matrix.shape[1]}")
    st.write(f"**Ratings:** {len(ratings):,}")
    
    # Show user's rating stats if they exist
    if user_id <= user_item_matrix.shape[0]:
        user_ratings = user_item_matrix.iloc[user_id-1]
        rated_count = (user_ratings > 0).sum()
        st.markdown("---")
        st.markdown(f"### 👤 User {user_id} Stats")
        st.write(f"Movies rated: {rated_count}")
        if rated_count > 0:
            avg_rating = user_ratings[user_ratings > 0].mean()
            st.write(f"Average rating: {avg_rating:.2f} ⭐")

# Recommendation functions
def get_user_similarity():
    """Calculate user similarity matrix"""
    # Use cached similarity matrix if exists
    cache_file = "../cache/user_similarity.pkl"
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    # Calculate cosine similarity
    similarity = cosine_similarity(user_item_matrix)
    similarity_df = pd.DataFrame(
        similarity,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )
    
    # Cache for future use
    os.makedirs("../cache", exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(similarity_df, f)
    
    return similarity_df

def user_user_recommend(user_id, n_similar=50, n_recommend=10):
    """User-User Collaborative Filtering"""
    # Get similarity matrix
    similarity_df = get_user_similarity()
    
    # Get similar users
    user_similarities = similarity_df[user_id].sort_values(ascending=False)[1:n_similar+1]
    
    # Get movies user hasn't rated
    user_ratings = user_item_matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index
    
    if len(unrated_movies) == 0:
        return []
    
    # Predict ratings for unrated movies
    predictions = []
    for movie_id in unrated_movies[:n_recommend*3]:  # Check more than needed
        # Get ratings from similar users
        similar_users_ratings = user_item_matrix.loc[user_similarities.index, movie_id]
        
        # Only consider users who rated this movie
        rated_users = similar_users_ratings[similar_users_ratings > 0]
        
        if len(rated_users) > 0:
            # Weight by similarity
            sim_scores = user_similarities.loc[rated_users.index]
            predicted_rating = np.dot(rated_users.values, sim_scores.values) / sim_scores.sum()
            predictions.append((movie_id, predicted_rating))
    
    # Sort by predicted rating and return top N
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:n_recommend]

def item_item_recommend(user_id, n_recommend=10):
    """Item-Item Collaborative Filtering (Simplified)"""
    # Get user's rated movies
    user_ratings = user_item_matrix.loc[user_id]
    rated_movies = user_ratings[user_ratings > 0].index
    
    if len(rated_movies) == 0:
        return []
    
    # Get movie similarity (simplified - would normally precompute)
    movie_similarity = cosine_similarity(user_item_matrix.T)
    movie_similarity_df = pd.DataFrame(
        movie_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )
    
    # Predict ratings for unrated movies
    unrated_movies = user_ratings[user_ratings == 0].index
    predictions = []
    
    for movie_id in unrated_movies[:n_recommend*3]:
        # Find similar movies that user rated
        similar_movies = movie_similarity_df[movie_id].sort_values(ascending=False)[:20]
        similar_rated = similar_movies[similar_movies.index.isin(rated_movies)]
        
        if len(similar_rated) > 0:
            predicted_rating = user_ratings.loc[similar_rated.index].mean()
            predictions.append((movie_id, predicted_rating))
    
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:n_recommend]

def hybrid_recommend(user_id, n_recommend=10):
    """Hybrid recommendation with popularity fallback"""
    # First try user-user CF
    user_cf_recs = user_user_recommend(user_id, n_recommend=n_recommend)
    
    if len(user_cf_recs) >= n_recommend:
        return user_cf_recs
    
    # If not enough recommendations, add popular movies
    movie_popularity = (user_item_matrix > 0).sum()
    popular_movies = movie_popularity.sort_values(ascending=False).index
    
    # Get movies user hasn't rated
    user_ratings = user_item_matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index
    
    # Add popular unrated movies
    additional_recs = []
    for movie_id in popular_movies:
        if movie_id in unrated_movies and movie_id not in [r[0] for r in user_cf_recs]:
            popularity_score = movie_popularity[movie_id] / user_item_matrix.shape[0]
            additional_recs.append((movie_id, popularity_score))
        if len(user_cf_recs) + len(additional_recs) >= n_recommend:
            break
    
    # Combine and sort
    all_recs = user_cf_recs + additional_recs
    all_recs.sort(key=lambda x: x[1], reverse=True)
    return all_recs[:n_recommend]

# Main content area
tab1, tab2, tab3 = st.tabs(["🎯 Recommendations", "📊 User Analysis", "ℹ️ About"])

with tab1:
    st.header(f"Recommendations for User {user_id}")
    
    # Get recommendations based on selected algorithm
    with st.spinner("Generating recommendations..."):
        if algorithm == "User-User Collaborative Filtering":
            recommendations = user_user_recommend(user_id, n_recommend=num_recs)
        elif algorithm == "Item-Item Collaborative Filtering":
            recommendations = item_item_recommend(user_id, n_recommend=num_recs)
        else:  # Hybrid
            recommendations = hybrid_recommend(user_id, n_recommend=num_recs)
    
    if recommendations:
        # Display recommendations in columns
        cols = st.columns(2)
        for idx, (movie_id, score) in enumerate(recommendations):
            with cols[idx % 2]:
                # Get movie info
                movie_info = movies[movies['movie_id'] == movie_id]
                if not movie_info.empty:
                    title = movie_info.iloc[0]['title']
                    # Extract genres
                    genres = []
                    genre_cols = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 
                                 'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
                                 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
                                 'Thriller', 'War', 'Western']
                    for genre in genre_cols:
                        if movie_info.iloc[0][genre] == 1:
                            genres.append(genre)
                    
                    # Display movie card
                    with st.container():
                        st.markdown(f"### {title}")
                        st.markdown(f"**Predicted Rating:** {score:.2f} ⭐")
                        st.markdown(f"**Genres:** {', '.join(genres[:3])}")
                        st.markdown(f"**Movie ID:** {movie_id}")
                        st.markdown("---")
                else:
                    st.write(f"Movie ID {movie_id} (Score: {score:.2f})")
    else:
        st.warning("No recommendations available. This user may have rated all movies or the algorithm needs more data.")

with tab2:
    st.header(f"Analysis for User {user_id}")
    
    # User's rating distribution
    user_ratings = user_item_matrix.iloc[user_id-1]
    rated_movies = user_ratings[user_ratings > 0]
    
    if len(rated_movies) > 0:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Movies Rated", len(rated_movies))
        with col2:
            st.metric("Average Rating", f"{rated_movies.mean():.2f} ⭐")
        with col3:
            st.metric("Rating Std Dev", f"{rated_movies.std():.2f}")
        
        # Show user's top rated movies
        st.subheader("User's Top Rated Movies")
        top_rated = rated_movies.sort_values(ascending=False).head(10)
        
        for movie_id, rating in top_rated.items():
            movie_info = movies[movies['movie_id'] == movie_id]
            if not movie_info.empty:
                title = movie_info.iloc[0]['title']
                st.write(f"**{title}** - {rating} ⭐")
    else:
        st.info("This user hasn't rated any movies yet (cold-start user).")

with tab3:
    st.header("About This Project")
    
    st.markdown("""
    ### 🎯 Project Overview
    This Movie Recommendation System demonstrates different collaborative filtering techniques:
    
    **1. User-User Collaborative Filtering**
    - Finds users similar to you
    - Recommends movies they liked
    
    **2. Item-Item Collaborative Filtering**
    - Finds movies similar to ones you liked
    - Recommends similar movies
    
    **3. Hybrid Approach**
    - Combines collaborative filtering with popularity
    - Handles cold-start problems
    
    ### 📊 Dataset
    - **MovieLens 100k Dataset**
    - 943 users
    - 1,682 movies
    - 100,000 ratings (1-5 scale)
    
    ### 🚀 How to Use
    1. Select a User ID from the sidebar
    2. Choose an algorithm
    3. Adjust number of recommendations
    4. View personalized movie suggestions
    
    ### 🛠️ Technologies Used
    - Python, Pandas, NumPy
    - Scikit-learn for similarity calculations
    - Streamlit for web interface
    """)
    
    st.markdown("---")
    st.markdown("👨‍💻 *Built as a portfolio project to demonstrate machine learning and web development skills.*")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center'>"
    "🎬 Movie Recommender System • Built with Streamlit • "
    "<a href='https://github.com/AbsraGetahun/movie-recommender-system' target='_blank'>GitHub Repository</a>"
    "</div>",
    unsafe_allow_html=True
)