# app.py - Movie Recommender System Web App
import streamlit as st  # For creating web interface
import pandas as pd     # For data manipulation
import numpy as np      # For numerical operations
import pickle          # For saving/loading cached data
import os              # For file operations
import requests        # For API calls to TMDB
from sklearn.metrics.pairwise import cosine_similarity  # For calculating similarities

# ============================================================================
# USER SESSION MANAGEMENT (NEW)
# ============================================================================

# Initialize session state for user management
if 'users_database' not in st.session_state:
    st.session_state.users_database = {}  # Simulated database
    st.session_state.next_user_id = 1000  # Start after MovieLens IDs

if 'current_user' not in st.session_state:
    st.session_state.current_user = None  # Track logged in user

def create_or_get_user(selected_genres=None, movie_ratings=None):
    """
    Simulates user creation in a real database
    Returns: user_id and user_data
    """
    # Check if we already have a user in this session
    if st.session_state.current_user:
        user_id = st.session_state.current_user
        if user_id in st.session_state.users_database:
            # Update existing user
            user_data = st.session_state.users_database[user_id]
            if selected_genres:
                user_data['genres'] = list(set(user_data['genres'] + selected_genres))
            if movie_ratings:
                user_data['ratings'].update(movie_ratings)
            user_data['last_active'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            user_data['sessions'] += 1
            return user_id, user_data
    
    # Create new user
    user_id = st.session_state.next_user_id
    st.session_state.next_user_id += 1
    
    user_data = {
        'user_id': user_id,
        'username': f"user_{user_id}",
        'genres': selected_genres or [],
        'ratings': movie_ratings or {},
        'created_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'last_active': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'recommendations_received': 0,
        'sessions': 1,
        'preference_vector': None  # Will be filled later
    }
    
    # Store in "database"
    st.session_state.users_database[user_id] = user_data
    st.session_state.current_user = user_id
    
    # Simulate database write
    print(f"📝 Created new user #{user_id} with {len(selected_genres or [])} genres")
    
    return user_id, user_data

def show_user_dashboard(user_id):
    """Show user's personal dashboard"""
    if user_id not in st.session_state.users_database:
        return
    
    user_data = st.session_state.users_database[user_id]
    
    st.subheader(f"👤 Your Profile (User #{user_id})")
    
    # User stats in columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("User ID", f"#{user_id}")
    with col2:
        st.metric("Genres Liked", len(user_data['genres']))
    with col3:
        st.metric("Movies Rated", len(user_data['ratings']))
    with col4:
        st.metric("Sessions", user_data['sessions'])
    
    # Show genres
    if user_data['genres']:
        st.write("**Your favorite genres:**")
        cols = st.columns(4)
        for idx, genre in enumerate(user_data['genres']):
            with cols[idx % 4]:
                st.markdown(f"• {genre}")
    
    # Show recent ratings
    if user_data['ratings']:
        st.write("**Your recent ratings:**")
        for movie_id, rating in list(user_data['ratings'].items())[:5]:
            movie_info = movies[movies['movie_id'] == movie_id]
            if not movie_info.empty:
                title = movie_info.iloc[0]['title']
                stars = "⭐" * rating
                st.write(f"• {title}: {stars}")
    
    st.caption(f"Member since: {user_data['created_at']}")
    st.caption(f"Last active: {user_data['last_active']}")

# ============================================================================
# PAGE CONFIG
# ============================================================================

# Set page config - controls how the Streamlit page looks
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"  # Uses full width of browser
)

# ============================================================================
# TMDB API FUNCTION
# ============================================================================

def get_movie_poster(movie_title, year=None):
    """
    Fetch movie poster from TMDB API
    Returns poster URL or None if not found
    """
    API_KEY = "d8028182977fc4565817889851b64341"
    
    # Extract year from title if present (e.g., "Toy Story (1995)")
    import re
    year_match = re.search(r'\((\d{4})\)', movie_title)
    if year_match:
        year = year_match.group(1)
    
    # Clean title - remove year in parentheses for better search
    clean_title = re.sub(r'\s*\(\d{4}\)', '', movie_title).strip()
    
    # Search for movie on TMDB
    search_url = "https://api.themoviedb.org/3/search/movie"
    params = {
        'api_key': API_KEY,
        'query': clean_title,
        'language': 'en-US',
        'page': 1
    }
    
    if year:
        params['year'] = year
    
    try:
        response = requests.get(search_url, params=params, timeout=3)
        if response.status_code == 200:
            results = response.json().get('results', [])
            if results:
                poster_path = results[0].get('poster_path')
                if poster_path:
                    return f"https://image.tmdb.org/t/p/w200{poster_path}"
    except Exception as e:
        pass
    
    return None

# ============================================================================
# MOVIE FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def create_movie_features(movies_df, ratings_df):
    """
    Create enhanced feature vectors for each movie
    Returns: DataFrame with movie_id and feature columns
    """
    # Create a copy of movies to avoid modifying original
    features = movies_df[['movie_id']].copy()
    
    # 1. Add all genre columns (they're already 0/1)
    genre_cols = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 
                 'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
                 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
                 'Thriller', 'War', 'Western']
    
    for genre in genre_cols:
        if genre in movies_df.columns:
            features[genre] = movies_df[genre]
    
    # 2. Add popularity feature (how many users rated this movie)
    try:
        movie_popularity = ratings_df.groupby('movie_id').size()
        max_popularity = movie_popularity.max()
        if max_popularity > 0:
            features['popularity'] = features['movie_id'].map(
                lambda x: movie_popularity.get(x, 0) / max_popularity
            )
        else:
            features['popularity'] = 0
    except:
        features['popularity'] = 0
    
    # 3. Add release year feature (extract from title)
    try:
        movies_df['release_year'] = movies_df['title'].str.extract(r'\((\d{4})\)')
        movies_df['release_year'] = pd.to_numeric(movies_df['release_year'], errors='coerce')
        
        min_year = movies_df['release_year'].min()
        max_year = movies_df['release_year'].max()
        
        if pd.notna(min_year) and pd.notna(max_year) and max_year > min_year:
            features['release_year_norm'] = features['movie_id'].map(
                lambda x: (movies_df.loc[movies_df['movie_id'] == x, 'release_year'].iloc[0] - min_year) / (max_year - min_year)
                if not movies_df.loc[movies_df['movie_id'] == x, 'release_year'].isna().iloc[0]
                else 0.5
            )
        else:
            features['release_year_norm'] = 0.5
    except:
        features['release_year_norm'] = 0.5
    
    # 4. Add average rating feature
    try:
        avg_ratings = ratings_df.groupby('movie_id')['rating'].mean()
        features['avg_rating_norm'] = features['movie_id'].map(
            lambda x: (avg_ratings.get(x, 3) - 1) / 4
        )
    except:
        features['avg_rating_norm'] = 0.5
    
    # Set movie_id as index for easier access
    features.set_index('movie_id', inplace=True)
    
    # Fill any NaN values with 0
    features = features.fillna(0)
    
    return features

def compute_movie_similarity(features_df):
    """
    Pre-compute cosine similarity between all movies
    Returns: similarity matrix (movies x movies)
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    feature_matrix = features_df.values
    similarity = cosine_similarity(feature_matrix)
    
    similarity_df = pd.DataFrame(
        similarity,
        index=features_df.index,
        columns=features_df.index
    )
    
    return similarity_df

@st.cache_data
def load_movie_features(_movies, _ratings):
    """
    Load and cache movie features and similarity matrix
    """
    features = create_movie_features(_movies, _ratings)
    similarity = compute_movie_similarity(features)
    return features, similarity

# ============================================================================
# CONTENT-BASED RECOMMENDER CLASS
# ============================================================================

class ContentBasedRecommender:
    """
    Recommends movies based on content similarity
    Works for NEW USERS with no rating history
    """
    
    def __init__(self, movies_df, features_df, similarity_matrix=None):
        self.movies = movies_df
        self.features = features_df
        
        if similarity_matrix is not None:
            self.similarity_matrix = similarity_matrix
        else:
            self.similarity_matrix = compute_movie_similarity(features_df)
    
    def create_user_profile(self, selected_genres=None, rated_movies=None):
        """
        Create a user preference vector from their inputs
        """
        user_vector = np.zeros(len(self.features.columns))
        
        if selected_genres:
            for genre in selected_genres:
                if genre in self.features.columns:
                    idx = list(self.features.columns).index(genre)
                    user_vector[idx] = 1.0
        
        if rated_movies:
            liked_features = []
            for movie_id, rating in rated_movies.items():
                if rating >= 3 and movie_id in self.features.index:
                    movie_vector = self.features.loc[movie_id].values
                    weight = (rating - 1) / 4
                    liked_features.append(movie_vector * weight)
            
            if liked_features:
                avg_liked = np.mean(liked_features, axis=0)
                if np.sum(user_vector) > 0:
                    user_vector = 0.4 * user_vector + 0.6 * avg_liked
                else:
                    user_vector = avg_liked
        
        norm = np.linalg.norm(user_vector)
        if norm > 0:
            user_vector = user_vector / norm
        
        return user_vector
    
    def recommend(self, user_vector, n_recommendations=10, exclude_movies=[]):
        """
        Recommend movies similar to user's preference vector
        """
        similarities = []
        
        for movie_id in self.features.index:
            if movie_id in exclude_movies:
                continue
                
            movie_vector = self.features.loc[movie_id].values
            similarity = np.dot(user_vector, movie_vector) / (
                np.linalg.norm(user_vector) * np.linalg.norm(movie_vector) + 1e-10
            )
            
            similarities.append((movie_id, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for movie_id, similarity in similarities[:n_recommendations]:
            movie_info = self.movies[self.movies['movie_id'] == movie_id]
            if not movie_info.empty:
                title = movie_info.iloc[0]['title']
                predicted_rating = ((similarity + 1) / 2) * 4 + 1
                
                recommendations.append({
                    'movie_id': movie_id,
                    'title': title,
                    'similarity_score': similarity,
                    'predicted_rating': min(5.0, max(1.0, predicted_rating))
                })
        
        return recommendations
    
    def find_similar_movies(self, movie_id, n_similar=5):
        """
        Find movies similar to a specific movie
        """
        if movie_id not in self.similarity_matrix.index:
            return []
        
        similar = self.similarity_matrix[movie_id].sort_values(ascending=False)[1:n_similar+1]
        
        similar_movies = []
        for similar_id, similarity in similar.items():
            movie_info = self.movies[self.movies['movie_id'] == similar_id]
            if not movie_info.empty:
                similar_movies.append({
                    'movie_id': similar_id,
                    'title': movie_info.iloc[0]['title'],
                    'similarity': similarity
                })
        
        return similar_movies

@st.cache_resource
def init_content_recommender(_movies, _features, _similarity):
    """
    Initialize and cache the content-based recommender
    """
    return ContentBasedRecommender(_movies, _features, _similarity)

# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data
def load_data():
    """Load and cache the movie data"""
    movies = pd.read_csv('../data/ml-100k/u.item', sep='|', encoding='latin-1',
                        names=['movie_id', 'title', 'release_date', 'video_release_date',
                               'imdb_url', 'unknown', 'Action', 'Adventure', 'Animation',
                               'Children', 'Comedy', 'Crime', 'Documentary', 'Drama',
                               'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
                               'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'])
    
    ratings = pd.read_csv('../data/ml-100k/u.data', sep='\t',
                         names=['user_id', 'movie_id', 'rating', 'timestamp'])
    
    user_item_matrix = ratings.pivot_table(
        index='user_id',
        columns='movie_id',
        values='rating',
        fill_value=0
    )
    
    return movies, ratings, user_item_matrix

# Load data
movies, ratings, user_item_matrix = load_data()

# Load movie features and initialize content recommender
movie_features, movie_similarity = load_movie_features(movies, ratings)
content_recommender = init_content_recommender(movies, movie_features, movie_similarity)

# ============================================================================
# UI - TITLE & SIDEBAR
# ============================================================================

st.title("🎬 Movie Recommendation System")
st.markdown("""
**Choose your experience:** 
- **Existing Users**: Get recommendations based on your rating history
- **New Users**: Tell us what you like for personalized suggestions
""")

with st.sidebar:
    st.header("⚙️ Controls")
    
    # Show current user status (NEW)
    st.sidebar.markdown("### 👤 User Status")
    if st.session_state.current_user:
        user_id = st.session_state.current_user
        if user_id in st.session_state.users_database:
            user_data = st.session_state.users_database[user_id]
            st.sidebar.success(f"Logged in as User #{user_id}")
            st.sidebar.write(f"**Genres:** {len(user_data['genres'])}")
            st.sidebar.write(f"**Ratings:** {len(user_data['ratings'])}")
            
            if st.sidebar.button("🔄 Refresh Profile", key="refresh_profile"):
                st.info("Profile refreshed! Your data is saved.")
        else:
            st.sidebar.info("Not logged in")
    else:
        st.sidebar.info("Not logged in")
        st.sidebar.caption("Create a profile to save your preferences")
    
    st.sidebar.markdown("---")
    
    # User type selection
    user_type = st.radio(
        "I am a:",
        ["👤 Existing User (1-943)", "👋 New User (No rating history)"],
        index=0
    )
    
    if user_type == "👤 Existing User (1-943)":
        user_id = st.selectbox(
            "Select User ID",
            options=list(range(1, 944)),
            index=0,
            help="Choose a user ID (1-943) to get recommendations"
        )
        
        algorithm = st.radio(
            "Recommendation Algorithm",
            ["User-User Collaborative Filtering", "Item-Item Collaborative Filtering", "Hybrid (Popularity + CF)"],
            index=0
        )
        
        num_recs = st.slider(
            "Number of Recommendations",
            min_value=5,
            max_value=20,
            value=10,
            key="existing_user_slider"
        )
    else:
        user_id = None
        algorithm = None
        num_recs = st.slider(
            "Number of Recommendations",
            min_value=5,
            max_value=20,
            value=10,
            key="new_user_slider"
        )
    
    st.markdown("---")
    st.markdown("### 📊 Dataset Info")
    st.write(f"**Users:** {user_item_matrix.shape[0]}")
    st.write(f"**Movies:** {user_item_matrix.shape[1]}")
    st.write(f"**Ratings:** {len(ratings):,}")
    
    # Show total registered users (NEW)
    total_users = len(st.session_state.users_database)
    st.write(f"**Registered Users:** {total_users}")

# ============================================================================
# COLLABORATIVE FILTERING FUNCTIONS (Existing Users)
# ============================================================================

def get_user_similarity():
    cache_file = "../cache/user_similarity.pkl"
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    
    similarity = cosine_similarity(user_item_matrix)
    similarity_df = pd.DataFrame(
        similarity,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )
    
    os.makedirs("../cache", exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(similarity_df, f)
    
    return similarity_df

def user_user_recommend(user_id, n_similar=50, n_recommend=10):
    similarity_df = get_user_similarity()
    user_similarities = similarity_df[user_id].sort_values(ascending=False)[1:n_similar+1]
    user_ratings = user_item_matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index
    
    if len(unrated_movies) == 0:
        return []
    
    predictions = []
    for movie_id in unrated_movies[:n_recommend*3]:
        similar_users_ratings = user_item_matrix.loc[user_similarities.index, movie_id]
        rated_users = similar_users_ratings[similar_users_ratings > 0]
        
        if len(rated_users) > 0:
            sim_scores = user_similarities.loc[rated_users.index]
            predicted_rating = np.dot(rated_users.values, sim_scores.values) / sim_scores.sum()
            predictions.append((movie_id, predicted_rating))
    
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:n_recommend]

def item_item_recommend(user_id, n_recommend=10):
    user_ratings = user_item_matrix.loc[user_id]
    rated_movies = user_ratings[user_ratings > 0].index
    
    if len(rated_movies) == 0:
        return []
    
    movie_similarity = cosine_similarity(user_item_matrix.T)
    movie_similarity_df = pd.DataFrame(
        movie_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )
    
    unrated_movies = user_ratings[user_ratings == 0].index
    predictions = []
    
    for movie_id in unrated_movies[:n_recommend*3]:
        similar_movies = movie_similarity_df[movie_id].sort_values(ascending=False)[:20]
        similar_rated = similar_movies[similar_movies.index.isin(rated_movies)]
        
        if len(similar_rated) > 0:
            predicted_rating = user_ratings.loc[similar_rated.index].mean()
            predictions.append((movie_id, predicted_rating))
    
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:n_recommend]

def hybrid_recommend(user_id, n_recommend=10):
    user_cf_recs = user_user_recommend(user_id, n_recommend=n_recommend)
    
    if len(user_cf_recs) >= n_recommend:
        return user_cf_recs
    
    movie_popularity = (user_item_matrix > 0).sum()
    popular_movies = movie_popularity.sort_values(ascending=False).index
    
    user_ratings = user_item_matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index
    
    additional_recs = []
    for movie_id in popular_movies:
        if movie_id in unrated_movies and movie_id not in [r[0] for r in user_cf_recs]:
            popularity_score = movie_popularity[movie_id] / user_item_matrix.shape[0]
            additional_recs.append((movie_id, popularity_score))
        if len(user_cf_recs) + len(additional_recs) >= n_recommend:
            break
    
    all_recs = user_cf_recs + additional_recs
    all_recs.sort(key=lambda x: x[1], reverse=True)
    return all_recs[:n_recommend]

# ============================================================================
# MAIN CONTENT AREA
# ============================================================================

if user_type == "👤 Existing User (1-943)":
    # EXISTING USER INTERFACE
    st.header(f"🎯 Recommendations for User {user_id}")
    
    with st.spinner("Generating recommendations..."):
        if algorithm == "User-User Collaborative Filtering":
            recommendations = user_user_recommend(user_id, n_recommend=num_recs)
        elif algorithm == "Item-Item Collaborative Filtering":
            recommendations = item_item_recommend(user_id, n_recommend=num_recs)
        else:
            recommendations = hybrid_recommend(user_id, n_recommend=num_recs)
    
    if recommendations:
        cols = st.columns(2)
        for idx, (movie_id, score) in enumerate(recommendations):
            with cols[idx % 2]:
                movie_info = movies[movies['movie_id'] == movie_id]
                if not movie_info.empty:
                    title = movie_info.iloc[0]['title']
                    
                    genres = []
                    genre_cols = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 
                                 'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
                                 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
                                 'Thriller', 'War', 'Western']
                    for genre in genre_cols:
                        if movie_info.iloc[0][genre] == 1:
                            genres.append(genre)
                    
                    poster_url = get_movie_poster(title)
                    
                    with st.container():
                        if poster_url:
                            col1, col2 = st.columns([1, 2])
                            with col1:
                                st.image(poster_url, width=100)
                            with col2:
                                st.markdown(f"**{title}**")
                                st.markdown(f"Predicted: **{score:.1f}** ⭐")
                                if genres:
                                    st.caption(f"Genres: {', '.join(genres[:2])}")
                        else:
                            st.markdown(f"### {title}")
                            st.markdown(f"**Predicted Rating:** {score:.2f} ⭐")
                            st.markdown(f"**Genres:** {', '.join(genres[:3])}")
                        st.markdown("---")
                else:
                    st.write(f"Movie ID {movie_id} (Score: {score:.2f})")
    else:
        st.warning("No recommendations available. This user may have rated all movies.")
    
    # User stats
    st.subheader("📊 Your Stats")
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
        
        st.subheader("Your Top Rated Movies")
        top_rated = rated_movies.sort_values(ascending=False).head(10)
        
        for movie_id, rating in top_rated.items():
            movie_info = movies[movies['movie_id'] == movie_id]
            if not movie_info.empty:
                title = movie_info.iloc[0]['title']
                st.write(f"**{title}** - {rating} ⭐")
    else:
        st.info("This user hasn't rated any movies yet.")

else:
    # NEW USER INTERFACE
    st.header("👋 Welcome! Let's find movies you'll love")
    st.markdown("""
    **No rating history? No problem!** 
    Tell us what you like, and we'll find movies you'll love.
    """)
    
    # Step 1: Genre Selection
    st.subheader("Step 1: What genres do you enjoy?")
    
    all_genres = ['Action', 'Adventure', 'Animation', 'Children', 'Comedy', 
                  'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
                  'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
                  'Thriller', 'War', 'Western']
    
    selected_genres = st.multiselect(
        "Select at least 1 genre (more = better recommendations):",
        all_genres,
        default=['Action', 'Adventure', 'Sci-Fi'],
        max_selections=5
    )
    
    # Step 2: Rate Sample Movies (Optional)
    st.subheader("Step 2: Rate some movies you've seen (optional)")
    st.markdown("*This helps us understand your taste better*")
    
    # Show some popular movies for rating
    popular_movie_ids = movie_features['popularity'].sort_values(ascending=False).head(8).index
    sample_movies = movies[movies['movie_id'].isin(popular_movie_ids)]
    
    ratings_dict = {}
    for idx, movie in sample_movies.iterrows():
        col1, col2, col3 = st.columns([3, 1, 1])
        with col1:
            st.write(f"**{movie['title']}**")
        with col2:
            poster_url = get_movie_poster(movie['title'])
            if poster_url:
                st.image(poster_url, width=60)
        with col3:
            rating = st.select_slider(
                "Rate",
                options=["Haven't seen", "1", "2", "3", "4", "5"],
                value="Haven't seen",
                label_visibility="collapsed",
                key=f"rating_{movie['movie_id']}"
            )
            if rating != "Haven't seen":
                ratings_dict[movie['movie_id']] = int(rating)
    
    # Step 3: Get Recommendations Button (UPDATED)
    if st.button("🎬 Get My Personalized Recommendations", type="primary", key="new_user_button"):
        if len(selected_genres) >= 1:
            with st.spinner("🎯 Creating your profile and analyzing preferences..."):
                # STEP 1: Create user in our system (NEW)
                user_id, user_data = create_or_get_user(
                    selected_genres=selected_genres,
                    movie_ratings=ratings_dict
                )
                
                # STEP 2: Show welcome message (NEW)
                st.success(f"""
                ✅ **Welcome to the system, User #{user_id}!**
                
                Your profile has been created with:
                - **{len(selected_genres)} genres** selected
                - **{len(ratings_dict)} movies** rated
                - Profile saved for future visits
                """)
                
                # STEP 3: Create user profile vector
                user_vector = content_recommender.create_user_profile(
                    selected_genres=selected_genres,
                    rated_movies=ratings_dict
                )
                
                # Store the vector for future use (NEW)
                st.session_state.users_database[user_id]['preference_vector'] = user_vector
                
                # STEP 4: Get recommendations
                recommendations = content_recommender.recommend(
                    user_vector,
                    n_recommendations=num_recs,
                    exclude_movies=list(ratings_dict.keys())
                )
                
                # Update user stats (NEW)
                st.session_state.users_database[user_id]['recommendations_received'] = len(recommendations)
                st.session_state.users_database[user_id]['last_active'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                
                # Display results
                if recommendations:
                    st.success(f"✅ Found {len(recommendations)} movies perfect for you!")
                    st.markdown("---")
                    
                    # Show recommendations
                    for i, rec in enumerate(recommendations, 1):
                        with st.container():
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                poster_url = get_movie_poster(rec['title'])
                                if poster_url:
                                    st.image(poster_url, width=100)
                                else:
                                    st.write("🎬")
                            with col2:
                                st.markdown(f"**{i}. {rec['title']}**")
                                
                                # Show match percentage
                                match_percent = max(0, rec['similarity_score'] * 100)
                                st.progress(match_percent / 100, text=f"Match: {match_percent:.0f}%")
                                
                                # Show predicted rating with stars
                                stars = "⭐" * int(round(rec['predicted_rating']))
                                st.markdown(f"Predicted rating: **{rec['predicted_rating']:.1f}** {stars}")
                                
                                # Show similar movies feature (optional)
                                if i <= 3:
                                    similar = content_recommender.find_similar_movies(rec['movie_id'], n_similar=2)
                                    if similar:
                                        similar_titles = [s['title'][:20] + "..." for s in similar]
                                        st.caption(f"Similar to: {', '.join(similar_titles)}")
                            
                            st.markdown("---")
                    
                    # ADD USER DASHBOARD AFTER RECOMMENDATIONS (NEW)
                    st.markdown("---")
                    show_user_dashboard(user_id)
                    
                    # Add simulation of returning user (NEW)
                    st.markdown("---")
                    if st.button("🔁 Simulate: Come back tomorrow with saved profile", key="simulate_return"):
                        st.info("""
                        In a real system:
                        1. Your profile would be saved in our database
                        2. Tomorrow, you'd log in and see "Welcome back!"
                        3. We'd show you new recommendations based on your evolving taste
                        4. You could rate more movies to improve suggestions
                        """)
                        
                        # Simulate returning user
                        st.session_state.users_database[user_id]['sessions'] += 1
                        st.success(f"Welcome back, User #{user_id}! Your profile has {len(st.session_state.users_database[user_id]['ratings'])} ratings.")
                else:
                    st.warning("Couldn't generate recommendations. Try selecting more genres or rating more movies.")
        else:
            st.error("Please select at least one genre to get started!")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center'>"
    "🎬 Movie Recommender System • Built with Streamlit • "
    "<a href='https://github.com/AbsraGetahun/movie-recommender-system' target='_blank'>GitHub Repository</a>"
    "</div>",
    unsafe_allow_html=True
)

# Add timestamp (NEW)
st.caption(f"Last updated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")