# project_prometheus/src/environments/slate_env.py

import pandas as pd
import numpy as np
import random
import joblib
from collections import defaultdict

class UserState:
    """A simple class to hold the state of a user at a given timestep."""
    def __init__(self, user_id):
        self.user_id = user_id
        self.session_length = 0
        self.rating_count = 0
        self.time_since_last = 0.0
        self.genre_diversity = 0.0
        self.avg_rating = 0.0
        self.recent_history_ids = []

class SlateRecSimEnvironment:
    """The simulation environment, adapted for slate-based actions."""

    def __init__(self, seed=None, max_steps=20):
        print("Initializing the Slate-Based Simulation Environment...")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- Load Data and Artifacts ---
        self.train_df = pd.read_csv('data/processed/train_df.csv')
        self.test_df = pd.read_csv('data/processed/test_df.csv')
        movies_df = pd.read_csv('data/raw/movie.csv')
        self.movie_embeddings = joblib.load('artifacts/movie_embeddings.pkl')
        self.embedding_dim = self.movie_embeddings[next(iter(self.movie_embeddings))].shape[0]
        
        # --- MODIFIED: Correctly filter for valid users ---
        # 1. Get users with liked items in the test set
        test_user_likes_map = self.test_df[self.test_df['rating'] >= 4.0].groupby('userId')['movieId'].apply(set).to_dict()
        test_user_set = set(test_user_likes_map.keys())
        
        # 2. Get all users who have a history in the training set
        train_user_set = set(self.train_df['userId'].unique())
        
        # 3. The valid users are the intersection of these two sets
        self.valid_user_ids = list(train_user_set.intersection(test_user_set))
        
        # 4. Now, create the test_user_likes map ONLY for these valid users
        self.test_user_likes = {user_id: test_user_likes_map[user_id] for user_id in self.valid_user_ids}
        # --- END MODIFICATION ---
        
        self.user_histories = self.train_df.groupby('userId')
        
        # --- Environment state variables ---
        self.max_steps = max_steps
        self.current_user = None

        print(f"Environment Initialized with {len(self.valid_user_ids)} valid users.")

    def reset(self):
        """Resets the environment to a new random user and returns the initial state."""
        user_id = random.choice(self.valid_user_ids)
        self.current_user = UserState(user_id)

        user_history = self.user_histories.get_group(user_id)
        self.current_user.rating_count = len(user_history)
        self.current_user.avg_rating = user_history['rating'].mean()
        self.current_user.recent_history_ids = user_history.sort_values(by='timestamp').tail(5)['movieId'].tolist()
        
        return self.current_user

    def get_reward_and_done(self, recommendations):
        """Calculates the slate-aware reward and determines if the episode is done."""
        reward = 0.0
        done = False

        future_liked_movies = self.test_user_likes.get(self.current_user.user_id, set())

        if not recommendations or not future_liked_movies:
            return 0.0, True

        # Slate-aware reward: sum of hits in the slate
        hits = len(set(recommendations) & future_liked_movies)
        if hits > 0:
            reward = float(hits)

        self.current_user.session_length += 1
        if self.current_user.session_length >= self.max_steps:
            done = True
        
        return reward, done

    def step(self, action_slate):
        """
        Performs one step in the environment.
        The action is now a list of 10 recommended movie IDs.
        """
        if not isinstance(action_slate, list):
            raise TypeError("Action must be a list of movie IDs.")

        reward, done = self.get_reward_and_done(action_slate)
        
        # NOTE: The state update logic for a user (e.g., avg_rating) would be more complex
        # in a real system. For our simulation, we assume the user's base state from
        # the training history does not change during the session.
        
        return self.current_user, reward, done