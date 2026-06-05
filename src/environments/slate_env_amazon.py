# src/environments/slate_env_amazon.py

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
        self.genre_diversity = 0.0   # For Amazon: embedding-space diversity of history
        self.avg_rating = 0.0
        self.recent_history_ids = []


class AmazonSlateRecSimEnvironment:
    """Simulation environment for Amazon CDs and Vinyl dataset."""

    def __init__(self, seed=None, max_steps=20):
        print("Initializing the Amazon Slate-Based Simulation Environment...")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- Load Data and Artifacts ---
        self.train_df = pd.read_csv('data/processed/amazon_train_df.csv')
        self.test_df  = pd.read_csv('data/processed/amazon_test_df.csv')
        self.item_embeddings = joblib.load('artifacts/amazon_item_embeddings.pkl')
        self.movie_embeddings = self.item_embeddings
        self.embedding_dim = next(iter(self.item_embeddings.values())).shape[0]  # 384

        # --- Filter for valid users (same logic as ML env) ---
        test_user_likes_map = (
            self.test_df[self.test_df['rating'] >= 4.0]
            .groupby('userId')['itemId']
            .apply(set)
            .to_dict()
        )
        test_user_set  = set(test_user_likes_map.keys())
        train_user_set = set(self.train_df['userId'].unique())

        self.valid_user_ids = list(train_user_set.intersection(test_user_set))
        self.test_user_likes = {
            uid: test_user_likes_map[uid] for uid in self.valid_user_ids
        }

        self.user_histories = self.train_df.groupby('userId')

        # --- Environment state variables ---
        self.max_steps   = max_steps
        self.current_user = None

        print(f"Environment Initialized with {len(self.valid_user_ids)} valid users.")

    def reset(self):
        """Resets the environment to a new random user and returns the initial state."""
        user_id = random.choice(self.valid_user_ids)
        self.current_user = UserState(user_id)

        user_history = self.user_histories.get_group(user_id)
        self.current_user.rating_count       = len(user_history)
        self.current_user.avg_rating         = user_history['rating'].mean()
        self.current_user.recent_history_ids = (
            user_history.sort_values(by='timestamp')
            .tail(5)['itemId']
            .tolist()
        )

        return self.current_user

    def get_reward_and_done(self, recommendations):
        """Calculates the slate-aware reward and determines if the episode is done."""
        reward = 0.0
        done   = False

        future_liked_items = self.test_user_likes.get(self.current_user.user_id, set())

        if not recommendations or not future_liked_items:
            return 0.0, True

        hits = len(set(recommendations) & future_liked_items)
        if hits > 0:
            reward = float(hits)

        self.current_user.session_length += 1
        if self.current_user.session_length >= self.max_steps:
            done = True

        return reward, done

    def step(self, action_slate):
        """
        Performs one step in the environment.
        The action is a list of 10 recommended item IDs (ASINs).
        """
        if not isinstance(action_slate, list):
            raise TypeError("Action must be a list of item IDs.")

        reward, done = self.get_reward_and_done(action_slate)
        return self.current_user, reward, done