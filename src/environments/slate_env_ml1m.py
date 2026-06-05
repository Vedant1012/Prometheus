# # src/environments/slate_env_ml1m.py

# import pandas as pd
# import numpy as np
# import random
# import joblib

# from src.environments.slate_env import UserState  # reuse existing state class


# class SlateRecSimEnvironmentML1M:
#     """
#     Slate-based simulation environment for MovieLens-1M.
#     Same API as SlateRecSimEnvironment, but different data paths.
#     """

#     def __init__(self, seed=None, max_steps=20):
#         print("Initializing the ML-1M Slate-Based Simulation Environment...")

#         if seed is not None:
#             random.seed(seed)
#             np.random.seed(seed)

#         # --- Load Data and Artifacts (ML-1M) ---
#         self.train_df = pd.read_csv("data_ml1m/processed/train_df.csv")
#         self.test_df = pd.read_csv("data_ml1m/processed/test_df.csv")
#         movies_df = pd.read_csv("data_ml1m/processed/movies.csv")

#         # Movie embeddings for ML-1M (already built)
#         self.movie_embeddings = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
#         self.embedding_dim = self.movie_embeddings[
#             next(iter(self.movie_embeddings))
#         ].shape[0]

#         # --- Filter for valid users (same logic as 25M) ---
#         test_user_likes_map = (
#             self.test_df[self.test_df["rating"] >= 4.0]
#             .groupby("userId")["movieId"]
#             .apply(set)
#             .to_dict()
#         )
#         test_user_set = set(test_user_likes_map.keys())
#         train_user_set = set(self.train_df["userId"].unique())
#         self.valid_user_ids = list(train_user_set.intersection(test_user_set))
#         self.test_user_likes = {
#             user_id: test_user_likes_map[user_id] for user_id in self.valid_user_ids
#         }

#         self.user_histories = self.train_df.groupby("userId")

#         self.max_steps = max_steps
#         self.current_user = None

#         print(f"ML-1M Env initialized with {len(self.valid_user_ids)} valid users.")

#     def reset(self):
#         """Resets the environment to a new random user and returns the initial state."""
#         user_id = random.choice(self.valid_user_ids)
#         self.current_user = UserState(user_id)

#         user_history = self.user_histories.get_group(user_id)
#         self.current_user.rating_count = len(user_history)
#         self.current_user.avg_rating = user_history["rating"].mean()
#         self.current_user.recent_history_ids = (
#             user_history.sort_values(by="timestamp")
#             .tail(5)["movieId"]
#             .tolist()
#         )
#         return self.current_user

#     def get_reward_and_done(self, recommendations):
#         """Calculates the slate-aware reward and determines if the episode is done."""
#         reward = 0.0
#         done = False

#         future_liked_movies = self.test_user_likes.get(
#             self.current_user.user_id, set()
#         )
#         if not recommendations or not future_liked_movies:
#             return 0.0, True

#         hits = len(set(recommendations) & future_liked_movies)
#         if hits > 0:
#             reward = float(hits)

#         self.current_user.session_length += 1
#         if self.current_user.session_length >= self.max_steps:
#             done = True

#         return reward, done

#     def step(self, action_slate):
#         """
#         Performs one step in the environment.
#         The action is a list of 10 recommended movie IDs.
#         """
#         if not isinstance(action_slate, list):
#             raise TypeError("Action must be a list of movie IDs.")

#         reward, done = self.get_reward_and_done(action_slate)
#         return self.current_user, reward, done



import pandas as pd
import numpy as np
import random
import joblib

from src.environments.slate_env import UserState


class SlateRecSimEnvironmentML1M:
    """
    Slate-based simulation environment for MovieLens-1M.
    Same API as SlateRecSimEnvironment, but different data paths.

    Design notes:
    - State is fixed within an episode (no intra-episode history update).
      This matches slate_env.py (25M) exactly — single-slate evaluation.
    - All 5 scalar state fields are explicitly initialized in reset() to
      match state_to_vector layout and avoid implicit zero reliance.
    - movies.csv is NOT loaded here — not needed by the environment.
      Load it in analysis scripts if genre features are required.
    """

    def __init__(self, seed=None, max_steps=20):
        print("Initializing the ML-1M Slate-Based Simulation Environment...")

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # --- Load Data ---
        self.train_df = pd.read_csv("data_ml1m/processed/train_df.csv")
        self.test_df  = pd.read_csv("data_ml1m/processed/test_df.csv")

        # --- Movie embeddings ---
        self.movie_embeddings = joblib.load("artifacts/ml1m_movie_embeddings.pkl")
        self.embedding_dim = self.movie_embeddings[
            next(iter(self.movie_embeddings))
        ].shape[0]

        # --- Valid user cohort (same logic as 25M env) ---
        test_user_likes_map = (
            self.test_df[self.test_df["rating"] >= 4.0]
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )
        test_user_set  = set(test_user_likes_map.keys())
        train_user_set = set(self.train_df["userId"].unique())

        self.valid_user_ids = list(train_user_set.intersection(test_user_set))
        self.test_user_likes = {
            uid: test_user_likes_map[uid] for uid in self.valid_user_ids
        }

        # Pre-group for fast lookup
        self.user_histories = self.train_df.groupby("userId")
        self._validate_user_histories()

        self.max_steps    = max_steps
        self.current_user = None

        print(f"ML-1M Env initialized with {len(self.valid_user_ids)} valid users.")

    # ──────────────────────────────────────────────────────────────────────
    # INTERNAL
    # ──────────────────────────────────────────────────────────────────────

    def _validate_user_histories(self):
        """
        Confirms every valid user has a training history group.
        Catches corrupt train_df rows before a 20k-episode training run fails.
        """
        missing = [
            uid for uid in self.valid_user_ids
            if uid not in self.user_histories.groups
        ]
        if missing:
            raise ValueError(
                f"{len(missing)} valid users have no training history: "
                f"{missing[:5]} ..."
            )

    # ──────────────────────────────────────────────────────────────────────
    # ENVIRONMENT API
    # ──────────────────────────────────────────────────────────────────────

    def reset(self):
        """
        Resets the environment to a new random user.
        All 5 scalar state fields explicitly initialized — no implicit zero
        reliance. Matches 25M env reset() semantics exactly for
        state_to_vector compatibility.
        """
        user_id = random.choice(self.valid_user_ids)
        self.current_user = UserState(user_id)

        user_history = self.user_histories.get_group(user_id)

        self.current_user.rating_count    = len(user_history)
        self.current_user.avg_rating      = float(user_history["rating"].mean())
        self.current_user.session_length  = 0
        self.current_user.time_since_last = 0.0
        self.current_user.genre_diversity = 0.0
        self.current_user.recent_history_ids = (
            user_history.sort_values("timestamp")
            .tail(5)["movieId"]
            .tolist()
        )

        return self.current_user

    def step(self, action_slate):
        """
        Performs one step in the environment.
        action_slate: list of 10 recommended movie IDs.
        Returns: (state, reward, done)
        """
        if not isinstance(action_slate, list):
            raise TypeError("Action must be a list of movie IDs.")

        reward, done = self._compute_reward_and_done(action_slate)
        return self.current_user, reward, done

    # ──────────────────────────────────────────────────────────────────────
    # REWARD (private — prevents accidental double-mutation from
    # analysis scripts calling the old public name directly)
    # ──────────────────────────────────────────────────────────────────────

    def _compute_reward_and_done(self, recommendations):
        """
        Computes hit reward and advances session length.
        State mutation happens ONLY here — single code path.
        """
        future_liked = self.test_user_likes.get(
            self.current_user.user_id, set()
        )

        if not recommendations or not future_liked:
            return 0.0, True

        hits   = len(set(recommendations) & future_liked)
        reward = float(hits) if hits > 0 else 0.0

        self.current_user.session_length += 1
        done = self.current_user.session_length >= self.max_steps

        return reward, done

    def get_reward_and_done(self, recommendations):
        """
        Backwards compatibility shim — kept for older training scripts.
        Do not use in new code. Calls _compute_reward_and_done internally.
        """
        return self._compute_reward_and_done(recommendations)
