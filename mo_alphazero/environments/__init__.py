import numpy as np
import gymnasium as gym
import mo_gymnasium as mo_gym

from mo_alphazero.environments.one_hot_wrapper import OneHotObservations
from gymnasium.wrappers import TimeLimit
from typing import Optional


def default_timesteps(env_id: str) -> int:
    if env_id == 'deep-sea-treasure-concave-v0':
        max_episode_steps = 50
    elif env_id == 'fishwood-v0':
        max_episode_steps = 10
    elif env_id == 'mo-reacher-v4':
        max_episode_steps = 50
    elif env_id == 'minecart-v0':
        max_episode_steps = 1000
    else:
        raise NotImplementedError
    return max_episode_steps


def min_max_vec(env_id: str) -> tuple[np.ndarray, np.ndarray]:
    timesteps = default_timesteps(env_id)
    if env_id == 'deep-sea-treasure-concave-v0':
        min_vec = np.array([0, -1 * timesteps])
        max_vec = np.array([124, -19])
    elif env_id == 'fishwood-v0':
        min_vec = np.array([0.0, 0.0])
        max_vec = np.array([1.0 * timesteps, 1.0 * timesteps])
    elif env_id == 'minecart-v0':
        min_vec = np.array([0, 0, -1 * timesteps])
        max_vec = np.array([1.5, 1.5, 0.])
    elif env_id == 'mo-reacher-v4':
        min_vec = np.array([-1, -1, -1, -1]) * timesteps
        max_vec = np.array([1, 1, 1, 1]) * timesteps
    else:
        raise NotImplementedError
    return min_vec, max_vec


def setup_env(env_id: str, gamma: float = 1.0, env_args: Optional[dict] = None) -> tuple[gym.Env, int]:
    """Setup the environment."""
    env_args = env_args or {}
    env = mo_gym.make(env_id, **env_args)
    if env_id == 'deep-sea-treasure-concave-v0' or env_id == 'fishwood-v0':
        env = OneHotObservations(env)
    env = TimeLimit(env, max_episode_steps=default_timesteps(env_id))
    env = mo_gym.MORecordEpisodeStatistics(env, gamma=gamma)
    env.env_id = env_id
    return env, env.reward_space.shape[0]
