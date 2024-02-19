import mo_gymnasium as mo_gym
from mo_alphazero.environments.one_hot_wrapper import OneHotObservations
from gymnasium.wrappers import TimeLimit


def default_timesteps(env_id):
    if env_id == 'deep-sea-treasure-concave-v0':
        max_episode_steps = 50
    elif env_id == 'mo-reacher-v4':
        max_episode_steps = 50
    elif env_id == 'minecart-v0':
        max_episode_steps = 1000
    else:
        raise NotImplementedError
    return max_episode_steps


def setup_env(env_id: str, gamma: float = 1.0):
    """Setup the environment."""
    env = mo_gym.make(env_id)
    if env_id == 'deep-sea-treasure-concave-v0':
        env = OneHotObservations(env)
    env = TimeLimit(env, max_episode_steps=default_timesteps(env_id))
    env = mo_gym.MORecordEpisodeStatistics(env, gamma=gamma)
    env.env_id = env_id
    return env, env.reward_space.shape[0]
