import numpy as np
import gymnasium as gym
import mo_gymnasium as mo_gym

import mo_alphazero.environments.stochastic_dst

from omegaconf import DictConfig
from gymnasium.wrappers import TimeLimit, FlattenObservation
from gymnasium.envs.registration import register
from momaland.utils.env import MOAECEnv

from mo_alphazero.environments.samegame_wrapper import SamegameWrapper
from mo_alphazero.environments.one_hot_wrapper import OneHotObservations
from mo_alphazero.environments.sticky_actions_wrapper import StickyActionsWrapper
from mo_alphazero.environments.uniform_distortion_wrapper import UniformDistortionWrapper
from mo_alphazero.environments.single_agent_wrapper import SingleAgentWrapper

register(
    id="deep-sea-treasure-stochastic-v0",
    entry_point="mo_alphazero.environments.stochastic_dst.stochastic_dst:StochasticDST",
    max_episode_steps=100,
)


def min_max_vec(config: DictConfig) -> tuple[np.ndarray, np.ndarray]:
    if config.env_id == 'deep-sea-treasure-concave-v0':
        min_vec = np.array([0, -1 * config.max_episode_steps])
        max_vec = np.array([124, -19])
    elif config.env_id == 'fishwood-v0':
        min_vec = np.array([0.0, 0.0])
        max_vec = np.array([1.0, 1.0]) * config.max_episode_steps
    elif config.env_id == 'minecart-v0':
        min_vec = np.array([0, 0, -1 * config.max_episode_steps])
        max_vec = np.array([1.5, 1.5, 0.])
    elif config.env_id == 'mo-reacher-v4':
        min_vec = np.array([-1, -1, -1, -1]) * config.max_episode_steps
        max_vec = np.array([1, 1, 1, 1]) * config.max_episode_steps
    elif config.env_id == 'mosame_game_v0':
        num_objectives = config.args.num_colors
        min_vec = np.full(num_objectives, -config.max_episode_steps)
        max_vec = np.full(num_objectives, config.max_episode_steps)
    else:
        raise NotImplementedError
    return min_vec, max_vec


def add_wrappers(env: gym.Env, config: DictConfig) -> gym.Env:
    if 'samegame' in config.wrappers:
        env = SamegameWrapper(env)
    if 'one_hot_observations' in config.wrappers:
        env = OneHotObservations(env)
    elif 'flatten_observations' in config.wrappers:
        env = FlattenObservation(env)
    if config.stochasticity.use_stochastic_wrapper:
        env_suffix = config.stochasticity.stochasticity_type
        if env_suffix == '-sticky_actions':
            env = StickyActionsWrapper(env, config.stochasticity.sticky_action_prob)
        elif env_suffix == 'uniform_distortion':
            env = UniformDistortionWrapper(env, config.stochasticity.probability)
        else:
            raise ValueError(f'Unknown stochasticity type: {config.stochasticity.stochasticity_type}')
    else:
        env_suffix = ''
    env = TimeLimit(env, max_episode_steps=config.max_episode_steps)
    env = mo_gym.wrappers.MORecordEpisodeStatistics(env, gamma=config.gamma)
    env.env_id = config.env_id + env_suffix
    return env


def make_mo_gymnasium_env(config: DictConfig) -> gym.Env:
    """Create the environment."""
    env_args = config.args or {}
    env = mo_gym.make(config.env_id, **env_args)
    env = add_wrappers(env, config)
    return env


def make_momaland_env(config: DictConfig) -> gym.Env:
    if config.env_id == 'mosame_game_v0':
        from momaland.envs.samegame import mosame_game_v0 as _env
    else:
        raise ValueError(f'Unknown environment: {config.env_id}')
    env_args = config.args or {}
    env = _env.raw_env(**env_args)
    env = SingleAgentWrapper(env)
    env = add_wrappers(env, config)
    return env


def make_env(config: DictConfig) -> tuple[gym.Env, int]:
    if config.framework == 'momaland':
        env = make_momaland_env(config)
    elif config.framework == 'mo-gymnasium':
        env = make_mo_gymnasium_env(config)
    else:
        raise ValueError(f'Unknown framework: {config.framework}')
    return env, env.rewards_shape[0]
