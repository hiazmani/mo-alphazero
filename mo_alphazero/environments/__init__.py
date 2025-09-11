import numpy as np
import gymnasium as gym
import mo_gymnasium as mo_gym

from omegaconf import DictConfig
from gymnasium.wrappers import TimeLimit
from momaland.utils.env import MOAECEnv
from momaland.utils.conversions import mo_aec_to_parallel_wrapper

from mo_alphazero.environments.samegame_wrapper import SamegameWrapper
from mo_alphazero.environments.item_gathering_wrapper import ItemGatheringWrapper
from mo_alphazero.environments.one_hot_wrapper import OneHotObservations
from mo_alphazero.environments.sticky_actions_wrapper import StickyActionsWrapper
from mo_alphazero.environments.uniform_distortion_wrapper import UniformDistortionWrapper
from mo_alphazero.environments.single_agent_wrapper import SingleAgentWrapper
from mo_alphazero.environments.central_single_wrapper import CentralisedSingleAgentEnv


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
    elif config.env_id == 'mo_item_gathering_v0':
        num_objectives = config.args.num_objectives
        min_vec = np.full(num_objectives, -config.max_episode_steps)
        max_vec = np.full(num_objectives, config.max_episode_steps)
    else:
        raise NotImplementedError
    return min_vec, max_vec


def add_wrappers(env: gym.Env, config: DictConfig) -> gym.Env:
    if 'samegame' in config.wrappers:
        env = SamegameWrapper(env)
    if 'item_gathering' in config.wrappers:
        env = ItemGatheringWrapper(env)
    if 'one_hot_observations' in config.wrappers:
        env = OneHotObservations(env)
    if config.stochasticity.use_stochastic_wrapper:
        env_suffix = config.stochasticity.stochasticity_type
        print(config.stochasticity)
        if env_suffix == 'sticky_actions':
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


def make_momaland_env(config: DictConfig):
    if config.env_id == 'mosame_game_v0':
        from momaland.envs.samegame import mosame_game_v0 as _env
        env_args = config.args or {}
        env = _env.raw_env(**env_args)

    elif config.env_id == 'mo_item_gathering_v0':
        from momaland.envs.item_gathering import moitem_gathering_v0 as _env
        from momaland.envs.item_gathering import map_utils
        env_args = config.args or {}
        if env_args == {}:
            raise ValueError('You must provide env_args for mo_item_gathering_v0')
        # Get the args without 'num_objectives'
        map = map_utils.generate_map(
            rows=env_args.rows,
            columns=env_args.columns,
            item_distribution=env_args.item_distribution,
            num_agents=env_args.num_agents,
            seed=env_args.seed
        )
        # Check if 'pickup_probabilities' is provided, if not, use default 
        env = _env.raw_env(
            initial_map=map,
            pickup_probabilities= env_args.get('pickup_probabilities', [1.0] * len(env_args.item_distribution)),
        )

    else:
        raise ValueError(f'Unknown environment: {config.env_id}')

    # choose single-agent interface
    wrappers = set(config.wrappers or [])
    if 'central_single' in wrappers:
        # ensure the environment is PARALLEL for centralisation
        if isinstance(env, MOAECEnv):
            env = mo_aec_to_parallel_wrapper(env)  # AEC -> Parallel

        # Expect num_agents >= 2 in config.args
        env = CentralisedSingleAgentEnv(
            env,                 # MOParallelEnv
            reward_type="team",
            use_central_state=True
        )
    else:
        # Expect exactly one agent in base env
        env = SingleAgentWrapper(env)

    # --- now apply your normal Gym wrappers (StickyAction, Distortion, etc.) ---
    env = add_wrappers(env, config)

    return env


def make_env(config: DictConfig) -> tuple[gym.Env | MOAECEnv, int]:
    if config.framework == 'momaland':
        env = make_momaland_env(config)
    elif config.framework == 'mo-gymnasium':
        env = make_mo_gymnasium_env(config)
    else:
        raise ValueError(f'Unknown framework: {config.framework}')
    return env, env.rewards_shape[0]
