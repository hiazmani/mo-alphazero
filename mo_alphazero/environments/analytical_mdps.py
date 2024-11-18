import gymnasium as gym
import numpy as np
from gymnasium import spaces

from typing import Optional


class MDP(gym.Env):
    """An MDP with a given transition and reward function."""

    metadata = {"render_modes": None}

    def __init__(
            self,
            transition: np.ndarray = None,
            reward: np.ndarray = None,
            start_distribution: np.ndarray = None,
            terminal_states: np.ndarray = None,
            max_step: Optional[int] = None,
    ):
        if not all([transition, reward]):
            raise ValueError("Transition and reward functions must be provided.")

        if all([terminal_states, max_step]):
            raise ValueError("Either terminal states or a maximum number of steps must be provided.")

        self.transition = transition
        self.reward = reward

        self.num_states = transition.shape[0]
        self.num_actions = transition.shape[1]
        self.num_objectives = reward.shape[1]
        self.start_distribution = start_distribution
        if start_distribution is None:
            self.start_distribution = np.zeros(self.num_states)
            self.start_distribution[0] = 1.0
        self.terminal_states = terminal_states
        if terminal_states is None:
            self.terminal_states = []
        self.max_step = max_step

        self.observation_space = spaces.Discrete(self.num_states)
        self.action_space = spaces.Discrete(self.num_actions)
        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_objectives,), dtype=np.float32)

        self._state = None

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed)

        self._state = np.random.choice(self.num_states, p=self.start_distribution)
        self._timestep = 0

        return self._state, {}

    def step(self, action):
        next_state = np.random.choice(self.num_states, p=self.transition[self._state, action])
        rewards = self.reward[self._state, action]

        self._state = next_state
        self._timestep += 1

        return self._state, rewards, self._state in self.terminal_states, self._timestep == self.max_step, {}


class NormalMDP(gym.Env):
    """An MDP with a given transition function and a reward function that samples a reward from a state-action dependent
    normal distribution."""

    metadata = {"render_modes": None}

    def __init__(
            self,
            transition: np.ndarray = None,
            reward_mean: np.ndarray = None,
            reward_cov: np.ndarray = None,
            start_distribution: np.ndarray = None,
            terminal_states: np.ndarray = None,
            max_step: Optional[int] = None,
    ):
        if not all([transition, reward_mean, reward_cov]):
            raise ValueError("Transition and reward functions must be provided.")

        if all([terminal_states, max_step]):
            raise ValueError("Either terminal states or a maximum number of steps must be provided.")

        self.transition = transition
        self.reward_mean = reward_mean
        self.reward_cov = reward_cov

        self.num_states = transition.shape[0]
        self.num_actions = transition.shape[1]
        self.num_objectives = reward_mean.shape[-1]
        self.start_distribution = start_distribution
        if start_distribution is None:
            self.start_distribution = np.zeros(self.num_states)
            self.start_distribution[0] = 1.0
        self.terminal_states = terminal_states
        if terminal_states is None:
            self.terminal_states = []
        self.max_step = max_step

        self.observation_space = spaces.Discrete(self.num_states)
        self.action_space = spaces.Discrete(self.num_actions)
        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_objectives,), dtype=np.float32)

        self._state = None

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed)

        self._state = np.random.choice(self.num_states, p=self.start_distribution)
        self._timestep = 0

        return self._state, {}

    def step(self, action):
        next_state = np.random.choice(self.num_states, p=self.transition[self._state, action])
        mean = self.reward_mean[self._state, action]
        cov = self.reward_cov[self._state, action]
        rewards = np.random.multivariate_normal(mean, cov)

        self._state = next_state
        self._timestep += 1

        return self._state, rewards, self._state in self.terminal_states, self._timestep == self.max_step, {}


class CategoricalMDP(gym.Env):
    """An MDP with a given transition function and a reward function that samples a reward from a state-action dependent
    categorical distribution."""

    metadata = {"render_modes": None}

    def __init__(
            self,
            transition: np.ndarray = None,
            reward_distributions: np.ndarray = None,
            reward_vectors: np.ndarray = None,
            start_distribution: np.ndarray = None,
            terminal_states: np.ndarray = None,
            max_step: Optional[int] = None,
    ):
        if not all([transition, reward_distributions, reward_vectors]):
            raise ValueError("Transition and reward functions must be provided.")

        if all([terminal_states, max_step]):
            raise ValueError("Either terminal states or a maximum number of steps must be provided.")

        if np.sum(reward_distributions, axis=-1) != 1:
            raise ValueError("Reward functions must be valid probability distributions.")

        self.transition = transition
        self.reward_distributions = reward_distributions
        self.reward_vectors = reward_vectors

        self.num_states = transition.shape[0]
        self.num_actions = transition.shape[1]
        self.num_objectives = reward_vectors.shape[-1]
        self.num_choices = reward_vectors.shape[-2]
        self.start_distribution = start_distribution
        if start_distribution is None:
            self.start_distribution = np.zeros(self.num_states)
            self.start_distribution[0] = 1.0
        self.terminal_states = terminal_states
        if terminal_states is None:
            self.terminal_states = []
        self.max_step = max_step

        self.observation_space = spaces.Discrete(self.num_states)
        self.action_space = spaces.Discrete(self.num_actions)
        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_objectives,), dtype=np.float32)

        self._state = None

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed)

        self._state = np.random.choice(self.num_states, p=self.start_distribution)
        self._timestep = 0

        return self._state, {}

    def step(self, action):
        next_state = np.random.choice(self.num_states, p=self.transition[self._state, action])
        reward_idx = np.random.choice(self.num_choices, p=self.reward_distributions[self._state, action])
        rewards = self.reward_vectors[self._state, action, reward_idx]

        self._state = next_state
        self._timestep += 1

        return self._state, rewards, self._state in self.terminal_states, self._timestep == self.max_step, {}


class ChoiceMDP(gym.Env):
    """An MDP with d objectives and n levels. At every step, the agent chooses an objective and receives a reward of 1
    on the chosen objective and 0 on all other objectives.

    Note:
        The total reward is distributed as a
    """

    metadata = {"render_modes": None}

    def __init__(
            self,
            num_objectives: int = 2,
            depth: int = 10,
            action_reward: float = 1.0,
            not_action_reward: float = 0.0,
            average_over_depth: bool = True,
    ):
        self.action_space = spaces.Discrete(num_objectives)
        self.observation_space = spaces.Discrete(depth)
        self.reward_space = spaces.Box(low=0., high=1., shape=(num_objectives,), dtype=np.float32)
        self.num_objectives = num_objectives
        self.depth = depth
        self.action_reward = action_reward
        self.not_action_reward = not_action_reward
        self.average_over_depth = average_over_depth

        self._timestep = 0
        self._state = 0

    def reset(self, seed=None, **kwargs):
        super().reset(seed=seed)

        self._state = 0
        self._timestep = 0

        return self._state, {}

    def step(self, action):
        rewards = np.full(self.num_objectives, self.not_action_reward)
        rewards[action] = self.action_reward
        if self.average_over_depth:
            rewards /= self.depth

        self._state += 1
        self._timestep += 1

        return self._state, rewards, self._state == self.depth, False, {}
