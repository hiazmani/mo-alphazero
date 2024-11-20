import gymnasium as gym
import numpy as np
from gymnasium import spaces

from typing import Optional


class RFMDP(gym.Env):
    """A reward free MDP with a given transition function."""
    metadata = {"render_modes": None}

    def __init__(
            self,
            transition: np.ndarray = None,
            gamma: float = 1.0,
            start_distribution: np.ndarray = None,
            terminal_states: np.ndarray = None,
            max_step: Optional[int] = None,
            seed: Optional[int] = None,
    ):
        if transition is None:
            raise ValueError("Transition function must be provided.")

        if terminal_states is None and max_step is None:
            raise ValueError("Either terminal states or a maximum number of steps must be provided.")

        if gamma > 1 or gamma < 0:
            raise ValueError("Discount factor must be in the range [0, 1].")

        self.rng = np.random.default_rng(seed)

        self.transition = transition  # (num_states, num_actions, num_states)
        self.gamma = gamma

        self.reward_type = "free"
        self.num_states = transition.shape[0]
        self.num_actions = transition.shape[1]
        self.start_distribution = start_distribution
        if start_distribution is None:
            self.start_distribution = np.zeros(self.num_states)
            self.start_distribution[0] = 1.0
        self.terminal_states = terminal_states
        self.max_step = max_step
        if terminal_states is None and max_step is None:
            self.terminal_states = np.ndarray([self.num_states - 1])

        self.observation_space = spaces.Discrete(self.num_states)
        self.action_space = spaces.Discrete(self.num_actions)

        self._state = None
        self._timestep = 0

    def _get_reward(self, state: int, action: int, next_state: int) -> Optional[np.ndarray]:
        return None

    def reset(self, seed: Optional[int] = None, **kwargs) -> tuple[int, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._state = self.rng.choice(self.num_states, p=self.start_distribution)
        self._timestep = 0

        return self._state, {}

    def step(self, action: int) -> tuple[int, np.ndarray, bool, bool, dict]:
        next_state = self.rng.choice(self.num_states, p=self.transition[self._state, action])
        rewards = self._get_reward(self._state, action, next_state)

        self._state = next_state
        self._timestep += 1

        return self._state, rewards, self._state in self.terminal_states, self._timestep == self.max_step, {}

    def step_from_state(self, state: int, action: int) -> tuple[int, np.ndarray, bool, bool, dict]:
        self._state = state
        return self.step(action)


class MDP(RFMDP):
    """An MDP with a given transition and reward function."""

    def __init__(
            self,
            reward: np.ndarray = None,
            **kwargs
    ):
        super().__init__(**kwargs)

        if reward is None:
            raise ValueError("Reward function must be provided.")

        self.reward = reward  # (num_states, num_actions, num_states, num_objectives)

        self.reward_type = "deterministic"
        self.num_objectives = reward.shape[-1]
        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_objectives,), dtype=np.float32)

    def _get_reward(self, state: int, action: int, next_state: int) -> Optional[np.ndarray]:
        return self.reward[state, action, next_state]


class NormalMDP(RFMDP):
    """An MDP with a given transition function and a reward function that samples a reward from a state-action dependent
    normal distribution."""

    def __init__(
            self,
            reward_mean: np.ndarray = None,
            reward_cov: np.ndarray = None,
            **kwargs
    ):
        super().__init__(**kwargs)
        if reward_mean is None or reward_cov is None:
            raise ValueError("Reward function must be provided.")

        self.reward_mean = reward_mean
        self.reward_cov = reward_cov
        self.reward_type = "normal"
        self.num_objectives = reward_mean.shape[-1]
        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_objectives,), dtype=np.float32)

    def _get_reward(self, state: int, action: int, next_state: int) -> Optional[np.ndarray]:
        mean = self.reward_mean[self._state, action, next_state]
        cov = self.reward_cov[self._state, action, next_state]
        return self.rng.multivariate_normal(mean, cov)


class CategoricalMDP(RFMDP):
    """An MDP with a given transition function and a reward function that samples a reward from a state-action dependent
    categorical distribution."""

    def __init__(
            self,
            reward_distributions: np.ndarray = None,
            reward_vectors: np.ndarray = None,
            **kwargs
    ):
        super().__init__(**kwargs)
        if reward_distributions is None or reward_vectors is None:
            raise ValueError("Reward functions must be provided.")

        if not np.all(np.isclose(np.sum(reward_distributions, axis=-1), 1)):
            raise ValueError("Reward functions must be valid probability distributions.")

        self.reward_distributions = reward_distributions
        self.reward_vectors = reward_vectors
        self.reward_type = "categorical"
        self.num_objectives = reward_vectors.shape[-1]
        self.num_choices = reward_vectors.shape[-2]
        self.reward_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_objectives,), dtype=np.float32)

    def _get_reward(self, state: int, action: int, next_state: int) -> Optional[np.ndarray]:
        reward_idx = self.rng.choice(self.num_choices, p=self.reward_distributions[state, action, next_state])
        return self.reward_vectors[state, action, next_state, reward_idx]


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
