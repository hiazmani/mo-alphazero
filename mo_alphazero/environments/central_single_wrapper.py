"""Centralisation wrapper for multi-agent envs."""
from typing import Dict, Tuple, Any, Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    from momaland.utils.env import MOParallelEnv  # adjust path if needed
except Exception:
    MOParallelEnv = Any  # type: ignore

def _decode_joint_action(index: int, num_agents: int, base: int) -> np.ndarray:
    out = np.zeros(num_agents, dtype=np.int64)
    x = int(index)
    for i in range(num_agents - 1, -1, -1):
        out[i] = x % base
        x //= base
    return out

class CentralisedSingleAgentEnv(gym.Env):
    """
    Parallel multi-agent -> single-agent Gym env:
      - observation: Tuple(dummy_id, map)
      - action: Discrete(n_actions ** n_agents), decoded to per-agent actions
      - reward: sum (or mean) of per-agent vector rewards
    """
    metadata = {"render_modes": []}

    def __init__(self, parallel_env: MOParallelEnv, reward_type: str = "sum", use_central_state: bool = True):
        super().__init__()
        self.env = parallel_env
        assert hasattr(self.env, "possible_agents") and len(self.env.possible_agents) >= 2, \
            "CentralisedSingleAgentEnv expects a parallel env with >=2 agents."

        self.agents = list(self.env.possible_agents)
        self.n_agents = len(self.agents)

        # All agents share Discrete action space
        a0 = self.env.action_space(self.agents[0])
        assert isinstance(a0, spaces.Discrete), "Wrapper assumes Discrete action spaces."
        self.n_actions = int(a0.n)
        for ag in self.agents[1:]:
            ai = self.env.action_space(ag)
            assert isinstance(ai, spaces.Discrete) and int(ai.n) == self.n_actions

        # --- Build observation space as Tuple(dummy_id, map_box) ---
        # We borrow the per-agent observation structure from agent 0:
        obs0 = self.env.observation_space(self.agents[0])
        assert isinstance(obs0, spaces.Tuple) and len(obs0.spaces) >= 2, \
            "obs should be Tuple(agent_id, map_box)."

        map_box: spaces.Box = obs0.spaces[1]
        assert isinstance(map_box, spaces.Box), "Second element must be a Box."

        ms = tuple(map_box.shape)
        if len(ms) == 2:
            map2d_shape = ms                       # (H, W)
        elif len(ms) == 3 and ms[0] == 1:
            map2d_shape = (ms[1], ms[2])           # (1, H, W) -> (H, W)
        elif len(ms) == 1:
            # Flat vector; try to infer square map
            n = ms[0]
            h = int(np.sqrt(n))
            if h * h == n:
                map2d_shape = (h, h)
            else:
                raise AssertionError(
                    f"Cannot infer 2D shape from flat map length {n}; "
                    "please adjust CentralisedSingleAgentEnv to your map geometry."
                )
        else:
            raise AssertionError(f"Unsupported map shape {ms}; need 2D or (1,H,W).")

        self._map_shape = map2d_shape  # store (H, W)

        # Observation space we expose: Tuple(dummy_id, map_box_2d)
        self.observation_space = spaces.Tuple((
            spaces.Discrete(self.n_agents),
            spaces.Box(
                low=np.min(map_box.low),
                high=np.max(map_box.high),
                shape=self._map_shape,
                dtype=np.result_type(map_box.dtype, np.float32)
            )
        ))
        # Reward space: reuse env’s reward space (vector)
        self.reward_space = self.env.reward_space(self.agents[0])

        # Action space: single-agent Discrete(n^k)
        self.action_space = spaces.Discrete(self.n_actions ** self.n_agents)

        # Options
        self.use_central_state = bool(use_central_state and self.env.metadata.get("central_observation"))
        self._map_shape = map_box.shape  # (H, W)
        self._reward_type = reward_type if reward_type in ("team", "sum", "mean") else "sum"

        self._last_info: Dict[str, Any] = {}

    # -- helpers --
    def _make_tuple_obs_from_dict(self, obs_dict):
        """
        Return (dummy_id, map2d) where map2d has shape (H, W).
        If central state is available, reshape it to (H, W).
        Otherwise, take agent-0's map and reshape/squeeze if needed.
        """
        if self.use_central_state and hasattr(self.env, "state"):
            state = np.asarray(self.env.state(), dtype=np.float32)
            if state.ndim == 1:
                state = state.reshape(self._map_shape)
            elif state.ndim == 3 and state.shape[0] == 1:
                state = state.reshape(self._map_shape)
            elif state.shape != self._map_shape:
                state = state.reshape(self._map_shape)
            return (0, state)

        o0 = obs_dict[self.agents[0]]
        assert isinstance(o0, (tuple, list)) and len(o0) >= 2
        map_obs = np.asarray(o0[1], dtype=np.float32)

        # Force to 2D (H, W)
        if map_obs.ndim == 3 and map_obs.shape[0] == 1:
            map_obs = map_obs.reshape(self._map_shape)
        elif map_obs.ndim == 1:
            map_obs = map_obs.reshape(self._map_shape)
        elif map_obs.shape != self._map_shape:
            map_obs = map_obs.reshape(self._map_shape)

        return (0, map_obs)

    # -- gym API --
    def reset(self, seed: Optional[int] = None, **kwargs) -> Tuple[Tuple[int, np.ndarray], Dict[str, Any]]:
        obs_dict, info_dict = self.env.reset(seed=seed)
        tup = self._make_tuple_obs_from_dict(obs_dict)
        # take first agent's info as base
        base_info = {}
        try:
            base_info = dict(list(info_dict.values())[0])
        except Exception:
            pass
        base_info.update({"n_agents": self.n_agents})
        return tup, base_info

    def step(self, action: int):
        acts = _decode_joint_action(int(action), self.n_agents, self.n_actions)
        action_dict = {ag: int(acts[i]) for i, ag in enumerate(self.agents)}

        obs_dict, rew_dict, term_dict, trunc_dict, info_dict = self.env.step(action_dict)

        tup = self._make_tuple_obs_from_dict(obs_dict)

        rewards = np.stack(list(rew_dict.values()), axis=0)  # [n_agents, n_obj]
        if self._reward_type == "mean":
            joint = rewards.mean(axis=0)
        elif self._reward_type == "team":
            joint = rewards[0]
        else:
            joint = rewards.sum(axis=0)

        terminated = bool(np.any(list(term_dict.values())))
        truncated = bool(np.any(list(trunc_dict.values())))

        self._last_info = {
            "per_agent_rewards": rewards,
            "decoded_actions": acts,
            "n_agents": self.n_agents,
        }
        return tup, joint, terminated, truncated, self._last_info

