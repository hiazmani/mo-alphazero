import gymnasium as gym
from pettingzoo.utils.wrappers.base_parallel import BaseParallelWrapper
from momaland.utils.env import MOAECEnv, MOParallelEnv
import momaland as mml
from typing import Any, Optional


class SingleAgentWrapper(BaseParallelWrapper, gym.Env):
    """
    A wrapper that converts a single-agent MOMALAND environment (which is a PettingZoo ParallelEnv)
    into a standard gymnasium.Env interface.
    """
    def __init__(self, env: MOAECEnv | MOParallelEnv):
        assert len(env.possible_agents) == 1, "SingleAgentWrapper only supports environments with a single agent."
        if isinstance(env, MOAECEnv):
            env = mml.utils.conversions.mo_aec_to_parallel_wrapper(env)

        # Initialize the PettingZoo BaseParallelWrapper first.
        # This correctly sets up self.env and properties like .possible_agents.
        BaseParallelWrapper.__init__(self, env)

        self.agent = self.env.possible_agents[0]
        # Now, define the standard gym.Env properties by pulling them from the
        # underlying multi-agent environment for our single agent.
        self.reward_space = self.reward_spaces[self.agent]
        self.observation_space = self.observation_spaces[self.agent]
        self.action_space = self.action_spaces[self.agent]
        self.env.unwrapped.reward_space = self.reward_space


    def step(self, action: int) -> tuple[Any, Any, bool, bool, dict]:
        action_dict = {self.agent: action}
        obs, rews, terminateds, truncateds, infos = self.env.step(action_dict)
        return obs[self.agent], rews[self.agent], terminateds[self.agent], truncateds[self.agent], infos[self.agent]

    def reset(self, seed: Optional[int] = None, **kwargs) -> tuple[Any, dict]:
        # Pass the seed to the underlying environment's reset method
        obs, info = self.env.reset(seed=seed, **kwargs)
        return obs[self.agent], info[self.agent]

