import gymnasium as gym
import numpy as np

from copy import deepcopy
from typing import Optional
from omegaconf import DictConfig

from mo_alphazero.utils.custom_types import (
    State,
    Action,
    Vector,
    PolicyOutput
)
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.tree import Node
from mo_alphazero.agents.agent import Agent

"""
WARNING: This code relies critically on deepcopy to make an exact copy of the environment at its current state. However,
the gymnasium environments use EZPickle which directly conflicts with this purpose. To avoid this, remove the EZPickle 
inheritance.
"""


class MOAlphaZero(Agent):
    """A multi-objective AlphaZero agent that can be used with any of the critic implementations."""

    def __init__(
            self,
            env: gym.Env,
            num_objectives: int,
            gamma: float,
            u_func: UtilityFunction,
            network_config: DictConfig,
            buffer_config: DictConfig,
            num_episodes: int = 50,
            num_rollouts: int = 1000,
            q_transform: str = "identity",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            batch_size: int = 32,
            epochs: int = 2,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "mo_az",
            exp_id: Optional[str] = None,
    ):
        """Initialise the multi-objective AlphaZero agent."""
        super(MOAlphaZero, self).__init__(
            env=env,
            num_objectives=num_objectives,
            gamma=gamma,
            u_func=u_func,
            network_config=network_config,
            buffer_config=buffer_config,
            num_episodes=num_episodes,
            num_rollouts=num_rollouts,
            q_transform=q_transform,
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
            temp=temp,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            buffer_dir=buffer_dir,
            agent_type=agent_type,
            exp_id=exp_id,
        )

        # Initialise MOAlphaZero variables.
        self._select_action = self._puct_action_selection
        self.puct_coef = puct_coef

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(MOAlphaZero, self).config()
        return {
            **config,
            "puct_coef": self.puct_coef,
        }

    def _puct_action_selection(self, current_node: Node) -> Action:
        """Compute the action according to the PUCT action selection mechanism."""
        prior_probs = np.exp(current_node.children_prior_logits)
        prior_probs /= np.sum(prior_probs)
        visits = current_node.children_visits
        q_utilities = self.calc_q_utilities(current_node)
        values = q_utilities + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        return np.argmax(values)

    def search_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        """Perform AlphaZero type search to get the policy."""
        self._instantiate_tree_from_root(state, accrued_reward)

        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, action, next_state, reward, terminated, truncated, to_expand = self._select(current_node)
            if to_expand:
                current_node = self._expand(current_node, action, next_state, reward, terminated, truncated)
            self._backup(current_node)

        policy, value = self.tree.return_results()
        policy_out = PolicyOutput(
            action=self.np_generator.choice(self.num_actions, p=policy),
            policy=policy,
            value=value
        )
        return policy_out
