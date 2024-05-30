import numpy as np

from typing import Optional
from omegaconf import DictConfig

from mo_alphazero.agents.agent import Agent
from mo_alphazero.agents.transfer_agent import TransferAgent
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utils.custom_types import State, Vector, PolicyOutput
from mo_alphazero.trees.tree import Node
from mo_alphazero.utils.functions import softmax


class ImprovementPotentialTransferAgent(TransferAgent):
    def __init__(
            self,
            u_func: UtilityFunction,
            agent: Agent,
            buffer_config: DictConfig,
            planning_budget: int,
            start_improvement_threshold: float = 1.0,
            end_improvement_threshold: float = 0.0,
            improvement_decay: float = 0.999,
            seed: int = 42,
            buffer_dir: str = "replay_buffers",
            exp_id: Optional[str] = None,
    ):
        super().__init__(
            u_func=u_func,
            agent=agent,
            buffer_config=buffer_config,
            planning_budget=planning_budget,
            seed=seed,
            buffer_dir=buffer_dir,
            exp_id=exp_id,
        )

        self.start_improvement_threshold = start_improvement_threshold
        self.end_improvement_threshold = end_improvement_threshold
        self.improvement_decay = improvement_decay

        self.improvement_threshold = start_improvement_threshold
        self.transfer_type = "improvement_potential"
        self.last_policy_output = None

    def _improvement_potential(self, node: Node) -> float:
        """Compute the improvement potential of the current node."""
        policy = softmax(node.children_prior_logits)
        q_utilities = self.agent.calc_q_utilities(node)
        min_u = np.min(q_utilities)
        max_u = np.max(q_utilities)
        if max_u == min_u:
            return 1.
        policy_u = np.dot(policy, q_utilities)
        return (max_u - policy_u) / (max_u - min_u)

    def should_plan(self, state: State) -> bool:
        if self.agent.tree is None:  # If there was no planning yet.
            return True

        new_root = self.agent.tree.advance(self.last_policy_output.action, state)
        if not new_root or self._improvement_potential(new_root) < self.improvement_threshold:
            return False
        else:
            return True

    def transfer_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        """Only perform planning in nodes that offer sufficient improvement potential."""
        if self.should_plan(state):
            self.last_policy_output = self.agent.search_policy(state, accrued_reward)
        else:
            self.last_policy_output = self.agent.prior_policy(state, accrued_reward)
        self.improvement_threshold = max(self.improvement_threshold * self.improvement_decay,
                                         self.end_improvement_threshold)
        return self.last_policy_output
