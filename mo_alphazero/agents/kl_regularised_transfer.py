import numpy as np

from typing import Optional
from omegaconf import DictConfig
from scipy.special import logsumexp

from mo_alphazero.agents.agent import Agent
from mo_alphazero.agents.transfer_agent import TransferAgent
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utils.custom_types import Policy
from mo_alphazero.trees.tree import Node
from mo_alphazero.utils.functions import softmax


class KLRegularisedTransferAgent(TransferAgent):
    def __init__(
            self,
            u_func: UtilityFunction,
            agent: Agent,
            buffer_config: DictConfig,
            planning_budget: int,
            kl_beta: float = 10.0,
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

        self.kl_beta = kl_beta
        self.transfer_type = "kl_regularised"

        self.agent._node_policy = self._kl_regularised_policy_improvement

    def config(self):
        return {
            "kl_beta": self.kl_beta,
            **super().config()
        }

    def _kl_regularised_policy_improvement(self, node: Node) -> Policy:
        """Perform KL-regularised policy improvement."""
        prior_probs = softmax(node.children_prior_logits)
        q_values = self.agent.calc_q_utilities(node)
        soft_value = self.kl_beta * logsumexp(q_values / self.kl_beta, b=prior_probs)
        improved_policy = prior_probs * np.exp((q_values - soft_value) / self.kl_beta)
        return improved_policy
