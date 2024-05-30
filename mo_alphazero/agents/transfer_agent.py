import torch
import uuid

from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import Dataset

from mo_alphazero.agents.agent import Agent
from mo_alphazero.experiments.checkpointer import Checkpointer
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utils.custom_types import State, Vector, PolicyOutput, TrainResults, RolloutResults
from mo_alphazero.utils.functions import calc_results


class TransferAgent:
    def __init__(
            self,
            u_func: UtilityFunction,
            agent: Agent,
            buffer_config: DictConfig,
            planning_budget: int,
            seed: int = 42,
            buffer_dir: str = "replay_buffers",
            exp_id: Optional[str] = None,
    ):
        self.u_func = u_func  # The new utility function to transfer the agent to.
        self.agent = agent
        self.buffer_config = buffer_config
        self.planning_budget = planning_budget  # The planning budget for the transfer.
        self.seed = seed
        self.buffer_dir = buffer_dir
        self.exp_id = exp_id if exp_id is not None else str(uuid.uuid4())

        self.teacher_u_func = self.agent.u_func
        self.agent.u_func = self.u_func  # The agent's utility function is now the new utility function.
        self.budget_used = 0  # The budget already used by the agent.
        self.transfer_type = "continuing"

        # Initialise the buffer.
        self.buffer = ReplayBuffer(
            exp_id=self.exp_id,
            num_objectives=self.agent.num_objectives,
            gamma=self.agent.gamma,
            keep_iters=buffer_config.keep_iters,
            real_frac=buffer_config.real_frac,
            real_frac_decay=buffer_config.real_frac_decay,
            buffer_dir=self.buffer_dir
        )

    def config(self):
        return self.agent.config()

    def transfer_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        """Transfer policy that continues to use the current policy."""
        return self.agent.search_policy(state, accrued_reward)

    def budgeted_transfer_policy(self, state: State, accrued_reward: Vector) -> PolicyOutput:
        """Budgeted transfer policy that switches to the prior policy after the budget is used."""
        if self.budget_used < self.planning_budget:
            self.budget_used += 1
            return self.transfer_policy(state, accrued_reward)
        else:
            return self.agent.prior_policy(state, accrued_reward)

    def train(self, model_checkpoint: int = 0) -> list[TrainResults]:
        dataset = self.buffer.load_tensor_dataset(model_checkpoint)
        return self.agent.train(dataset=dataset)

    def transfer(self, model_checkpoint: int = 0) -> RolloutResults:
        """Transfer the agent to the new utility function."""
        self.agent.model.eval()
        self.budget_used = 0
        total_returns = []

        with torch.no_grad():
            while self.budget_used < self.planning_budget:
                episode_transitions, total_return = self.agent.collect_episode(policy=self.budgeted_transfer_policy)
                self.agent.add_to_buffer(episode_transitions, total_return)
                total_returns.append(total_return)

        assert self.budget_used == self.planning_budget  # It should never become higher than the allocated budget.

        self.agent.buffer.save_to_tensor_dataset(model_checkpoint)
        self.agent.buffer.clear()
        results = calc_results(total_returns, self.u_func, model_checkpoint)
        return results
