import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from typing import Any, Optional
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from mo_alphazero.utils.custom_types import State, Vector, Policy, ScalarTrainResults, Checkpoint, Episode
from mo_alphazero.agents.agent import Agent
from mo_alphazero.trees.scalar_node import ScalarNode
from mo_alphazero.networks import init_network


class ScalarAgent(Agent):
    """An agent that uses an extended network and predicts utilities directly."""

    def __init__(
            self,
            network_config: DictConfig,
            lr: float = 0.0001,
            l2_reg: float = 1e-4,
            grad_clip: float = None,
            v_coef: float = 0.5,
            rr_coef: float = 0.5,
            e_coef: float = 0.0,
            **kwargs: Any,
    ):
        super().__init__(**kwargs)

        self.network_config = network_config
        self.lr = lr
        self.l2_reg = l2_reg
        self.grad_clip = grad_clip
        self.v_coef = v_coef
        self.rr_coef = rr_coef
        self.e_coef = e_coef

        # Initialise the model and optimizer.
        self.model = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            config=network_config,
        )
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super().config()
        net_config = OmegaConf.to_container(self.network_config, resolve=True)
        return {
            **config,
            **net_config,
            "epochs": self.epochs,
            "lr": self.lr,
            "l2_reg": self.l2_reg,
            "grad_clip": self.grad_clip,
            "v_coef": self.v_coef,
            "rr_coef": self.rr_coef,
            "e_coef": self.e_coef,
        }

    def load_checkpoint(self, checkpoint_id: Optional[int] = None):
        if checkpoint_id is None or checkpoint_id == -1:
            chkpt = self.checkpointer.load_last_checkpoint()
        else:
            chkpt = self.checkpointer.load_checkpoint(checkpoint_id)

        if chkpt is None:
            return

        self.model.load_state_dict(chkpt.models["model"])
        self.optimiser.load_state_dict(chkpt.optimisers["optimiser"])

    def save_checkpoint(self):
        chkpt = Checkpoint(
            models={"model": self.model.state_dict()},
            optimisers={"optimiser": self.optimiser.state_dict()})
        self.checkpointer.save_checkpoint(chkpt)

    def scalar_values(self, values: torch.Tensor) -> torch.Tensor:
        return values

    def train(self, dataset: Optional[Dataset] = None) -> list[ScalarTrainResults]:
        """Train the model from a dataset of MCTS trajectories."""
        self.model.train()  # Set the model to training mode.
        self.model.to(self.device)  # Move the model to the device.
        if dataset is None:
            dataset = self.buffer.load_tensor_dataset(self.checkpointer.curr_chkpt)
        dataset = self._ranked_reward(dataset)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)

        train_results_lst = []

        for epoch in range(self.epochs):  # Do supervised learning epochs.
            num_batches = len(dataloader)
            log_dict = {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "ranked_reward_loss": 0.0,
                "entropy_loss": 0.0,
                "grad_norm": 0.0
            }

            for states, accrued_rewards, policies, values, ranked_utilities in dataloader:
                # Load data on the device.
                states = states.to(self.device)
                accrued_rewards = accrued_rewards.to(self.device)
                policies = policies.to(self.device)
                values = values.to(self.device)
                ranked_utilities = ranked_utilities.to(self.device)

                # Compute the loss.
                pred_logits, pred_values, pred_rr = self.model(states, accrued_rewards, calc_value=True, calc_rr=True)
                pred_log_policies = F.log_softmax(pred_logits, dim=1)
                pred_policies = torch.exp(pred_log_policies)
                policy_loss = self._policy_loss(policies, pred_policies, pred_log_policies)
                value_loss = F.mse_loss(pred_values, values)
                rr_loss = F.mse_loss(pred_rr, ranked_utilities)
                entropy_loss = torch.mean(torch.sum(pred_policies * pred_log_policies, dim=1))
                loss = policy_loss + self.v_coef * value_loss + self.rr_coef * rr_loss + self.e_coef * entropy_loss

                # Perform update.
                self.optimiser.zero_grad()
                loss.backward()
                grad_norm = self._compute_grad_norm(self.model.parameters())
                if self.grad_clip is not None and self.grad_clip >= 0.0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimiser.step()

                # Log the metrics.
                log_dict["loss"] += loss.item()
                log_dict["policy_loss"] += policy_loss.item()
                log_dict["value_loss"] += value_loss.item()
                log_dict["ranked_reward_loss"] += rr_loss.item()
                log_dict["entropy_loss"] += entropy_loss.item()
                log_dict["grad_norm"] += grad_norm

            log_dict = {k: v / num_batches for k, v in log_dict.items()}  # Average the losses over the minibatches.
            train_results = ScalarTrainResults(
                epoch=self.train_epoch,
                v0=self.policy_value(),
                **log_dict
            )
            train_results_lst.append(train_results)
            self.train_epoch += 1

        self.model.to("cpu")
        return train_results_lst

    def get_logits_and_value(
            self,
            state: State,
            accrued_reward: Vector,
            device: Optional[str] = None,
    ) -> tuple[Policy, Vector]:
        """Get the policy logits and value of the state."""
        tensor_state = torch.tensor(state, dtype=torch.float32).to(device)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32).to(device)
        policy_logprobs, value, _ = self.model(tensor_state, tensor_ar, calc_value=True, calc_rr=False)
        return policy_logprobs.to("cpu").detach().numpy(), value.to("cpu").detach().numpy()

    def _raw_utilities(self, x: np.ndarray, normalise: bool = False) -> np.ndarray:
        """Compute the raw utilities."""
        return x

    def _terminal_node_value(self, total_reward: Vector) -> Vector:
        """Compute the value of a terminal node."""
        return self.u_func(total_reward)

    def _add_to_buffer(self, episode: Episode, total_return: Vector):
        """Add the episode to the replay buffer."""
        self.buffer.add(episode, self.u_func(total_return))

    def _init_root_node(
            self,
            accrued_reward: Vector,
            value: Vector,
            prior_logits: Policy,
            root_valid_actions: np.ndarray,
    ) -> ScalarNode:
        """Initializes tree state at search root."""
        return ScalarNode(
            parent_action=-1,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=root_valid_actions,
            parent=None,
            num_objectives=self.num_objectives,
            gamma=self.gamma,
        )
