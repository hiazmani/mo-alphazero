import torch
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import State, Vector, Policy, VecTrainResults, Checkpoint
from mo_alphazero.agents.mo_alphazero import MOAlphaZero
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.vec_node import VecNode
from mo_alphazero.networks import init_network


class VecMOAlphaZero(MOAlphaZero):
    """A multi-objective AlphaZero agent that uses a distributional critic."""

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
            q_transform: str = "muzero",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            batch_size: int = 32,
            epochs: int = 2,
            lr: float = 0.0001,
            l2_reg: float = 1e-4,
            grad_clip: float = 1.0,
            v_coef: float = 0.5,
            e_coef: float = 0.0,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "mo_az",
            exp_id: Optional[str] = None,
    ):
        super(VecMOAlphaZero, self).__init__(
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
            puct_coef=puct_coef,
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

        # Algorithm specific parameters.
        self.lr = lr
        self.l2_reg = l2_reg
        self.grad_clip = grad_clip
        self.v_coef = v_coef
        self.e_coef = e_coef

        # Initialise the model and optimizer.
        self.model = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            generator=self.torch_generator,
            config=network_config
        )
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(VecMOAlphaZero, self).config()
        return {
            **config,
            "lr": self.lr,
            "l2_reg": self.l2_reg,
            "grad_clip": self.grad_clip,
            "v_coef": self.v_coef,
            "e_coef": self.e_coef,
        }

    def load_last_checkpoint(self):
        chkpt = self.checkpointer.load_last_checkpoint()
        if chkpt is None:
            return
        self.model.load_state_dict(chkpt.models["model"])
        self.optimiser.load_state_dict(chkpt.optimisers["optimiser"])

    def train(self) -> list[VecTrainResults]:
        """Train the model from a dataset of MCTS trajectories."""
        self.model.train()  # Set the model to training mode.
        self.model.to(self.device)  # Move the model to the device.
        dataset = self.buffer.load_tensor_dataset(self.checkpointer.curr_chkpt)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)

        train_results_lst = []

        for epoch in range(self.epochs):  # Do supervised learning epochs.
            num_batches = len(dataloader)
            log_dict = {"loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0, "entropy_loss": 0.0, "grad_norm": 0.0}

            for states, accrued_rewards, policies, values in dataloader:
                # Load data on the device.
                states = states.to(self.device)
                accrued_rewards = accrued_rewards.to(self.device)
                policies = policies.to(self.device)
                values = values.to(self.device)

                # Compute the loss.
                pred_logits, pred_values = self.model(states, accrued_rewards)
                pred_log_policies = pred_logits - pred_logits.logsumexp(dim=1, keepdim=True)
                pred_policies = torch.exp(pred_log_policies)
                policy_loss = -torch.mean(torch.sum(policies * pred_log_policies, dim=1))
                value_loss = F.mse_loss(pred_values, values)
                entropy_loss = -torch.mean(torch.sum(pred_policies * pred_log_policies, dim=1))
                loss = policy_loss + self.v_coef * value_loss + self.e_coef * entropy_loss

                # Perform update.
                self.optimiser.zero_grad()
                loss.backward()
                grad_norm = self._compute_grad_norm(self.model.parameters())
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimiser.step()

                # Log the metrics.
                log_dict["loss"] += loss.item()
                log_dict["value_loss"] += value_loss.item()
                log_dict["policy_loss"] += policy_loss.item()
                log_dict["entropy_loss"] += entropy_loss.item()
                log_dict["grad_norm"] += grad_norm

            log_dict = {k: v / num_batches for k, v in log_dict.items()}  # Average the losses over the minibatches.
            train_results = VecTrainResults(epoch=self.train_epoch, **log_dict)
            train_results_lst.append(train_results)
            self.train_epoch += 1

        chkpt = Checkpoint(
            models={"model": self.model.state_dict()},
            optimisers={"optimiser": self.optimiser.state_dict()})
        self.checkpointer.save_checkpoint(chkpt)
        return train_results_lst

    def get_logits_and_value(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logprobs, value = self.model(tensor_state, tensor_ar)
        return policy_logprobs.to("cpu").detach().numpy(), value.to("cpu").detach().numpy()

    def _calc_q_utilities(self, current_node: VecNode, normalise: bool = False) -> np.ndarray:
        """Compute the Q utilities of the node."""
        q_values = current_node.compute_total_q_values()
        q_utilities = self.u_func(q_values, normalise=normalise)
        return q_utilities

    def _backup(self, current_node: VecNode):
        """Perform the backup step of AlphaZero. This mimics the backup as implemented in MCTX."""
        total_ret = np.zeros(self.num_objectives)
        while current_node.parent is not None:
            parent_node = current_node.parent  # Parent node.
            parent_action = current_node.parent_action  # Parent action.
            parent_node.children_visits[parent_action] += 1  # Update visits.
            child_reward = parent_node.children_rewards[parent_action]  # Reward for taking the parent action.
            parent_visits = np.sum(parent_node.children_visits)  # Number of total visits to the parent node.
            parent_node.children_values[parent_action] = current_node.value  # Update the value of the child node.
            total_ret = child_reward + self.gamma * total_ret  # Compute total return of the current trajectory.
            parent_node.value = parent_node.value + (total_ret - parent_node.value) / parent_visits  # Parent update.
            current_node = parent_node  # Update node.

    def _init_root_node(
            self,
            accrued_reward: Vector,
            value: Vector,
            prior_logits: Policy,
            root_valid_actions: np.ndarray,
    ) -> VecNode:
        """Initializes tree state at search root."""
        return VecNode(
            parent_action=-1,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=root_valid_actions,
            parent=None,
            num_objectives=self.num_objectives,
            gamma=self.gamma,
        )
