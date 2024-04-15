import torch
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Any
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import State, Vector, Policy, ScalarTrainResults, Checkpoint, Episode
from mo_alphazero.agents.mo_gumbelzero import MOGumbelZero
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.scalar_node import ScalarNode
from mo_alphazero.networks import init_network


class ScalarMOGumbelZero(MOGumbelZero):
    """A multi-objective AlphaZero agent that uses an extended network and predicts utilities directly."""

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
            max_num_considered_actions: int = 10,
            q_transform: str = "gumbel",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            gumbel_scale: float = 1.0,
            c_visit: float = 50.0,
            c_scale: float = 0.1,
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
            agent_type: str = "scalar_mo_gumbel",
            exp_id: Optional[str] = None,
    ):
        super(ScalarMOGumbelZero, self).__init__(
            env=env,
            num_objectives=num_objectives,
            gamma=gamma,
            u_func=u_func,
            network_config=network_config,
            buffer_config=buffer_config,
            num_episodes=num_episodes,
            num_rollouts=num_rollouts,
            max_num_considered_actions=max_num_considered_actions,
            q_transform=q_transform,
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
            gumbel_scale=gumbel_scale,
            c_visit=c_visit,
            c_scale=c_scale,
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
            config=network_config
        )
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(ScalarMOGumbelZero, self).config()
        return {
            **config,
            "epochs": self.epochs,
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

    def save_checkpoint(self):
        chkpt = Checkpoint(
            models={"model": self.model.state_dict()},
            optimisers={"optimiser": self.optimiser.state_dict()})
        self.checkpointer.save_checkpoint(chkpt)

    def train(self) -> list[ScalarTrainResults]:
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
                policy_loss = F.kl_div(pred_log_policies, policies, reduction="batchmean")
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
            train_results = ScalarTrainResults(
                epoch=self.train_epoch,
                u0=self.policy_expected_utility()[0],
                **log_dict
            )
            train_results_lst.append(train_results)
            self.train_epoch += 1

        self.save_checkpoint()
        return train_results_lst

    def get_logits_and_value(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Get the policy logits and value of the state."""
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logprobs, value = self.model(tensor_state, tensor_ar)
        return policy_logprobs.to("cpu").detach().numpy(), value.to("cpu").detach().numpy()

    def policy_expected_utility(self) -> tuple[float, Any]:
        """Compute the expected utility of the current policy."""
        state, accrued_reward, _ = self._reset_env()
        _, u0 = self.get_logits_and_value(state, accrued_reward)
        return float(u0), None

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
