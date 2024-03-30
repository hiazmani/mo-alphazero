import torch
import gymnasium as gym
import numpy as np

from typing import Optional, Any
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import State, Vector, DistTrainResults, Checkpoint, Policy, Episode
from mo_alphazero.agents.mo_alphazero import MOAlphaZero
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.scalar_node import ScalarNode
from mo_alphazero.networks import init_network


class DistMOAlphaZero(MOAlphaZero):  # TODO make alphazero and gumbelzero agent and make distinct versions.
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
            q_transform: str = "identity",
            num_samples: int = 10,
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            num_critic_updates: int = 5,
            grad_lambda: float = 10.0,
            epochs: int = 2,
            wgan_epochs: int = 100,
            critic_updates: int = 5,
            generator_updates: int = 1,
            batch_size: int = 32,
            critic_lr: float = 0.0001,
            generator_lr: float = 0.0001,
            policy_lr: float = 0.0001,
            critic_l2_reg: float = 1e-4,
            generator_l2_reg: float = 1e-4,
            policy_l2_reg: float = 1e-4,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            agent_type: str = "mo_az",
            exp_id: Optional[str] = None,
    ):
        super(DistMOAlphaZero, self).__init__(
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
        self.wgan_epochs = wgan_epochs
        self.critic_updates = critic_updates
        self.generator_updates = generator_updates
        self.critic_lr = critic_lr
        self.generator_lr = generator_lr
        self.policy_lr = policy_lr
        self.critic_l2_reg = critic_l2_reg
        self.generator_l2_reg = generator_l2_reg
        self.policy_l2_reg = policy_l2_reg
        self.num_samples = num_samples
        self.num_critic_updates = num_critic_updates
        self.grad_lambda = grad_lambda

        # Initialise model.
        self.model = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            config=network_config
        )
        self.critic_optimiser = torch.optim.Adam(
            self.model.critic.parameters(),
            lr=critic_lr,
            weight_decay=critic_l2_reg
        )
        self.generator_optimiser = torch.optim.Adam(
            self.model.generator.parameters(),
            lr=generator_lr,
            weight_decay=generator_l2_reg
        )
        self.policy_optimiser = torch.optim.Adam(
            self.model.policy.parameters(),
            lr=policy_lr,
            weight_decay=policy_l2_reg
        )

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(DistMOAlphaZero, self).config()
        return {
            **config,
            "wgan_epochs": self.wgan_epochs,
            "critic_updates": self.critic_updates,
            "generator_updates": self.generator_updates,
            "critic_lr": self.critic_lr,
            "generator_lr": self.generator_lr,
            "policy_lr": self.policy_lr,
            "critic_l2_reg": self.critic_l2_reg,
            "generator_l2_reg": self.generator_l2_reg,
            "policy_l2_reg": self.policy_l2_reg,
            "num_samples": self.num_samples,
            "num_critic_updates": self.num_critic_updates,
            "grad_lambda": self.grad_lambda,
        }

    def load_last_checkpoint(self):
        chkpt = self.checkpointer.load_last_checkpoint()
        if chkpt is None:
            return

        self.model.load_state_dict(chkpt.models['model'])
        self.critic_optimiser.load_state_dict(chkpt.optimisers['critic'])
        self.generator_optimiser.load_state_dict(chkpt.optimisers['generator'])
        self.policy_optimiser.load_state_dict(chkpt.optimisers['policy'])

    def _gradient_penalty(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            real_returns: torch.Tensor,
            fake_returns: torch.Tensor
    ) -> torch.Tensor:
        epsilon = torch.rand((real_returns.shape[0], 1), generator=self.torch_generator)
        x = epsilon * real_returns + (1 - epsilon) * fake_returns
        grads = torch.autograd.grad(
            outputs=self.model.forward_critic(x, states, accrued_rewards),
            inputs=x,
            grad_outputs=torch.ones_like(epsilon),
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_norm = torch.norm(grads, dim=-1)
        penalty = torch.mean((grad_norm - 1) ** 2)
        return penalty

    def _critic_update(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            returns: torch.Tensor
    ) -> tuple[float, float]:
        """Update the critic using the WGAN update rule."""
        samples = self.model.forward_generator(states, accrued_rewards, generator=self.torch_generator)
        critic_samples = self.model.forward_critic(samples, states, accrued_rewards)
        critic_returns = self.model.forward_critic(returns, states, accrued_rewards)
        gradient_penalty = self._gradient_penalty(states, accrued_rewards, returns, samples)
        critic_loss = torch.mean(critic_samples - critic_returns + self.grad_lambda * gradient_penalty)
        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        self.critic_optimiser.step()
        return critic_loss.item(), gradient_penalty.item()

    def _generator_update(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor
    ) -> float:
        """Update the generator using the WGAN update rule."""
        samples = self.model.forward_generator(states, accrued_rewards, generator=self.torch_generator)
        critic_samples = self.model.forward_critic(samples, states, accrued_rewards)
        generator_loss = -torch.mean(critic_samples)
        self.generator_optimiser.zero_grad()
        generator_loss.backward()
        self.generator_optimiser.step()
        return generator_loss.item()

    def _policy_update(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            policies: torch.Tensor,
    ) -> tuple[float, float, float]:
        """Update the policy with the normal update rule."""
        pred_logits = self.model.get_policy(states, accrued_rewards)
        pred_log_policies = pred_logits - pred_logits.logsumexp(dim=1, keepdim=True)
        pred_policies = torch.exp(pred_log_policies)
        policy_loss = -torch.mean(torch.sum(policies * torch.log(pred_policies), dim=1))
        entropy_loss = -torch.mean(torch.sum(pred_policies * pred_log_policies, dim=1))
        self.policy_optimiser.zero_grad()
        policy_loss.backward()
        grad_norm = self._compute_grad_norm(self.model.policy.parameters())
        self.policy_optimiser.step()
        return policy_loss.item(), entropy_loss.item(), grad_norm

    def train(self) -> list[DistTrainResults]:
        """Train the agent using the distributional critic."""
        self.model.train()  # Set the model to training mode.
        self.model.to(self.device)  # Move the model to the device.
        dataset = self.buffer.load_tensor_dataset(self.checkpointer.curr_chkpt)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)

        train_results_lst = []

        for epoch in range(self.epochs):  # Do supervised learning epochs.
            critic_loss = 0
            generator_loss = 0
            gradient_penalty = 0
            policy_loss = 0
            entropy_loss = 0
            policy_grad_norm = 0

            for _ in range(self.wgan_epochs):  # We only collect the loss metrics from the last WGAN epoch.
                for i in range(self.num_critic_updates):
                    states, accrued_rewards, policies, returns = next(iter(dataloader))
                    critic_loss, gradient_penalty = self._critic_update(states, accrued_rewards, returns)

                states, accrued_rewards, policies, returns = next(iter(dataloader))
                generator_loss = self._generator_update(states, accrued_rewards)

            for states, accrued_rewards, policies, returns in dataloader:
                policy_loss, entropy_loss, policy_grad_norm = self._policy_update(states, accrued_rewards, policies)

            train_results = DistTrainResults(
                epoch=self.train_epoch,
                u0=self.policy_expected_utility()[0],
                critic_loss=critic_loss,
                generator_loss=generator_loss,
                gradient_penalty=gradient_penalty,
                policy_loss=policy_loss,
                entropy_loss=entropy_loss,
                policy_grad_norm=policy_grad_norm
            )
            train_results_lst.append(train_results)
            self.train_epoch += 1

        chkpt = Checkpoint(
            models={'model': self.model.state_dict()},
            optimisers={
                'critic': self.critic_optimiser.state_dict(),
                'generator': self.generator_optimiser.state_dict(),
                'policy': self.policy_optimiser.state_dict()
            }
        )
        self.checkpointer.save_checkpoint(chkpt)
        return train_results_lst

    def get_logits_and_value(self, state: State, accrued_reward: Vector) -> tuple[Vector, Vector]:
        """Get the logits and value of a state."""
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logits, total_returns = self.model(
            tensor_state,
            tensor_ar,
            num_samples=self.num_samples,
            generator=self.torch_generator
        )
        expected_utility = self.u_func.from_returns(total_returns.to("cpu").detach().numpy())
        return policy_logits.to("cpu").detach().numpy(), expected_utility

    def policy_expected_utility(self) -> tuple[float, Any]:
        """Compute the expected utility of the current policy."""
        state, accrued_reward, _ = self._reset_env()
        _, u0 = self.get_logits_and_value(state, accrued_reward)
        return float(u0), None

    def _calc_q_utilities(self, current_node: ScalarNode, normalise: bool = False) -> np.ndarray:
        """Compute the Q utilities of the node."""
        return current_node.compute_total_q_values()

    def _terminal_node_value(self, total_reward: Vector) -> Vector:
        """Compute the value of a terminal node."""
        return self.u_func(total_reward)

    def _add_to_buffer(self, episode: Episode, total_return: Vector):
        """Add the episode to the replay buffer."""
        self.buffer.add(episode, total_return)

    def _init_root_node(
            self,
            accrued_reward: Vector,
            value: Vector,
            prior_logits: Policy,
            root_valid_actions: np.ndarray
    ) -> ScalarNode:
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
