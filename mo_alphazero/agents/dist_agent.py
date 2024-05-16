import torch

from typing import Any, Optional
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from mo_alphazero.utils.custom_types import State, Vector, DistTrainResults, Checkpoint, Episode
from mo_alphazero.agents.scalar_agent import ScalarAgent
from mo_alphazero.networks import init_network


class DistAgent(ScalarAgent):
    """A multi-objective AlphaZero agent that uses a distributional critic."""

    def __init__(
            self,
            network_config: DictConfig,
            num_samples: int = 10,
            grad_lambda: float = 10.0,
            wgan_epochs: int = 100,
            num_critic_updates: int = 5,
            critic_lr: float = 0.0001,
            generator_lr: float = 0.0001,
            policy_lr: float = 0.0001,
            critic_l2_reg: float = 1e-4,
            generator_l2_reg: float = 1e-4,
            policy_l2_reg: float = 1e-4,
            policy_grad_clip: float = 1.0,
            rr_coef: float = 0.5,
            e_coef: float = 0.0,
            **kwargs: Any,
    ):
        super().__init__(
            network_config=network_config.policy_network,
            lr=policy_lr,
            l2_reg=policy_l2_reg,
            grad_clip=policy_grad_clip,
            v_coef=0.0,
            rr_coef=rr_coef,
            e_coef=e_coef,
            **kwargs
        )

        # Algorithm specific parameters.
        self.network_config = network_config
        self.num_samples = num_samples
        self.grad_lambda = grad_lambda
        self.wgan_epochs = wgan_epochs
        self.num_critic_updates = num_critic_updates
        self.critic_lr = critic_lr
        self.generator_lr = generator_lr
        self.policy_lr = policy_lr
        self.critic_l2_reg = critic_l2_reg
        self.generator_l2_reg = generator_l2_reg
        self.policy_l2_reg = policy_l2_reg

        # Initialise model.
        self.wgan = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            config=network_config,
        )
        self.critic_optimiser = torch.optim.Adam(
            self.wgan.critic.parameters(),
            lr=critic_lr,
            weight_decay=critic_l2_reg
        )
        self.generator_optimiser = torch.optim.Adam(
            self.wgan.generator.parameters(),
            lr=generator_lr,
            weight_decay=generator_l2_reg
        )

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super().config()
        net_config = OmegaConf.to_container(self.network_config, resolve=True)
        return {
            **config,
            **net_config,
            'num_samples': self.num_samples,
            'grad_lambda': self.grad_lambda,
            'wgan_epochs': self.wgan_epochs,
            'num_critic_updates': self.num_critic_updates,
            'critic_lr': self.critic_lr,
            'generator_lr': self.generator_lr,
            'policy_lr': self.policy_lr,
            'critic_l2_reg': self.critic_l2_reg,
            'generator_l2_reg': self.generator_l2_reg,
            'policy_l2_reg': self.policy_l2_reg,
        }

    def load_checkpoint(self, checkpoint_id: Optional[int] = None):
        if checkpoint_id is None or checkpoint_id == -1:
            chkpt = self.checkpointer.load_last_checkpoint()
        else:
            chkpt = self.checkpointer.load_checkpoint(checkpoint_id)

        if chkpt is None:
            return

        self.wgan.load_state_dict(chkpt.models['wgan'])
        self.critic_optimiser.load_state_dict(chkpt.optimisers['critic'])
        self.generator_optimiser.load_state_dict(chkpt.optimisers['generator'])

        super().load_checkpoint(checkpoint_id=checkpoint_id)

    def save_checkpoint(self):
        chkpt = Checkpoint(
            models={'model': self.model.state_dict(), 'wgan': self.wgan.state_dict()},
            optimisers={
                'critic': self.critic_optimiser.state_dict(),
                'generator': self.generator_optimiser.state_dict(),
                'optimiser': self.optimiser.state_dict(),
            }
        )
        self.checkpointer.save_checkpoint(chkpt)

    def scalar_values(self, values: torch.Tensor) -> torch.Tensor:
        return self.u_func(values)

    def _gradient_penalty(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            real_returns: torch.Tensor,
            fake_returns: torch.Tensor
    ) -> torch.Tensor:
        epsilon = torch.rand((real_returns.shape[0], 1), generator=self.torch_generator).to(self.device)
        x = epsilon * real_returns + (1 - epsilon) * fake_returns
        x_out = self.wgan.forward_critic(x, states, accrued_rewards)
        grads = torch.autograd.grad(
            outputs=x_out,
            inputs=x,
            grad_outputs=torch.ones_like(epsilon),
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_norm = torch.norm(grads, p=2, dim=-1)
        penalty = torch.mean((grad_norm - 1) ** 2)
        return penalty

    def _critic_update(
            self,
            states: torch.Tensor,
            accrued_rewards: torch.Tensor,
            returns: torch.Tensor
    ) -> tuple[float, float]:
        """Update the critic using the WGAN update rule."""
        samples = self.wgan.forward_generator(states, accrued_rewards, generator=self.torch_generator)
        critic_samples = self.wgan.forward_critic(samples, states, accrued_rewards)
        critic_returns = self.wgan.forward_critic(returns, states, accrued_rewards)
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
        samples = self.wgan.forward_generator(states, accrued_rewards, generator=self.torch_generator)
        critic_samples = self.wgan.forward_critic(samples, states, accrued_rewards)
        generator_loss = -torch.mean(critic_samples)
        self.generator_optimiser.zero_grad()
        generator_loss.backward()
        self.generator_optimiser.step()
        return generator_loss.item()

    def train(self, dataset: Optional[Dataset] = None) -> list[DistTrainResults]:
        """Train the agent using the distributional critic."""
        self.wgan.train()  # Set the model to training mode.
        self.wgan.to(self.device)  # Move the model to the device.
        dataset = self.buffer.load_tensor_dataset(self.checkpointer.curr_chkpt)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)

        train_results_lst = []

        policy_train_results = super().train(dataset=dataset)  # The train_epochs are incremented here.

        for epoch, policy_result in enumerate(policy_train_results):  # Do supervised learning epochs.
            critic_loss = 0
            generator_loss = 0
            gradient_penalty = 0

            for _ in range(self.wgan_epochs):  # We only collect the loss metrics from the last WGAN epoch.
                for i in range(self.num_critic_updates):
                    states, accrued_rewards, policies, returns = next(iter(dataloader))
                    states = states.to(self.device)
                    accrued_rewards = accrued_rewards.to(self.device)
                    returns = returns.to(self.device)
                    critic_loss, gradient_penalty = self._critic_update(states, accrued_rewards, returns)

                states, accrued_rewards, policies, returns = next(iter(dataloader))
                states = states.to(self.device)
                accrued_rewards = accrued_rewards.to(self.device)
                generator_loss = self._generator_update(states, accrued_rewards)

            train_results = DistTrainResults(
                critic_loss=critic_loss,
                generator_loss=generator_loss,
                gradient_penalty=gradient_penalty,
                **policy_result.__dict__
            )
            train_results_lst.append(train_results)

        self.wgan.to("cpu")  # Put the model on CPU during rollouts.
        self.wgan.eval()  # Set the model to evaluation mode.
        return train_results_lst

    def get_logits_and_value(
            self,
            state: State,
            accrued_reward: Vector,
            device: Optional[str] = None,
    ) -> tuple[Vector, Vector]:
        """Get the logits and value of a state."""
        tensor_state = torch.tensor(state, dtype=torch.float32).to(device)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32).to(device)
        policy_logits, _, _ = self.model(
            tensor_state,
            tensor_ar,
            calc_value=False,
            calc_rr=False
        )
        total_returns = self.wgan(
            tensor_state,
            tensor_ar,
            num_samples=self.num_samples,
            generator=self.torch_generator
        )
        expected_utility = self.u_func.from_returns(total_returns.to("cpu").detach().numpy())
        return policy_logits.to("cpu").detach().numpy(), expected_utility

    def _add_to_buffer(self, episode: Episode, total_return: Vector):
        """Add the episode to the replay buffer."""
        self.buffer.add(episode, total_return)
