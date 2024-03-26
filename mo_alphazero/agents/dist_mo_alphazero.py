import torch
import gymnasium as gym
import numpy as np

from copy import deepcopy
from typing import Optional
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import State, Action, Vector, Policy, DistTrainResults, Checkpoint
from mo_alphazero.agents.agent import Agent
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.tree import Tree
from mo_alphazero.trees.dist_node import DistNode
from mo_alphazero.networks import init_network


class DistMOAlphaZero(Agent):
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
            num_samples: int = 10,
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            num_critic_updates: int = 5,
            grad_lambda: float = 10.0,
            batch_size: int = 32,
            epochs: int = 2,
            critic_lr: float = 0.0001,
            generator_lr: float = 0.0001,
            policy_lr: float = 0.0001,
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
        super(DistMOAlphaZero, self).__init__(
            env=env,
            num_objectives=num_objectives,
            gamma=gamma,
            u_func=u_func,
            network_config=network_config,
            buffer_config=buffer_config,
            num_episodes=num_episodes,
            num_rollouts=num_rollouts,
            batch_size=batch_size,
            epochs=epochs,
            l2_reg=l2_reg,
            grad_clip=grad_clip,
            v_coef=v_coef,
            e_coef=e_coef,
            device=device,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            buffer_dir=buffer_dir,
            agent_type=agent_type,
            exp_id=exp_id,
        )
        self.critic_lr = critic_lr
        self.generator_lr = generator_lr
        self.policy_lr = policy_lr
        self.num_samples = num_samples
        self.add_dirichlet_noise = add_dirichlet_noise
        self.dirichlet_weight = dirichlet_weight
        self.puct_coef = puct_coef
        self.temp = temp
        self.num_critic_updates = num_critic_updates
        self.grad_lambda = grad_lambda

        # Initialise model.
        self.model = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            generator=self.torch_generator,
            config=network_config
        )
        self.critic_optimiser = torch.optim.Adam(self.model.critic.parameters(), lr=critic_lr, weight_decay=l2_reg)
        self.generator_optimiser = torch.optim.Adam(self.model.generator.parameters(),
                                                    lr=generator_lr,
                                                    weight_decay=l2_reg)
        self.policy_optimiser = torch.optim.Adam(self.model.policy.parameters(), lr=policy_lr, weight_decay=l2_reg)

        # Initialise MCTS components.
        self.tree = None

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(DistMOAlphaZero, self).config()
        return {
            **config,
            "critic_lr": self.critic_lr,
            "generator_lr": self.generator_lr,
            "policy_lr": self.policy_lr,
            "num_samples": self.num_samples,
            "add_dirichlet_noise": self.add_dirichlet_noise,
            "dirichlet_weight": self.dirichlet_weight,
            "puct_coef": self.puct_coef,
            "temp": self.temp,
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
        with torch.no_grad():
            epsilon = torch.rand((real_returns.shape[0], 1), generator=self.torch_generator)
            x = epsilon * real_returns + (1 - epsilon) * fake_returns

        x.requires_grad = True
        grads = torch.autograd.grad(
            outputs=self.model.forward_critic(x, states, accrued_rewards),
            inputs=x,
            grad_outputs=torch.ones_like(epsilon)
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
        self.model.train()  # Set the model to training mode.
        self.model.to(self.device)  # Move the model to the device.
        dataset = self.buffer.load_tensor_dataset(self.checkpointer.curr_chkpt)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)

        train_results_lst = []

        for epoch in range(self.epochs):  # Do supervised learning epochs.
            total_critic_loss = 0
            total_gradient_penalty = 0
            for i in range(self.num_critic_updates):
                states, accrued_rewards, policies, returns = next(iter(dataloader))
                critic_loss, gradient_penalty = self._critic_update(states, accrued_rewards, returns)
                total_critic_loss += critic_loss
                total_gradient_penalty += gradient_penalty

            states, accrued_rewards, policies, returns = next(iter(dataloader))
            generator_loss = self._generator_update(states, accrued_rewards)
            policy_loss, entropy_loss, policy_grad_norm = self._policy_update(states, accrued_rewards, policies)

            train_results = DistTrainResults(
                epoch=self.train_epoch,
                critic_loss=total_critic_loss / self.num_critic_updates,
                generator_loss=generator_loss,
                gradient_penalty=total_gradient_penalty / self.num_critic_updates,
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

    def prior_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Compute the policy and expected utility using the model."""
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logprobs, future_returns = self.model(
            tensor_state,
            tensor_ar,
            num_samples=self.num_samples,
            generator=self.torch_generator
        )
        total_returns = accrued_reward + self.gamma * future_returns.to("cpu").detach().numpy()
        expected_utility = self.u_func.from_returns(total_returns)
        policy = torch.exp(policy_logprobs).to("cpu").detach().numpy()
        policy = policy / np.sum(policy)
        return policy, expected_utility

    def prior_greedy_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        policy, expected_utility = self.prior_policy(state, accrued_reward)
        action = np.argmax(policy)
        greedy_policy = np.zeros(self.num_actions)
        greedy_policy[action] = 1
        return greedy_policy, expected_utility

    def _bootstrap(self, reward: Vector, next_state: State, next_accrued_reward: Vector) -> Vector:
        """Bootstrap the expected utility prediction."""
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        tensor_nar = torch.tensor(next_accrued_reward, dtype=torch.float32)
        future_returns = self.model.forward_generator(
            tensor_state,
            tensor_nar,
            num_samples=self.num_samples,
            generator=self.torch_generator
        ).to("cpu").detach().numpy()
        total_return = next_accrued_reward + self.gamma * future_returns
        return self.u_func.from_returns(total_return)

    def _puct_action_selection(self, current_node: DistNode) -> Action:
        """Compute the action according to the PUCT action selection mechanism."""
        prior_probs = np.exp(current_node.children_prior_logits)
        prior_probs /= np.sum(prior_probs)
        visits = current_node.children_visits
        values = current_node.compute_q_values() + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        return np.argmax(values)

    def _select(self, current_node: DistNode) -> tuple[DistNode, Action, State, Vector, bool, bool, bool]:
        """Perform the selection step of AlphaZero. This uses an action-selection mechanism, usually UCB."""
        to_expand = True
        while 1:
            action = self._puct_action_selection(current_node)
            next_state, reward, terminated, truncated, info = self.mcts_env.step(action)
            if action in current_node.children:
                current_node = current_node.children[action]
            else:
                break
            if terminated or truncated:  # Only reached if the DistNode is already expanded and the episode is finished.
                to_expand = False
                break
        return current_node, action, next_state, reward, terminated, truncated, to_expand

    def _expand(
            self,
            current_node: DistNode,
            action: Action,
            next_state: State,
            reward: Vector,
            terminated: bool,
            truncated: bool
    ) -> DistNode:
        """Perform the expansion step of AlphaZero."""
        tensor_next_state = torch.tensor(next_state, dtype=torch.float32)
        accrued_reward = current_node.accrued_reward + reward * (self.gamma ** current_node.depth)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        if terminated:
            prior_logits = np.zeros(self.num_actions)
            value = self.u_func(current_node.accrued_reward)
        else:
            prior_logits, returns = self.model(
                tensor_next_state,
                tensor_ar,
                num_samples=self.num_samples,
                generator=self.torch_generator
            )
            prior_logits = prior_logits.to("cpu").detach().numpy()
            total_returns = accrued_reward + self.gamma * returns.to("cpu").detach().numpy()
            value = self.u_func.from_returns(total_returns)

        valid_actions = np.ones(self.num_actions, dtype=bool)  # Assume all actions are valid.
        current_node = current_node.expand(
            action=action,
            next_state_emb=tensor_next_state,
            reward=reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=valid_actions
        )
        return current_node

    def _backup(self, current_node: DistNode):
        """Perform the backup step of AlphaZero. This mimics the backup as implemented in MCTX."""
        total_ret = current_node.value  # Total return of the current trajectory.
        while current_node.parent is not None:
            parent_node = current_node.parent  # Parent node.
            parent_action = current_node.parent_action  # Parent action.
            parent_node.children_visits[parent_action] += 1  # Update visits.
            parent_visits = np.sum(parent_node.children_visits)  # Number of total visits to the parent node.
            parent_node.children_values[parent_action] = current_node.value  # Update the value of the child node.
            parent_node.value = parent_node.value + (total_ret - parent_node.value) / parent_visits  # Parent update.
            current_node = parent_node  # Update current node.

    def _instantiate_tree_from_root(self, root_state: State, accrued_reward: Vector):
        """Initializes tree state at search root."""
        tensor_state = torch.tensor(root_state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        prior_logits, returns = self.model(
            tensor_state,
            tensor_ar,
            num_samples=self.num_samples,
            generator=self.torch_generator
        )
        prior_logits = prior_logits.to("cpu").detach().numpy()
        value = self.u_func.from_returns(accrued_reward + self.gamma * returns.to("cpu").detach().numpy())
        root_valid_actions = np.ones(self.num_actions, dtype=bool)

        if self.add_dirichlet_noise:
            self._add_dirichlet_noise(prior_logits)

        root_node = DistNode(
            parent_action=-1,
            state_emb=tensor_state,
            accrued_reward=accrued_reward,
            value=value,
            children_prior_logits=prior_logits,
            valid_actions=root_valid_actions,
            parent=None,
            num_objectives=self.num_objectives,
            gamma=self.gamma,
        )
        self.tree = Tree(
            root=root_node,
            temp=self.temp,
        )

    def mcts_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Perform Monte Carlo Tree Search to get the policy."""
        self._instantiate_tree_from_root(state, accrued_reward)

        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, action, next_state, reward, terminated, truncated, to_expand = self._select(current_node)
            if to_expand:
                current_node = self._expand(current_node, action, next_state, reward, terminated, truncated)
            self._backup(current_node)
        return self.tree.return_results()
