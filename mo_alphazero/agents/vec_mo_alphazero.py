import torch
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from copy import deepcopy
from typing import Optional, Callable
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from mo_alphazero.utils.custom_types import State, Action, Vector, Policy, VecTrainResults, Checkpoint
from mo_alphazero.agents.agent import Agent
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.trees.vec_node import VecNode
from mo_alphazero.trees.tree import Tree
from mo_alphazero.networks import init_network


class VecMOAlphaZero(Agent):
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
            add_dirichlet_noise=add_dirichlet_noise,
            dirichlet_weight=dirichlet_weight,
            temp=temp,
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

        # Algorithm specific parameters.
        self.lr = lr
        self.q_transform = q_transform
        self.puct_coef = puct_coef

        # Initialise the model and optimizer.
        self.model = init_network(
            obs_dim=self.obs_dim,
            num_objectives=self.num_objectives,
            num_actions=self.num_actions,
            generator=self.torch_generator,
            config=network_config
        )
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

        # Initialise MCTS components.
        self.train_epoch = 0
        self.tree = None
        self.calc_q_utilities = self._init_q_transform()

    def _init_q_transform(self) -> Callable[[VecNode], np.ndarray]:
        """Initialise the Q-value transformation function."""
        if self.q_transform == "identity":
            return lambda x: self._calc_q_utilities(x, normalise=False)
        elif self.q_transform == "normalised":
            return lambda x: self._calc_q_utilities(x, normalise=True)
        elif self.q_transform == "muzero":
            return self._muzero_q_utilities
        else:
            raise ValueError(f"Unknown q_transform: {self.q_transform}")

    def config(self) -> dict:
        """Get the config of the algorithm."""
        config = super(VecMOAlphaZero, self).config()
        return {
            **config,
            "lr": self.lr,
            "q_transform": self.q_transform,
            "puct_coef": self.puct_coef,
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
                policy_loss = -torch.mean(torch.sum(policies * torch.log(pred_policies), dim=1))
                value_loss = F.mse_loss(pred_values, values)
                entropy_loss = torch.mean(torch.sum(pred_policies * pred_log_policies, dim=1))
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

    def prior_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Compute the policy and value using the model."""
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logprobs, value = self.model(tensor_state, tensor_ar)
        policy = torch.exp(policy_logprobs).to("cpu").detach().numpy()
        policy = policy / np.sum(policy)
        return policy, value.to("cpu").detach().numpy()

    def prior_greedy_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        policy, value = self.prior_policy(state, accrued_reward)
        action = np.argmax(policy)
        greedy_policy = np.zeros(self.num_actions)
        greedy_policy[action] = 1
        return greedy_policy, value

    def _bootstrap(self, reward: Vector, next_state: State, next_accrued_reward: Vector) -> Vector:
        """Bootstrap the value prediction."""
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        tensor_nar = torch.tensor(next_accrued_reward, dtype=torch.float32)
        value_pred = self.model.get_value(tensor_state, tensor_nar).to("cpu").detach().numpy()
        return reward + self.gamma * value_pred

    def _muzero_q_utilities(self, current_node: VecNode) -> np.ndarray:
        """Compute the Q-values using the Muzero transformation. This mimics the implementation in MCTX."""
        visit_counts = current_node.children_visits
        q_utilities = self._calc_q_utilities(current_node, normalise=False)
        node_utility = self.u_func(current_node.value, normalise=False)
        safe_q_utilities = np.where(visit_counts > 0, q_utilities, node_utility)
        min_value = np.minimum(node_utility, np.min(safe_q_utilities))
        max_value = np.maximum(node_utility, np.max(safe_q_utilities))
        completed_by_min = np.where(visit_counts > 0, q_utilities, min_value)
        normalized = (completed_by_min - min_value) / np.maximum(max_value - min_value, 1e-8)
        return normalized

    def _calc_q_utilities(self, current_node: VecNode, normalise: bool = False) -> np.ndarray:
        """Compute the Q utilities of the node."""
        q_values = current_node.compute_total_q_values()
        q_utilities = self.u_func(q_values, normalise=normalise)
        return q_utilities

    def _puct_action_selection(self, current_node: VecNode) -> Action:
        """Compute the action according to the PUCT action selection mechanism."""
        prior_probs = np.exp(current_node.children_prior_logits)
        prior_probs /= np.sum(prior_probs)
        visits = current_node.children_visits
        q_utilities = self.calc_q_utilities(current_node)
        values = q_utilities + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        return np.argmax(values)

    def _select(self, current_node: VecNode) -> tuple[VecNode, Action, State, Vector, bool, bool, bool]:
        """Perform the selection step of AlphaZero. This uses an action-selection mechanism, usually UCB."""
        to_expand = True
        while 1:
            action = self._puct_action_selection(current_node)
            next_state, reward, terminated, truncated, info = self.mcts_env.step(action)
            if action in current_node.children:
                current_node = current_node.children[action]
            else:
                break
            if terminated or truncated:  # Only reached if the node is already expanded and the episode is finished.
                to_expand = False
                break
        return current_node, action, next_state, reward, terminated, truncated, to_expand

    def _expand(
            self,
            current_node: VecNode,
            action: Action,
            next_state: State,
            reward: Vector,
            terminated: bool,
            truncated: bool
    ) -> VecNode:
        """Perform the expansion step of AlphaZero."""
        tensor_next_state = torch.tensor(next_state, dtype=torch.float32)
        accrued_reward = current_node.accrued_reward + reward * (self.gamma ** current_node.depth)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        if terminated:
            prior_logits = np.zeros(self.num_actions)
            value = np.zeros(self.num_objectives)
        else:
            prior_logits, value = self.model(tensor_next_state, tensor_ar)
            prior_logits = prior_logits.to("cpu").detach().numpy()
            value = value.to("cpu").detach().numpy()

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

    def _instantiate_tree_from_root(self, root_state: State, accrued_reward: Vector):
        """Initializes tree state at search root."""
        tensor_state = torch.tensor(root_state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        prior_logits, value = self.model(tensor_state, tensor_ar)
        prior_logits = prior_logits.to("cpu").detach().numpy()
        value = value.to("cpu").detach().numpy()
        root_valid_actions = np.ones(self.num_actions, dtype=bool)

        if self.add_dirichlet_noise:
            self._add_dirichlet_noise(prior_logits)

        root_node = VecNode(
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
