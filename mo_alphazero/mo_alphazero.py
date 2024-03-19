import torch
import uuid
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from copy import deepcopy
from typing import Optional, Sequence, Callable
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

from mo_alphazero.custom_types import (
    State,
    Action,
    Vector,
    Policy,
    Transition,
    Episode,
    RolloutResults,
    TrainResults,
    PolicyFunc,
)
from mo_alphazero.experiments.checkpointer import Checkpointer
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.networks import init_network
from mo_alphazero.tree import Tree, Node

"""
WARNING: This code relies critically on deepcopy to make an exact copy of the environment at its current state. However,
the gymnasium environments use EZPickle which directly conflicts with this purpose. To avoid this, remove the EZPickle 
inheritance.
"""


class MOAlphaZero:
    """A multi-objective AlphaZero agent that uses a distributional critic."""

    def __init__(
            self,
            env: gym.Env,
            num_objectives: int,
            gamma: float,
            network_config: DictConfig,
            u_func: UtilityFunction,
            num_episodes: int = 50,
            keep_iters: int = 5,
            real_frac: float = 0.5,
            real_frac_decay: float = 1.0,
            num_rollouts: int = 1000,
            q_transform: str = "muzero",
            add_dirichlet_noise: bool = True,
            dirichlet_weight: float = 2.5,
            puct_coef: float = 3.0,
            temp: float = 1.0,
            reset_tree: bool = True,
            reward_percentile: float = 0.75,
            batch_size: int = 32,
            epochs: int = 2,
            lr: float = 0.0001,
            l2_reg: float = 1e-4,
            grad_clip: float = 1.0,
            v_coef: float = 0.5,
            e_coef: float = 0.0,
            eval_search: bool = False,
            device: str = "cpu",
            seed: int = 42,
            checkpoint_dir: str = "checkpoints",
            buffer_dir: str = "replay_buffers",
            exp_id: Optional[str] = None,
    ):
        self.env = env
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.network_config = network_config
        self.u_func = u_func
        self.num_episodes = num_episodes
        self.num_rollouts = num_rollouts
        self.q_transform = q_transform
        self.add_dirichlet_noise = add_dirichlet_noise
        self.dirichlet_weight = dirichlet_weight
        self.puct_coef = puct_coef
        self.temp = temp
        self.reset_tree = reset_tree
        self.reward_percentile = reward_percentile
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.l2_reg = l2_reg
        self.grad_clip = grad_clip
        self.v_coef = v_coef
        self.e_coef = e_coef
        self.eval_search = eval_search
        self.device = device
        self.seed = seed
        self.chkpt_dir = checkpoint_dir
        self.buffer_dir = buffer_dir
        self.exp_id = exp_id if exp_id is not None else str(uuid.uuid4())

        # Extract environment properties.
        self.obs_dim = env.observation_space.shape[0]
        assert isinstance(env.action_space, gym.spaces.Discrete)
        self.num_actions = env.action_space.n

        # Set the random number generators.
        self.np_generator = np.random.default_rng(self.seed)
        self.torch_generator = torch.Generator(device=self.device)
        self.torch_generator.manual_seed(self.seed)

        # Initialise the model and optimizer.
        self.model = init_network(self.obs_dim, self.num_objectives, self.num_actions, network_config)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

        # Initialise the buffer.
        self.keep_iters = keep_iters
        self.real_frac = real_frac
        self.real_frac_decay = real_frac_decay
        self.buffer = ReplayBuffer(exp_id=exp_id,
                                   num_objectives=self.num_objectives,
                                   gamma=self.gamma,
                                   keep_iters=self.keep_iters,
                                   real_frac=self.real_frac,
                                   real_frac_decay=self.real_frac_decay,
                                   buffer_dir=self.buffer_dir)

        # Initialise the checkpointer.
        self.checkpointer = Checkpointer(model=self.model,
                                         optimizer=self.optimizer,
                                         exp_id=exp_id,
                                         checkpoint_dir=self.chkpt_dir)

        # Initialise MCTS components.
        self.tree = None
        self.mcts_env = None
        self.calc_q_utilities = self._init_q_transform()

    def _init_q_transform(self) -> Callable[[Node], np.ndarray]:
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
        u_config = self.u_func.config()
        net_config = OmegaConf.to_container(self.network_config, resolve=True)
        exp_config = {
            'num_objectives': self.num_objectives,
            'gamma': self.gamma,
            'num_episodes': self.num_episodes,
            'keep_iters': self.keep_iters,
            'real_frac': self.real_frac,
            'real_frac_decay': self.real_frac_decay,
            'num_rollouts': self.num_rollouts,
            'q_transform': self.q_transform,
            'add_dirichlet_noise': self.add_dirichlet_noise,
            'dirichlet_weight': self.dirichlet_weight,
            'puct_coef': self.puct_coef,
            'temp': self.temp,
            'reset_tree': self.reset_tree,
            'reward_percentile': self.reward_percentile,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'lr': self.lr,
            'l2_reg': self.l2_reg,
            'grad_clip': self.grad_clip,
            'v_coef': self.v_coef,
            'e_coef': self.e_coef,
            'eval_search': self.eval_search,
            'device': self.device,
            'seed': self.seed,
            'checkpoint_dir': self.chkpt_dir,
            'buffer_dir': self.buffer_dir,
            'exp_id': self.exp_id,
        }
        return {**exp_config, **u_config, **net_config}

    def _calc_policy_loss(self):
        pass

    def _calc_value_loss(self):
        pass

    def train(self) -> TrainResults:
        """Train the model from a dataset of MCTS trajectories."""
        self.model.train()  # Set the model to training mode.
        self.model.to(self.device)  # Move the model to the device.
        dataset = self.buffer.load_tensor_dataset(self.checkpointer.curr_chkpt)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)

        for epoch in range(self.epochs):  # Do supervised learning epochs.
            log_dict = {
                "policy_loss": 0,
                "value_loss": 0,
                "entropy_loss": 0,
                "loss": 0,
            }
            num_batches = len(dataloader)

            for states, accrued_rewards, policies, values in dataloader:
                # Load data on the device.
                states = states.to(self.device)
                accrued_rewards = accrued_rewards.to(self.device)
                policies = policies.to(self.device)
                values = values.to(self.device)

                # Compute loss
                pred_logits, pred_values = self.model(states, accrued_rewards)
                pred_log_policies = pred_logits - pred_logits.logsumexp(dim=1, keepdim=True)
                pred_policies = torch.exp(pred_log_policies)
                policy_loss = -torch.mean(torch.sum(pred_log_policies * policies, dim=1))
                value_loss = F.mse_loss(pred_values, values)
                entropy_loss = torch.mean(torch.sum(pred_policies * pred_log_policies, dim=1))
                loss = policy_loss + self.v_coef * value_loss + self.e_coef * entropy_loss

                # Perform update.
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                log_dict["policy_loss"] += policy_loss.item()
                log_dict["value_loss"] += value_loss.item()
                log_dict["entropy_loss"] += entropy_loss.item()
                log_dict["loss"] += loss.item()

            log_dict = {k: v / num_batches for k, v in log_dict.items()}  # Average the losses over the minibatches.
        self.checkpointer.save_checkpoint()
        return TrainResults(**log_dict)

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
        """Bootstrap the value prediction when the episode is truncated."""
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        tensor_nar = torch.tensor(next_accrued_reward, dtype=torch.float32)
        value_pred = self.model.get_value(tensor_state, tensor_nar).to("cpu").detach().numpy()
        return reward + self.gamma * value_pred

    def _muzero_q_utilities(self, current_node: Node) -> np.ndarray:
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

    def _calc_q_utilities(self, current_node: Node, normalise: bool = False) -> np.ndarray:
        """Compute the Q utilities of the node."""
        q_values = current_node.compute_total_q_values()
        q_utilities = self.u_func(q_values, normalise=normalise)
        return q_utilities

    def _puct_action_selection(self, current_node: Node) -> Action:
        """Compute the action according to the PUCT action selection mechanism."""
        prior_probs = np.exp(current_node.children_prior_logits)
        prior_probs = prior_probs / np.sum(prior_probs)
        visits = current_node.children_visits
        q_utilities = self.calc_q_utilities(current_node)
        values = q_utilities + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        return np.argmax(values)

    def _select(self, current_node: Node) -> tuple[Node, Action, State, Vector, bool, bool, bool]:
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

    def _expand(self,
                current_node: Node,
                action: Action,
                next_state: State,
                reward: Vector,
                terminated: bool,
                truncated: bool) -> Node:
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
        current_node = current_node.expand(action=action,
                                           next_state_emb=tensor_next_state,
                                           reward=reward,
                                           value=value,
                                           children_prior_logits=prior_logits,
                                           valid_actions=valid_actions)
        return current_node

    def _backup(self, current_node: Node):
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
            dirichlet_noise = self.np_generator.dirichlet(self.dirichlet_weight * np.ones(self.num_actions))
            prior_logits = (1 - self.dirichlet_weight) * prior_logits + self.dirichlet_weight * dirichlet_noise

        self.tree = Tree(
            root_state_emb=tensor_state,
            root_accrued_reward=accrued_reward,
            root_value=value,
            root_children_prior_logits=prior_logits,
            root_valid_actions=root_valid_actions,
            gamma=self.gamma,
            num_objectives=self.num_objectives,
            temp=self.temp,
        )

    def mcts_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Perform Monte Carlo Tree Search to get the policy."""
        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, action, next_state, reward, terminated, truncated, to_expand = self._select(current_node)
            if to_expand:
                current_node = self._expand(current_node, action, next_state, reward, terminated, truncated)
            self._backup(current_node)
        return self.tree.return_results()

    def _reset_env(self) -> tuple[State, Vector, int]:
        """Reset the environment and return the initial state."""
        state, _ = self.env.reset()
        accrued_reward = np.zeros(self.num_objectives)
        return state, accrued_reward, 0

    def _collect_episode(self, get_policy_and_value: PolicyFunc) -> tuple[Episode, Vector]:
        transitions = []
        state, accrued_reward, timestep = self._reset_env()
        self._instantiate_tree_from_root(state, accrued_reward)

        while 1:
            policy, value = get_policy_and_value(state, accrued_reward)
            action = self.np_generator.choice(self.num_actions, p=policy)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            reward = np.array(reward)

            transition = Transition(
                state=state,
                accrued_reward=accrued_reward,
                reward=reward,
                value=value,
                policy=policy,
                terminated=terminated,
                truncated=truncated
            )
            transitions.append(transition)

            state = next_state
            accrued_reward = accrued_reward + (self.gamma ** timestep) * reward
            timestep += 1

            if terminated:
                break
            elif truncated:
                transitions[-1].value = self._bootstrap(transitions[-1].reward,
                                                        state,
                                                        accrued_reward)
                break

            if self.reset_tree:  # Update the tree.
                self._instantiate_tree_from_root(state, accrued_reward)
            else:
                self.tree.advance(action)

        return transitions, accrued_reward

    def _calc_results(self, total_returns: Sequence[Vector]) -> RolloutResults:
        """Log the results of the evaluation."""
        total_returns = np.array(total_returns)
        eu = self.u_func.from_returns(total_returns)
        neu = self.u_func.normalise_utility(eu)
        results = RolloutResults(num_samples=len(total_returns), eu=float(eu), neu=float(neu))
        return results

    def collect_episodes(self) -> RolloutResults:
        """Collect episodes using MCTS.

        Note:
            We collect a **minimum** of `self.eval_episodes` episodes. This is to ensure that we have enough data to
            train the model. We continue to collect episodes until a new model is available. This is done to ensure that
            the least amount of time is wasted.
        """
        self.model.eval()  # Set the model to evaluation mode.
        total_returns = []

        with torch.no_grad():
            for i in range(1, self.num_episodes + 1):
                episode_transitions, total_return = self._collect_episode(get_policy_and_value=self.mcts_policy)
                print('total return: ', total_return)
                self.buffer.add(episode_transitions)
                total_returns.append(total_return)

        self.buffer.save_to_tensor_dataset(self.checkpointer.curr_chkpt)
        self.buffer.clear()
        results = self._calc_results(total_returns)
        return results

    def eval(self, eval_episodes: int = 30, policy_type: str = 'greedy') -> RolloutResults:
        """Evaluate the agent."""
        self.model.eval()  # Set the model to evaluation mode.
        total_returns = []

        if policy_type == 'greedy':
            get_policy_and_value = self.prior_greedy_policy
        elif policy_type == 'prior':
            get_policy_and_value = self.prior_policy
        elif policy_type == 'mcts':
            get_policy_and_value = self.mcts_policy
        else:
            raise ValueError(f"Unknown policy type: {policy_type}")

        with torch.no_grad():
            for i in range(1, eval_episodes + 1):
                episode_transitions, total_return = self._collect_episode(get_policy_and_value=get_policy_and_value)
                total_returns.append(total_return)

        results = self._calc_results(total_returns)
        return results
