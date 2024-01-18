import torch
import wandb
import numpy as np
import torch.nn.functional as F

from copy import deepcopy
from typing import Tuple
from torch.utils.data import DataLoader

from mo_alphazero.custom_types import Env, Transition, State, Action
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.data.sample_dataset import create_dataset
from mo_alphazero.utility_function import UtilityFunction
from mo_alphazero.networks.network import Network
from mo_alphazero.tree import Tree, Node


class MOAlphaZero:
    """A multi-objective AlphaZero agent that uses a distributional critic."""

    def __init__(self,
                 env: Env,
                 gamma: float,
                 u_func: UtilityFunction,
                 num_episodes: int = 100,
                 num_rollouts: int = 100,
                 ucb_coef: float = 1.0,
                 reset_tree: bool = True,
                 shared_hidden_dims: Tuple[int, ...] = (64, 64),
                 policy_hidden_dims: Tuple[int, ...] = (64,),
                 value_hidden_dims: Tuple[int, ...] = (64,),
                 batch_size: int = 32,
                 epochs: int = 1,
                 lr: float = 0.0003,
                 e_coef: float = 0.01,
                 device: str = "cpu",
                 seed: int = 42,
                 log: bool = True,
                 log_freq: int = 100,
                 name='MOAlphaZero',
                 ):
        self.env = env
        self.gamma = gamma
        self.u_func = u_func
        self.num_episodes = num_episodes
        self.num_rollouts = num_rollouts
        self.ucb_coef = ucb_coef
        self.reset_tree = reset_tree
        self.shared_hidden_dims = shared_hidden_dims
        self.policy_hidden_dims = policy_hidden_dims
        self.value_hidden_dims = value_hidden_dims
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.e_coef = e_coef
        self.device = device
        self.seed = seed
        self.log = log
        self.log_freq = log_freq
        self.name = name

        # Extract environment properties.
        self.obs_dim = env.observation_space.shape[0]
        self.num_actions = env.action_space.n
        self.num_objectives = env.reward_space.shape[0]
        self.mcts_env = None

        # Setup model.
        self.model = Network(self.obs_dim,
                             self.num_objectives,
                             self.num_actions,
                             shared_hidden_dims,
                             policy_hidden_dims,
                             value_hidden_dims,
                             )

        # Set the random number generators.
        self.np_generator = np.random.default_rng(self.seed)
        self.torch_generator = torch.Generator(device=self.device)
        self.torch_generator.manual_seed(self.seed)

        # Set the buffer and tree.
        self.buffer = ReplayBuffer()
        self.tree = None

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # Setup model optimiser.
        self.global_step = 0  # Global step counter.

    def config(self):
        """Get the configuration of the agent."""
        return {
            "num_episodes": self.num_episodes,
            "num_rollouts": self.num_rollouts,
            "ucb_coef": self.ucb_coef,
            "reset_tree": self.reset_tree,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "lr": self.lr,
            "e_coef": self.e_coef,
            "seed": self.seed,
            "log": self.log,
            "log_freq": self.log_freq,
            "name": self.name,
        }

    def create_dataloader(self):
        """Create a dataloader from the replay buffer."""
        dataset = create_dataset(self.buffer)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)
        return dataloader

    def train(self):
        """Train the model from a dataset of MCTS trajectories."""
        self.model.train()  # Set the model to training mode.
        dataloader = self.create_dataloader()  # Create a dataloader.

        for epoch in range(self.epochs):  # Do supervised learning epochs.
            log_dict = {
                "epoch": epoch,
                "policy_loss": 0,
                "value_loss": 0,
                "entropy_loss": 0,
                "loss": 0,
            }
            for minibatch in dataloader:
                self.optimizer.zero_grad()
                policy, value = self.model(minibatch.state)
                policy_loss = self.model.policy_loss(policy, minibatch.policy)
                value_loss = F.kl_div(value, minibatch.value)  # TODO: Check log space and order.
                entropy_loss = self.model.entropy_loss(policy)
                loss = policy_loss + value_loss + self.e_coef * entropy_loss
                loss.backward()
                self.optimizer.step()

                log_dict["policy_loss"] += policy_loss.item()
                log_dict["value_loss"] += value_loss.item()
                log_dict["entropy_loss"] += entropy_loss.item()
                log_dict["loss"] += loss.item()

            if self.log:
                wandb.log(log_dict)

            log_str = f"Epoch {epoch} - Policy loss: {log_dict['policy_loss']} - "
            log_str += f"Value loss: {log_dict['value_loss']} - "
            log_str += f"Entropy loss: {log_dict['entropy_loss']} - "
            log_str += f"Loss: {log_dict['loss']}"
            print(log_str)

        self.eval()

    def _ucb_action_selection(self, current_node: Node) -> Action:
        """Compute the action according to the upper confidence bound for a node."""
        q_values = current_node.compute_q_values(self.gamma)
        prior_logits = current_node.children_prior_logits
        visits = current_node.children_visits
        values = q_values + self.ucb_coef * prior_logits * np.sqrt(np.sum(visits)) / (1 + visits)
        utilities = [self.u_func(vec) for vec in values]
        return np.argmax(utilities)

    def _select(self, current_node: Node) -> Tuple[Node, Action, State, np.ndarray, bool]:
        """Perform the selection step of AlphaZero. This uses an action-selection mechanism, usually UCB."""
        done = False
        while not done:
            action = self._ucb_action_selection(current_node)
            next_state, reward, terminated, truncated, info = self.mcts_env.step(action)
            done = terminated or truncated
            current_node.children_visits[action] += 1
            if action in current_node.children:
                current_node = current_node.children[action]
            else:
                break
        return current_node, action, next_state, reward, done

    def _expand(self, current_node: Node, action: Action, next_state: State, reward: np.ndarray) -> Action:
        """Perform the expansion step of AlphaZero."""
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        prior_logits, value = self.model(tensor_state)
        valid_actions = np.ones(self.num_actions, dtype=bool)  # Assume all actions are valid.
        current_node = current_node.expand(action=action,
                                           next_state_emb=tensor_state,
                                           reward=reward,
                                           value=value.to("cpu").detach().numpy(),
                                           children_prior_logits=prior_logits.to("cpu").detach().numpy(),
                                           valid_actions=valid_actions)
        return current_node

    def _backup(self, current_node: Node):
        """Perform the backup step of AlphaZero."""
        while current_node.parent is not None:
            current_node = current_node.parent
            current_node.children_values = current_node.compute_q_values(self.gamma)
            a_star = np.argmax([self.u_func(vec) for vec in current_node.children_values])
            current_node.value = current_node.children_values[a_star]

    def _instantiate_tree_from_root(self, root_state: State):
        """Initializes tree state at search root."""
        prior_logits, value = self.model(torch.tensor(root_state, dtype=torch.float32))
        root_valid_actions = np.ones(self.num_actions, dtype=bool)
        tensor_state = torch.tensor(root_state, dtype=torch.float32)
        self.tree = Tree(num_objectives=self.num_objectives,
                         root_state_emb=tensor_state,
                         root_value=value.to("cpu").detach().numpy(),
                         root_children_prior_logits=prior_logits.to("cpu").detach().numpy(),
                         root_valid_actions=root_valid_actions)

    def mcts(self):
        """Perform Monte Carlo Tree Search to get the policy."""
        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, action, next_state, reward, done = self._select(current_node)
            if not done:
                current_node = self._expand(current_node, action, next_state, reward)
            self._backup(current_node)
        print(f'Final tree depth: {self.tree.tree_depth()}')
        print(f'{self.tree.root.children_visits}')
        return self.tree.compute_policy()

    def collect_episodes(self):
        """Collect episodes using MCTS."""
        self.model.eval()  # Set the model to evaluation mode.
        for _ in range(self.num_episodes):
            state, _ = self.env.reset()
            self._instantiate_tree_from_root(state)
            terminated = False
            truncated = False
            while not (terminated or truncated):
                mcts_policy = self.mcts()
                print('policy', mcts_policy)
                action = self.np_generator.choice(self.num_actions, p=mcts_policy)
                next_state, reward, terminated, truncated, info = self.env.step(action)

                if truncated:
                    tensor_state = torch.tensor(next_state, dtype=torch.float32)
                    value_pred = self.model.get_value(tensor_state)  # Bootstrap when truncated.
                    reward += self.gamma * value_pred.to("cpu").detach().numpy()
                    terminated = True

                self.buffer.add(Transition(state, action, next_state, reward, terminated), mcts_policy)
                state = next_state

                if self.reset_tree:  # Update the tree.
                    self._instantiate_tree_from_root(state)
                else:
                    self.tree.advance(action)

    def eval(self):
        """Evaluate the agent."""
        self.model.eval()  # Set the model to evaluation mode.
        rewards = np.zeros((self.num_rollouts, self.num_objectives))
        for rollout in range(self.num_rollouts):
            state, _ = self.env.reset()
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action = self.model.select_action(state)
                state, reward, terminated, truncated, _ = self.env.step(action)
                rewards[rollout] += reward

        eval_reward = np.mean(rewards, axis=0)
        eval_utility = self.u_func.from_returns(torch.tensor(rewards))
        if self.log:
            wandb.log({"eval_reward": eval_reward,
                       "eval_utility": eval_utility})
        return eval_reward, eval_utility

    def save_model(self, path: str):
        """Save the model to a file."""
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: str):
        """Load the model from a file."""
        self.model.load_state_dict(torch.load(path))

    def save_buffer(self, path: str):
        """Save the buffer to a file."""
        torch.save(self.buffer, path)

    def load_buffer(self, path: str):
        """Load the buffer from a file."""
        self.buffer = torch.load(path)
