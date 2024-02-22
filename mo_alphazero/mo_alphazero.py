import torch
import wandb
import gymnasium as gym
import numpy as np
import torch.nn.functional as F

from copy import deepcopy
from typing import Tuple, Dict
from torch.utils.data import DataLoader

from mo_alphazero.custom_types import Sample, State, Action, Vector, Policy, Transition
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.data.sample_dataset import create_dataset
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.networks.network import Network
from mo_alphazero.tree import Tree, Node


class MOAlphaZero:
    """A multi-objective AlphaZero agent that uses a distributional critic."""

    def __init__(self,
                 env: gym.Env,
                 num_objectives: int,
                 gamma: float,
                 u_func: UtilityFunction,
                 num_episodes: int = 100,
                 keep_iters: int = 5,
                 real_frac: float = 0.5,
                 real_frac_decay: float = 1.0,
                 num_rollouts: int = 1000,
                 add_dirichlet_noise: bool = True,
                 dirichlet_weight: float = 0.25,  # TODO: Try 2.5 rule of thumb is 10 / branching factor
                 puct_coef: float = 3.0,
                 temp: float = 1.0,
                 reset_tree: bool = True,
                 shared_hidden_dims: Tuple[int, ...] = (64, 64),
                 policy_hidden_dims: Tuple[int, ...] = (64,),  # Two layers.
                 value_hidden_dims: Tuple[int, ...] = (64,),  # Two layers.
                 batch_size: int = 32,
                 epochs: int = 2,  # TODO: Hendrik does one.
                 lr: float = 0.0001,
                 v_coef: float = 0.5,
                 e_coef: float = 0.0,
                 device: str = "cpu",
                 seed: int = 42,
                 log: bool = False,
                 log_freq: int = 100,
                 name='MOAlphaZero',
                 ):
        self.env = env
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.u_func = u_func
        self.num_episodes = num_episodes
        self.num_rollouts = num_rollouts
        self.add_dirichlet_noise = add_dirichlet_noise
        self.dirichlet_weight = dirichlet_weight
        self.puct_coef = puct_coef
        self.temp = temp
        self.reset_tree = reset_tree
        self.shared_hidden_dims = shared_hidden_dims
        self.policy_hidden_dims = policy_hidden_dims
        self.value_hidden_dims = value_hidden_dims
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.v_coef = v_coef
        self.e_coef = e_coef
        self.device = device
        self.seed = seed
        self.log = log
        self.log_freq = log_freq
        self.name = name

        # Extract environment properties.
        self.obs_dim = env.observation_space.shape[0]
        assert isinstance(env.action_space, gym.spaces.Discrete)
        self.num_actions = env.action_space.n
        self.mcts_env = None

        # Setup model.
        self.model = Network(self.obs_dim,
                             self.num_objectives,
                             self.num_actions,
                             shared_hidden_dims,
                             policy_hidden_dims,
                             value_hidden_dims)

        # Set the random number generators.
        self.np_generator = np.random.default_rng(self.seed)
        self.torch_generator = torch.Generator(device=self.device)
        self.torch_generator.manual_seed(self.seed)

        # Set the buffer and tree.
        self.keep_iters = keep_iters
        self.real_frac = real_frac
        self.real_frac_decay = real_frac_decay
        self.buffer = ReplayBuffer(num_objectives=num_objectives,
                                   gamma=gamma,
                                   keep_iters=keep_iters,
                                   real_frac=real_frac,
                                   real_frac_decay=real_frac_decay)
        self.tree = None

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # Setup model optimiser.
        self.global_step = 0  # Global step counter.

    def config(self) -> Dict:
        """Get the config of the algorithm."""
        return {
            'num_objectives': self.num_objectives,
            'gamma': self.gamma,
            'num_episodes': self.num_episodes,
            'keep_iters': self.keep_iters,
            'real_frac': self.real_frac,
            'real_frac_decay': self.real_frac_decay,
            'num_rollouts': self.num_rollouts,
            'add_dirichlet_noise': self.add_dirichlet_noise,
            'dirichlet_weight': self.dirichlet_weight,
            'puct_coef': self.puct_coef,
            'temp': self.temp,
            'reset_tree': self.reset_tree,
            'shared_hidden_dims': self.shared_hidden_dims,
            'policy_hidden_dims': self.policy_hidden_dims,
            'value_hidden_dims': self.value_hidden_dims,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'lr': self.lr,
            'v_coef': self.v_coef,
            'e_coef': self.e_coef,
            'device': self.device,
            'seed': self.seed,
            'log': self.log,
            'log_freq': self.log_freq,
            'name': self.name,
        }

    def setup_wandb(self):
        """Setup wandb."""
        if self.log:
            wandb.init(project="mo-alphazero",
                       name=self.name,
                       config=self.config())

    def create_dataloader(self) -> DataLoader:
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
            for states, policies, values in dataloader:
                pred_log_policies, pred_values = self.model(states)
                pred_policies = torch.exp(pred_log_policies)
                policy_loss = -torch.mean(torch.sum(pred_log_policies * policies, dim=1))
                value_loss = F.mse_loss(pred_values, values)
                entropy_loss = torch.mean(torch.sum(pred_policies * pred_log_policies, dim=1))
                loss = policy_loss + self.v_coef * value_loss + self.e_coef * entropy_loss
                self.optimizer.zero_grad()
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

        return self.eval()

    def _bootstrap(self, reward: Vector, next_state: State) -> Vector:
        """Bootstrap the value prediction when the episode is truncated."""
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        value_pred = self.model.get_value(tensor_state).to("cpu").detach().numpy()
        return reward + self.gamma * value_pred

    def _puct_action_selection(self, current_node: Node) -> Action:
        """Compute the action according to the PUCT action selection mechanism."""
        q_values = current_node.compute_q_values(self.gamma)
        prior_probs = np.exp(current_node.children_prior_logits)
        prior_probs = prior_probs / np.sum(prior_probs)
        visits = current_node.children_visits
        q_utilities = self.u_func(q_values, normalise=True)
        values = q_utilities + self.puct_coef * prior_probs * np.sqrt(np.sum(visits)) / (1 + visits)
        return np.argmax(values)

    def _select(self, current_node: Node) -> Tuple[Node, Action, State, Vector, bool, bool, bool]:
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
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        if terminated:
            prior_logits = np.zeros(self.num_actions)
            value = np.zeros(self.num_objectives)
        else:
            prior_logits, value = self.model(tensor_state)
            prior_logits = prior_logits.to("cpu").detach().numpy()
            value = value.to("cpu").detach().numpy()

        valid_actions = np.ones(self.num_actions, dtype=bool)  # Assume all actions are valid.
        current_node = current_node.expand(action=action,
                                           next_state_emb=tensor_state,
                                           reward=reward,
                                           value=value,
                                           children_prior_logits=prior_logits,
                                           valid_actions=valid_actions)
        return current_node

    def _backup(self, current_node: Node):
        """Perform the backup step of AlphaZero."""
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

    def _instantiate_tree_from_root(self, root_state: State):
        """Initializes tree state at search root."""
        tensor_state = torch.tensor(root_state, dtype=torch.float32)
        prior_logits, value = self.model(tensor_state)
        prior_logits = prior_logits.to("cpu").detach().numpy()
        value = value.to("cpu").detach().numpy()
        root_valid_actions = np.ones(self.num_actions, dtype=bool)
        if self.add_dirichlet_noise:
            dirichlet_noise = self.np_generator.dirichlet(self.dirichlet_weight * np.ones(self.num_actions))
            prior_logits = (1 - self.dirichlet_weight) * prior_logits + self.dirichlet_weight * dirichlet_noise
        self.tree = Tree(num_objectives=self.num_objectives,
                         temp=self.temp,
                         root_state_emb=tensor_state,
                         root_value=value,
                         root_children_prior_logits=prior_logits,
                         root_valid_actions=root_valid_actions)

    def mcts(self) -> Tuple[Policy, Vector]:
        """Perform Monte Carlo Tree Search to get the policy."""
        for rollout in range(self.num_rollouts):
            self.mcts_env = deepcopy(self.env)
            current_node = self.tree.root
            current_node, action, next_state, reward, terminated, truncated, to_expand = self._select(current_node)
            if to_expand:
                current_node = self._expand(current_node, action, next_state, reward, terminated, truncated)
            self._backup(current_node)
        return self.tree.return_results()

    def collect_episodes(self):
        """Collect episodes using MCTS."""
        self.model.eval()  # Set the model to evaluation mode.
        self.buffer.init_new_buffer()  # Initialise a new replay buffer.
        with torch.no_grad():
            for i in range(1, self.num_episodes + 1):
                print(f"Collecting episode {i}...")
                state, _ = self.env.reset()
                self._instantiate_tree_from_root(state)
                while 1:
                    mcts_policy, mcts_value = self.mcts()
                    action = self.np_generator.choice(self.num_actions, p=mcts_policy)
                    next_state, reward, terminated, truncated, info = self.env.step(action)

                    transition = Transition(state, reward, mcts_value, mcts_policy, terminated, truncated)
                    self.buffer.add(transition)

                    if terminated or truncated:
                        break

                    state = next_state

                    if self.reset_tree:  # Update the tree.
                        self._instantiate_tree_from_root(state)
                    else:
                        self.tree.advance(action)

                discounted_reward = info['episode']['r']
                print(f"Episode {i} discounted reward: {discounted_reward}")

    def eval(self, search: bool = False) -> np.ndarray:
        """Evaluate the agent."""
        self.model.eval()  # Set the model to evaluation mode.
        rewards = []

        with torch.no_grad():
            for _ in range(self.num_episodes):
                state, _ = self.env.reset()
                self._instantiate_tree_from_root(state)
                while 1:
                    if search:
                        policy = self.mcts()
                    else:
                        policy_logprobs = self.model.get_policy(torch.tensor(state, dtype=torch.float32))
                        policy = torch.exp(policy_logprobs).to("cpu").detach().numpy()

                    action = self.np_generator.choice(self.num_actions, p=policy)
                    next_state, reward, terminated, truncated, info = self.env.step(action)
                    if truncated or terminated:
                        break

                    state = next_state

                    if search and not self.reset_tree:  # Update the tree.
                        self.tree.advance(action)
                    else:
                        self._instantiate_tree_from_root(state)

                rewards.append(info['episode']['r'])

        expected_utility = self.u_func.from_returns(np.array(rewards))
        if self.log:
            wandb.log({"eval/expected_utility": expected_utility})
        return expected_utility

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
