import torch
import wandb
import os
import gymnasium as gym
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from copy import deepcopy
from typing import Optional
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

from mo_alphazero.custom_types import State, Action, Vector, Policy, Transition, Episode
from mo_alphazero.data.replay_buffer import ReplayBuffer
from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.networks import setup_network
from mo_alphazero.tree import Tree, Node


class MOAlphaZero:
    """A multi-objective AlphaZero agent that uses a distributional critic."""

    def __init__(self,
                 env: gym.Env,
                 num_objectives: int,
                 gamma: float,
                 network_config: DictConfig,
                 u_func: UtilityFunction,
                 num_episodes: int = 5,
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
                 batch_size: int = 32,
                 epochs: int = 2,
                 lr: float = 0.0001,
                 l2_reg: float = 1e-4,
                 grad_clip: float = 1.0,
                 v_coef: float = 0.5,
                 e_coef: float = 0.0,
                 eval_episodes: int = 5,
                 eval_search: bool = False,
                 device: str = "cpu",
                 seed: int = 42,
                 log: bool = False,
                 checkpoint_dir: str = "checkpoints",
                 buffer_dir: str = "replay_buffers",
                 wandb_project_name: str = "MO-AlphaZero",
                 wandb_entity: Optional[str] = None,
                 wandb_mode: str = "online",
                 name: str = 'MOAlphaZero',
                 uid: Optional[str] = None,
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
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.l2_reg = l2_reg
        self.grad_clip = grad_clip
        self.v_coef = v_coef
        self.e_coef = e_coef
        self.eval_episodes = eval_episodes
        self.eval_search = eval_search
        self.device = device
        self.seed = seed
        self.log = log
        self.wandb_project_name = wandb_project_name
        self.wandb_entity = wandb_entity
        self.wandb_mode = wandb_mode
        self.name = name
        self.uid = uid if uid is not None else name

        # Setup directories.
        self.checkpoint_dir = os.path.join(checkpoint_dir, uid)
        self.buffer_dir = os.path.join(buffer_dir, uid)

        # Extract environment properties.
        self.obs_dim = env.observation_space.shape[0]
        assert isinstance(env.action_space, gym.spaces.Discrete)
        self.num_actions = env.action_space.n
        self.mcts_env = None

        # Setup model.
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.curr_chkpt = 0
        self.model = setup_network(self.obs_dim, self.num_objectives, self.num_actions, network_config)

        # Set the random number generators.
        self.np_generator = np.random.default_rng(self.seed)
        self.torch_generator = torch.Generator(device=self.device)
        self.torch_generator.manual_seed(self.seed)

        # Set the buffer and tree.
        self.keep_iters = keep_iters
        self.real_frac = real_frac
        self.real_frac_decay = real_frac_decay
        os.makedirs(self.buffer_dir, exist_ok=True)
        self.buffer = ReplayBuffer(num_objectives=self.num_objectives,
                                   gamma=self.gamma,
                                   keep_iters=self.keep_iters,
                                   real_frac=self.real_frac,
                                   real_frac_decay=self.real_frac_decay,
                                   buffer_dir=self.buffer_dir)
        self.tree = None

        if self.q_transform == "identity":
            self.calc_q_utilities = lambda x: self._calc_q_utilities(x, normalise=False)
        elif self.q_transform == "normalised":
            self.calc_q_utilities = lambda x: self._calc_q_utilities(x, normalise=True)
        elif self.q_transform == "muzero":
            self.calc_q_utilities = self._muzero_q_utilities
        else:
            raise ValueError(f"Unknown q_transform: {self.q_transform}")

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=l2_reg)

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
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'lr': self.lr,
            'l2_reg': self.l2_reg,
            'grad_clip': self.grad_clip,
            'v_coef': self.v_coef,
            'e_coef': self.e_coef,
            'eval_episodes': self.eval_episodes,
            'eval_search': self.eval_search,
            'device': self.device,
            'seed': self.seed,
            'log': self.log,
            'checkpoint_dir': self.checkpoint_dir,
            'buffer_dir': self.buffer_dir,
            'wandb_project_name': self.wandb_project_name,
            'wandb_entity': self.wandb_entity,
            'wandb_mode': self.wandb_mode,
            'name': self.name,
            'uid': self.uid,
        }
        return {**exp_config, **u_config, **net_config}

    def setup_wandb(self):
        """Setup wandb."""
        if self.log:
            wandb.init(
                project=self.wandb_project_name,
                entity=self.wandb_entity,
                config=self.config(),
                name=self.name,
                mode=self.wandb_mode,
            )

    def _create_dataloader(self) -> DataLoader:
        """Create a dataloader from the replay buffer."""
        dataset = self.buffer.load_tensor_dataset(self.curr_chkpt)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=self.torch_generator)
        return dataloader

    def train(self):
        """Train the model from a dataset of MCTS trajectories."""
        self.model.train()  # Set the model to training mode.
        self.model.to(self.device)  # Move the model to the device.
        dataloader = self._create_dataloader()  # Create a dataloader.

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
                pred_log_policies, pred_values = self.model(states, accrued_rewards)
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

            if self.log:
                wandb.log(log_dict)

            log_str = f"Epoch {epoch} - Policy loss: {log_dict['policy_loss']} - "
            log_str += f"Value loss: {log_dict['value_loss']} - "
            log_str += f"Entropy loss: {log_dict['entropy_loss']} - "
            log_str += f"Loss: {log_dict['loss']}"
            print(log_str)

        self.curr_chkpt += 1
        self.save_model()
        eu, neu = self.eval(search=self.eval_search)
        print(f'Model {self.curr_chkpt} - Expected Utility: {eu} - Normalised Expected Utility: {neu}')

    def prior_policy(self, state: State, accrued_reward: Vector) -> tuple[Policy, Vector]:
        """Compute the policy and value using the model."""
        tensor_state = torch.tensor(state, dtype=torch.float32)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        policy_logprobs, value = self.model(tensor_state, tensor_ar)
        policy = torch.exp(policy_logprobs).to("cpu").detach().numpy()
        return policy, value.to("cpu").detach().numpy()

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
        q_values = current_node.compute_q_values()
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
        tensor_state = torch.tensor(next_state, dtype=torch.float32)
        accrued_reward = current_node.accrued_reward + reward * (self.gamma ** current_node.depth)
        tensor_ar = torch.tensor(accrued_reward, dtype=torch.float32)
        if terminated:
            prior_logits = np.zeros(self.num_actions)
            value = np.zeros(self.num_objectives)
        else:
            prior_logits, value = self.model(tensor_state, tensor_ar)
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

    def mcts_policy(self) -> tuple[Policy, Vector]:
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

    def _collect_episode(self, search: bool = True) -> tuple[Episode, State, Vector]:
        transitions = []
        state, accrued_reward, timestep = self._reset_env()
        self._instantiate_tree_from_root(state, accrued_reward)

        while 1:
            if search:
                policy, value = self.mcts_policy()
            else:
                policy, value = self.prior_policy(state, accrued_reward)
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

            if terminated or truncated:
                break

            if self.reset_tree:  # Update the tree.
                self._instantiate_tree_from_root(state, accrued_reward)
            else:
                self.tree.advance(action)

        return transitions, state, accrued_reward

    def collect_episodes(self):
        """Collect episodes using MCTS."""
        self.model.eval()  # Set the model to evaluation mode.
        self.load_model()

        with torch.no_grad():
            for i in range(1, self.num_episodes + 1):
                print(f"Collecting episode {i}...")
                episode_transitions, last_state, total_return = self._collect_episode(search=True)
                if episode_transitions[-1].truncated:
                    episode_transitions[-1].value = self._bootstrap(episode_transitions[-1].reward,
                                                                    last_state,
                                                                    total_return)
                self.buffer.add(episode_transitions)
                print(f"Episode {i} discounted reward: {total_return}")

        self.buffer.save_to_tensor_dataset(self.curr_chkpt)

    def eval(self, search: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the agent."""
        self.model.eval()  # Set the model to evaluation mode.
        total_returns = []

        with torch.no_grad():
            for i in range(1, self.eval_episodes + 1):
                print(f'Evaluating episode {i}...')
                episode_transitions, last_state, total_return = self._collect_episode(search=search)
                total_returns.append(total_return)

        total_returns = np.array(total_returns)
        expected_utility = self.u_func.from_returns(total_returns)
        norm_expected_utility = self.u_func.from_returns(total_returns, normalise=True)

        if self.log:
            wandb.log({
                "eval/expected_utility": expected_utility,
                "eval/norm_expected_utility": norm_expected_utility
            })
        return expected_utility, norm_expected_utility

    def save_model(self):
        """Save the model to a file."""
        path = os.path.join(self.checkpoint_dir, f'chkpt_{self.curr_chkpt}.pt')
        chkpt = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }
        torch.save(chkpt, path)

    def load_model(self, chkpt: Optional[int] = None):
        """Load the model from a file."""
        checkpoints = []
        for f_name in os.listdir(self.checkpoint_dir):
            if f_name.endswith('.pt'):
                checkpoint_id = int(f_name.split('_')[-1].split('.')[0])
                checkpoints.append((f_name, checkpoint_id))

        if not checkpoints:
            print('Initialising model from scratch.')
            return

        chkpts = sorted(checkpoints, key=lambda x: x[1])
        last_chkpt_f, last_chkpt = chkpts[-1]

        if chkpt is None:
            if last_chkpt > self.curr_chkpt:
                chkpt_f = os.path.join(self.checkpoint_dir, last_chkpt_f)
            else:
                print('No newer model available.')
                return
        else:
            chkpt_exists = False
            for f_name, chkpt_id in chkpts:
                if chkpt_id == chkpt:
                    chkpt_f = os.path.join(self.checkpoint_dir, f_name)
                    chkpt_exists = True
                    break
            if not chkpt_exists:
                print(f'Checkpoint {chkpt} does not exist.')
                return

        # Load model and optimizer state
        print(f'Loading model from {chkpt_f}')
        self.curr_chkpt = last_chkpt  # Update the current checkpoint.
        chkpt = torch.load(chkpt_f)
        self.model.load_state_dict(chkpt['model'])
        self.optimizer.load_state_dict(chkpt['optimizer'])
