import numpy as np

from mo_alphazero.environments.analytical_mdps import MDP, CategoricalMDP, NormalMDP, RFMDP
from typing import Optional


def sparsify_transitions(
        transitions: np.ndarray,
        sparsity: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None
) -> np.ndarray:
    """Randomly set a fraction of the transitions to zero."""
    if sparsity is None:
        return transitions
    if rng is None:
        rng = np.random.default_rng(seed)

    num_states = transitions.shape[-1]
    indexes = np.broadcast_to(np.arange(num_states), transitions.shape)
    permuted = rng.permuted(indexes, axis=-1)
    cutoff_idx = np.ceil(sparsity * num_states)
    mask = np.zeros(transitions.shape, dtype=bool)
    mask[..., permuted < cutoff_idx] = True

    sparse_transitions = transitions * mask
    sparse_transitions /= transitions.sum(axis=-1, keepdims=True)
    return sparse_transitions


def generate_acyclic_transition_matrix(
        num_states: int,
        num_actions: int,
        terminal_states: np.ndarray,
        sparsity: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None,
):
    if rng is None:
        rng = np.random.default_rng(seed)

    if terminal_states is None:
        terminal_states = np.array([num_states - 1])

    transitions = np.zeros((num_states, num_actions, num_states))
    for state in range(num_states - 1):
        probs = rng.dirichlet(np.ones(num_states - state - 1))
        transitions[state, 0, state + 1:] = probs

    transitions = sparsify_transitions(transitions=transitions, sparsity=sparsity, rng=rng)

    transitions[terminal_states] = 0
    transitions[terminal_states, :, terminal_states] = 1
    return transitions


def generate_transition_matrix(
        num_states: int,
        num_actions: int,
        terminal_states: np.ndarray,
        sparsity: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None
):
    if rng is None:
        rng = np.random.default_rng(seed)

    if terminal_states is None:
        terminal_states = np.array([num_states - 1])

    transitions = rng.dirichlet(np.ones(num_states), size=(num_states, num_actions))
    transitions = sparsify_transitions(transitions=transitions, sparsity=sparsity, rng=rng)

    transitions[terminal_states] = 0
    transitions[terminal_states, :, terminal_states] = 1
    return transitions


def generate_rewards(
        num_states: int,
        num_actions: int,
        num_objectives: int,
        reward_type: str = "deterministic",
        min_reward: float | np.ndarray = -10,
        max_reward: float | np.ndarray = 10,
        num_choices: Optional[int] = None,
        terminal_states: np.ndarray = None,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng(seed)

    if reward_type == 'deterministic':
        rewards = rng.uniform(min_reward, max_reward, size=(num_states, num_actions, num_states, num_objectives))
        rewards[terminal_states] = 0
        rewards = np.around(rewards, decimals=1)
        return rewards
    elif reward_type == 'categorical':
        assert num_choices is not None, "Number of choices must be specified for categorical rewards."
        reward_shape = (num_states, num_actions, num_states, num_choices, num_objectives)
        reward_vectors = rng.uniform(min_reward, max_reward, size=reward_shape)
        reward_vectors[terminal_states] = 0
        reward_vectors = np.around(reward_vectors, decimals=1)
        reward_distributions = rng.dirichlet(np.ones(num_choices), size=reward_shape[:-2])
        return reward_vectors, reward_distributions
    elif reward_type == 'normal':
        reward_means = rng.uniform(min_reward, max_reward, size=(num_states, num_actions, num_states, num_objectives))
        reward_covs = rng.uniform(0, 1, size=(num_states, num_actions, num_states, num_objectives, num_objectives))
        reward_covs = np.matmul(reward_covs, reward_covs.swapaxes(-2, -1))
        eigenvals = np.linalg.eigvals(reward_covs)
        assert np.all(eigenvals > 0), "Covariance matrices must be positive definite."
        return reward_means, reward_covs
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")


def generate_mdp(
        num_states: int,
        num_actions: int,
        num_objectives: int,
        transition_type: str = "general",
        reward_type: str = "deterministic",
        min_reward: float | np.ndarray = -10,
        max_reward: float | np.ndarray = 10,
        num_choices: Optional[int] = None,
        terminal_states: np.ndarray = None,
        sparsity: Optional[float] = None,
        seed: Optional[int] = None,
) -> MDP | CategoricalMDP | NormalMDP:
    rng = np.random.default_rng(seed)

    if transition_type == 'general':
        transitions = generate_transition_matrix(
            num_states=num_states,
            num_actions=num_actions,
            terminal_states=terminal_states,
            sparsity=sparsity,
            rng=rng,
        )
    elif transition_type == 'acyclic':
        transitions = generate_acyclic_transition_matrix(
            num_states=num_states,
            num_actions=num_actions,
            terminal_states=terminal_states,
            sparsity=sparsity,
            rng=rng,
        )
    else:
        raise ValueError(f"Unknown transition type: {transition_type}")

    reward_tuple = generate_rewards(
        num_states=num_states,
        num_actions=num_actions,
        num_objectives=num_objectives,
        reward_type=reward_type,
        min_reward=min_reward,
        max_reward=max_reward,
        num_choices=num_choices,
        rng=rng,
    )
    if reward_type == 'deterministic':
        rewards = reward_tuple
        return MDP(transition=transitions, reward=rewards, terminal_states=terminal_states, seed=seed)
    elif reward_type == 'categorical':
        reward_vectors, reward_distributions = reward_tuple
        return CategoricalMDP(
            transition=transitions,
            reward_distributions=reward_distributions,
            reward_vectors=reward_vectors,
            terminal_states=terminal_states,
            seed=seed,
        )
    elif reward_type == 'normal':
        reward_mean, reward_cov = reward_tuple
        return NormalMDP(
            transition=transitions,
            reward_mean=reward_mean,
            reward_cov=reward_cov,
            terminal_states=terminal_states,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")


if __name__ == "__main__":
    num_states = 5
    num_actions = 1
    num_objectives = 2
    min_reward = np.zeros(num_objectives)
    max_reward = np.ones(num_objectives)
    terminal_states = np.array([num_states - 1])
    mc = generate_mdp(
        num_states=num_states,
        num_actions=num_actions,
        num_objectives=num_objectives,
        transition_type="general",
        reward_type="normal",
        min_reward=min_reward,
        max_reward=max_reward,
        terminal_states=terminal_states,
        sparsity=0.1,
    )
