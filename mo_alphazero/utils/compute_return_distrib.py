import numpy as np
from mo_alphazero.utils.generate_mdp import generate_acyclic_mdp
from mo_alphazero.environments.analytical_mdps import MDP, CategoricalMDP


def compute_mixture_distribution(categoricals: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the mixture distribution of a set of categorical distributions.
    """
    assert len(categoricals) == len(weights)
    pass


def compute_return_distrib_deterministic(mdp: MDP) -> tuple[list[np.ndarray], list[np.ndarray]]:
    return_vecs = [np.zeros((1, mdp.num_objectives))]
    return_distribs = [np.ones(1)]

    for state in reversed(range(mdp.num_states - 1)):
        state_rewards = mdp.reward[state, 0, state + 1:]
        probs = mdp.transition[state, 0, state + 1:]
        state_returns = []
        state_distrib = []
        assert len(state_rewards) == len(return_vecs) == len(probs) == len(return_distribs)

        for reward, next_returns, prob, next_distrib in zip(state_rewards, return_vecs, probs, return_distribs):
            returns = reward + mdp.gamma * next_returns
            distrib = prob * next_distrib
            state_returns.append(returns)
            state_distrib.append(distrib)

        return_vecs.insert(0, np.concatenate(state_returns))
        return_distribs.insert(0, np.concatenate(state_distrib))

    return return_vecs, return_distribs


def compute_return_distrib_categorical(mdp: CategoricalMDP) -> tuple[list[np.ndarray], list[np.ndarray]]:
    return_vecs = [np.zeros((1, mdp.num_objectives))]
    return_distribs = [np.ones((1, 1))]

    for state in reversed(range(mdp.num_states - 1)):
        reward_vecs = mdp.reward_vectors[state, 0, state + 1:]
        reward_distribs = mdp.reward_distributions[state, 0, state + 1:]
        probs = mdp.transition[state, 0, state + 1:]
        state_returns = []
        state_distrib = []
        assert len(reward_vecs) == len(reward_distribs) == len(return_vecs) == len(probs) == len(return_distribs)

        for reward_vecs, distrib, next_returns, prob, next_distrib in zip(reward_vecs, reward_distribs, return_vecs,
                                                                          probs, return_distribs):
            returns = reward_vecs[:, None] + mdp.gamma * next_returns
            distrib = prob * distrib[:, None] * next_distrib
            state_returns.append(np.reshape(returns, (-1, mdp.num_objectives)))
            state_distrib.append(distrib.flatten())

        returns = np.concatenate(state_returns)
        distribs = np.concatenate(state_distrib)
        assert returns.shape[:-1] == distribs.shape
        assert np.isclose(distribs.sum(), 1)
        return_vecs.insert(0, returns)
        return_distribs.insert(0, distribs)

    return return_vecs, return_distribs


def compute_return_distrib(mdp: MDP | CategoricalMDP) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    This function is only guaranteed to work for acyclic MDPs with a single action.
    """
    if mdp.reward_type == 'deterministic':
        return compute_return_distrib_deterministic(mdp)
    elif mdp.reward_type == 'categorical':
        return compute_return_distrib_categorical(mdp)
    else:
        raise ValueError(f"Unknown reward type {mdp.reward_type}.")


def get_state_return(mdp: MDP | CategoricalMDP, state: int) -> np.ndarray:
    return_vec = np.zeros(mdp.num_objectives)
    done = False
    while not done:
        state, reward, done, _, _ = mdp.step_from_state(state, 0)
        return_vec += mdp.gamma * reward
    return return_vec


def check_return_distrib(
        return_vecs: list[np.ndarray],
        return_distribs: list[np.ndarray],
        mdp: MDP | CategoricalMDP,
        num_samples: int = 10000,
        threshold: float = 1e-2
):
    if not mdp.reward_type in ['deterministic', 'categorical']:
        raise ValueError(f"Reward type {mdp.reward_type} is not supported.")

    kl_divs = []

    for state, (state_returns, state_distrib) in enumerate(zip(return_vecs, return_distribs)):
        empirical_distrib = np.zeros(state_distrib.shape)
        for _ in range(num_samples):
            state_return = get_state_return(mdp, state)
            closest_vec_idx = np.argmin([np.linalg.norm(state_return - vec) for vec in state_returns])
            if not np.all(np.isclose(state_returns[closest_vec_idx], state_return)):
                print(f"State {state} return {state_return} not in return vecs {state_returns}.")
            else:
                empirical_distrib[closest_vec_idx] += 1

        empirical_distrib /= num_samples

        # Smoothen zeros for KL divergence
        epsilon = 1 / num_samples
        state_distrib = (state_distrib + epsilon) / (1 + epsilon * len(state_distrib))
        empirical_distrib = (empirical_distrib + epsilon) / (1 + epsilon * len(empirical_distrib))
        kl_div = np.sum(state_distrib * np.log(state_distrib / empirical_distrib))
        kl_divs.append(kl_div)
        assert kl_div < threshold, f"State {state} KL divergence {kl_div} exceeds threshold {threshold}."

    return kl_divs


if __name__ == '__main__':
    num_states = 5
    num_actions = 1
    num_objectives = 2
    mdp = generate_acyclic_mdp(
        num_states=num_states,
        num_actions=num_actions,
        num_objectives=num_objectives,
        reward_type='categorical',
        num_choices=4,
        seed=1,
    )
    return_vecs, return_distrib = compute_return_distrib(mdp)
    print([x.shape for x in return_vecs])
    kl_divs = check_return_distrib(return_vecs, return_distrib, mdp)
    print(kl_divs)
