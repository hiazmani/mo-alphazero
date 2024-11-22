import numpy as np

from typing import Optional

from mo_alphazero.analysis.evals import kl_categoricals, kolmogorov_smirnov_2samp_marginals
from mo_alphazero.utils.generate_mdp import generate_mdp
from mo_alphazero.environments.analytical_mdps import MDP, CategoricalMDP, NormalMDP


def sample_from_mixture(means: np.ndarray, covs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    idx = np.random.choice(len(weights), p=weights)
    return np.random.multivariate_normal(means[idx], covs[idx])


def compute_return_distrib_deterministic(mdp: MDP) -> tuple[list[np.ndarray], list[np.ndarray]]:
    return_vecs = [np.zeros((1, mdp.num_objectives))]
    return_distribs = [np.ones(1)]

    for state in reversed(range(mdp.num_states - 1)):
        state_rewards = mdp.reward[state, 0, state + 1:]
        state_probs = mdp.transition[state, 0, state + 1:]
        state_returns = []
        state_distrib = []
        assert len(state_rewards) == len(return_vecs) == len(state_probs) == len(return_distribs)

        for reward, next_returns, next_distrib, prob in zip(state_rewards, return_vecs, return_distribs, state_probs):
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
        state_reward_vecs = mdp.reward_vectors[state, 0, state + 1:]
        state_reward_distribs = mdp.reward_distributions[state, 0, state + 1:]
        state_probs = mdp.transition[state, 0, state + 1:]
        state_returns = []
        state_distrib = []
        assert len(state_reward_vecs) == len(state_reward_distribs) == len(state_probs) == len(return_vecs) == len(
            return_distribs)

        for reward_vecs, distrib, next_returns, next_distrib, prob in zip(state_reward_vecs, state_reward_distribs,
                                                                          return_vecs, return_distribs, state_probs):
            returns = reward_vecs[:, None] + mdp.gamma * next_returns
            distrib = prob * distrib[:, None] * next_distrib
            state_returns.append(np.reshape(returns, (-1, mdp.num_objectives)))
            state_distrib.append(distrib.flatten())

        state_returns = np.concatenate(state_returns)
        state_distrib = np.concatenate(state_distrib)
        assert state_returns.shape[:-1] == state_distrib.shape
        assert np.isclose(state_distrib.sum(), 1), f"State distrib sum {state_distrib.sum()} not close to 1."
        return_vecs.insert(0, state_returns)
        return_distribs.insert(0, state_distrib)

    return return_vecs, return_distribs


def compute_return_distrib_normal(mdp: NormalMDP) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    return_means = [np.zeros((1, mdp.num_objectives))]
    return_covs = [np.zeros((1, mdp.num_objectives, mdp.num_objectives))]
    return_mixtures = [np.ones(1)]

    for state in reversed(range(mdp.num_states - 1)):
        state_reward_means = mdp.reward_mean[state, 0, state + 1:]
        state_reward_covs = mdp.reward_cov[state, 0, state + 1:]
        state_probs = mdp.transition[state, 0, state + 1:]
        mixture_means = []
        mixture_covs = []
        mixture_distrib = []
        assert len(state_reward_means) == len(state_reward_covs) == len(state_probs) == len(return_means) == len(
            return_covs)
        tpl = (state_reward_means, state_reward_covs, return_means, return_covs, return_mixtures, state_probs)
        for reward_mean, reward_cov, return_mean, return_cov, return_mixture, prob in zip(*tpl):
            mean = reward_mean + mdp.gamma * return_mean
            cov = reward_cov + mdp.gamma ** 2 * return_cov
            distrib = prob * return_mixture
            mixture_means.append(mean)
            mixture_covs.append(cov)
            mixture_distrib.append(distrib)

        mixture_means = np.concatenate(mixture_means)
        mixture_covs = np.concatenate(mixture_covs)
        mixture_distrib = np.concatenate(mixture_distrib)
        assert len(mixture_means) == len(mixture_covs) == len(mixture_distrib)
        assert np.isclose(mixture_distrib.sum(), 1), f"Mixture distrib sum {mixture_distrib.sum()} not close to 1."
        return_means.insert(0, mixture_means)
        return_covs.insert(0, mixture_covs)
        return_mixtures.insert(0, mixture_distrib)

    return return_means, return_covs, return_mixtures


def compute_return_distrib(
        mdp: MDP | CategoricalMDP | NormalMDP
) -> tuple[list[np.ndarray], list[np.ndarray]] | tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    This function is only guaranteed to work for acyclic MDPs with a single action.
    """
    if mdp.reward_type == 'deterministic':
        return compute_return_distrib_deterministic(mdp)
    elif mdp.reward_type == 'categorical':
        return compute_return_distrib_categorical(mdp)
    elif mdp.reward_type == 'normal':
        return compute_return_distrib_normal(mdp)
    else:
        raise ValueError(f"Unknown reward type {mdp.reward_type}.")


def get_state_return(mdp: MDP | CategoricalMDP | NormalMDP, state: int) -> np.ndarray:
    return_vec = np.zeros(mdp.num_objectives)
    done = False
    while not done:
        state, reward, done, _, _ = mdp.step_from_state(state, 0)
        return_vec += mdp.gamma * reward
    return return_vec


def check_normal_return_distrib(
        mdp: NormalMDP,
        return_means: list[np.ndarray],
        return_covs: list[np.ndarray],
        return_mixtures: list[np.ndarray],
        thresholds: dict[str, float],
        num_samples: int = 10000,
) -> tuple[bool, str]:
    if not mdp.reward_type == 'normal':
        raise ValueError(f"Reward type {mdp.reward_type} is not supported.")

    mse_res = []
    ks_res = []

    for state, (mean, cov, mixture) in list(enumerate(zip(return_means, return_covs, return_mixtures)))[:-1]:
        true_samples = [sample_from_mixture(mean, cov, mixture) for _ in range(num_samples)]
        true_mean = np.sum(mixture[:, None] * mean, axis=0)
        env_samples = [get_state_return(mdp, state) for _ in range(num_samples)]
        env_mean = np.mean(env_samples, axis=0)

        mse = np.mean((true_mean - env_mean) ** 2)
        ks = kolmogorov_smirnov_2samp_marginals(np.array(true_samples), np.array(env_samples))
        mse_res.append(mse)
        ks_res.append(ks)

    success = np.all(np.array(mse_res) < thresholds['mse']) and np.all(np.array(ks_res) < thresholds['ks'])
    return success, f'MSEs: {mse_res} - KS statistics: {ks_res}'


def check_discrete_return_distrib(
        mdp: MDP | CategoricalMDP,
        return_vecs: list[np.ndarray],
        return_distribs: list[np.ndarray],
        thresholds: dict[str, float],
        num_samples: int = 10000,
) -> tuple[bool, str]:
    if not mdp.reward_type in ['deterministic', 'categorical']:
        raise ValueError(f"Reward type {mdp.reward_type} is not supported.")

    kl_divs = []

    for state, (state_returns, state_distrib) in enumerate(zip(return_vecs, return_distribs)):
        empirical_distrib = np.zeros(state_distrib.shape)
        for _ in range(num_samples):
            state_return = get_state_return(mdp, state)
            closest_vec_idx = np.argmin(np.linalg.norm(state_return - state_returns, axis=-1))
            assert np.all(np.isclose(state_returns[closest_vec_idx], state_return)), \
                f"State {state} return {state_return} not close to closest vec {state_returns[closest_vec_idx]}."
            empirical_distrib[closest_vec_idx] += 1

        empirical_distrib /= num_samples

        # Smoothen zeros for KL divergence
        epsilon = 1 / num_samples
        state_distrib = (state_distrib + epsilon) / (1 + epsilon * len(state_distrib))
        empirical_distrib = (empirical_distrib + epsilon) / (1 + epsilon * len(empirical_distrib))
        kl_div = kl_categoricals(state_distrib, empirical_distrib)
        kl_divs.append(kl_div)

    return np.all(np.array(kl_divs) < threshold), f'KL divergences: {kl_divs}'


def check_return_distrib(
        mdp: MDP | CategoricalMDP | NormalMDP,
        thresholds: dict[str, float],
        return_vecs: Optional[list[np.ndarray]] = None,
        return_distribs: Optional[list[np.ndarray]] = None,
        return_means: Optional[list[np.ndarray]] = None,
        return_covs: Optional[list[np.ndarray]] = None,
        return_mixtures: Optional[list[np.ndarray]] = None,
        num_samples: int = 100000,
) -> tuple[bool, str]:
    if mdp.reward_type == 'normal':
        return check_normal_return_distrib(
            mdp=mdp,
            return_means=return_means,
            return_covs=return_covs,
            return_mixtures=return_mixtures,
            thresholds=thresholds,
            num_samples=num_samples,
        )
    elif mdp.reward_type in ['deterministic', 'categorical']:
        return check_discrete_return_distrib(
            mdp=mdp,
            return_vecs=return_vecs,
            return_distribs=return_distribs,
            thresholds=thresholds,
            num_samples=num_samples,
        )
    else:
        raise ValueError(f"Unknown reward type {mdp.reward_type}.")


if __name__ == '__main__':
    num_states = 5
    num_actions = 1
    num_objectives = 2
    mc = generate_mdp(
        num_states=num_states,
        num_actions=num_actions,
        num_objectives=num_objectives,
        transition_type="acyclic",
        reward_type="normal",
        num_choices=3,
        seed=1,
    )
    return_tpl = compute_return_distrib(mc)
    thresholds = {
        'mse': 1e-2,
        'ks': 1e-2,
        'kl': 1e-2,
    }
    if mc.reward_type == 'normal':
        return_means, return_covs, return_mixtures = return_tpl
        success, info = check_return_distrib(
            mc,
            thresholds=thresholds,
            return_means=return_means,
            return_covs=return_covs,
            return_mixtures=return_mixtures,
        )
    else:
        return_vecs, return_distribs, = return_tpl
        success, info = check_return_distrib(
            mc,
            thresholds=thresholds,
            return_vecs=return_vecs,
            return_distribs=return_distribs,
        )
    print(f"Success: {success}")
    always_print = True
    if not success or always_print:
        print(info)
