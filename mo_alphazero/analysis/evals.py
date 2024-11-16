import scipy
import torch
import numpy as np

from typing import Callable


def kl_multivariate_gaussians(
        mean_p: torch.Tensor,
        cov_p: torch.Tensor,
        mean_q: torch.Tensor,
        cov_q: torch.Tensor
) -> float:
    """Compute the KL divergence between two multivariate Gaussians."""
    cov_q_inv = torch.inverse(cov_q)
    mean_diff = mean_q - mean_p
    kl = 0.5 * (
            torch.trace(cov_q_inv @ cov_p) +
            mean_diff @ cov_q_inv @ mean_diff +
            torch.log(torch.det(cov_q) / torch.det(cov_p)) -
            mean_p.shape[0]
    )
    return kl.item()


def kl_categoricals(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute the KL divergence between two multivariate Categorical distributions."""
    kl = torch.sum(p * torch.log(p / q))
    return kl.item()


def total_variation_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute the total variation distance between two distributions.
    This distance is also the Wasserstein distance under the discrete metric.
    """
    return 0.5 * torch.sum(torch.abs(p - q)).item()


def hellinger_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute the Hellinger distance between two distributions."""
    return torch.sqrt(1 - torch.sum(torch.sqrt(p * q))).item()


def kolmogorov_smirnov_1samp_marginals(marginals: list[scipy.stats.rv_continuous], q: torch.Tensor) -> float:
    """Compute the Kolmogorov-Smirnov statistic for a 1-sample test on the marginals of a distribution.
    This statistic computes the maximum difference between the empirical cumulative distribution function and the
    theoretical cumulative distribution function of the marginal distribution.
    """
    q = q.detach().cpu().numpy()
    ks_statistics = []
    for idx, marginal_dist in enumerate(marginals):
        ks_statistic = scipy.stats.kstest(q[:, idx], marginal_dist.cdf)[0]
        ks_statistics.append(ks_statistic)
    return np.mean(ks_statistics)


def kolmogorov_smirnov_2samp_marginals(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute the Kolmogorov-Smirnov statistic for a 2-sample test on the marginals of two distributions.
    This statistic computes the maximum difference between the empirical cumulative distribution functions of the two
    distributions.
    """
    p, q = p.detach().cpu().numpy(), q.detach().cpu().numpy()
    ks_statistics = []
    for idx in range(p.shape[1]):
        ks_statistic = scipy.stats.ks_2samp(p[:, idx], q[:, idx])[0]
        ks_statistics.append(ks_statistic)
    return np.mean(ks_statistics)


def utility_metrics(
        u_funcs: Callable[[torch.Tensor], torch.Tensor],
        p: torch.Tensor | scipy.stats.rv_continuous,
        q: torch.Tensor
) -> tuple[float, float, float, float]:
    """Compute the utility loss between two distributions using a utility function."""
    u_p = u_funcs(p)
    u_q = u_funcs(q)
    abs_dif = torch.abs(u_p - u_q).detach().cpu().numpy()
    res = scipy.stats.describe(abs_dif)
    mean_diff, var_diff, min_diff, max_diff = res.mean, np.sqrt(res.variance), res.minmax[0], res.minmax[1]
    return mean_diff, var_diff, min_diff, max_diff