import numpy as np

from omegaconf import OmegaConf

from mo_alphazero.utility import make_u
from mo_alphazero.utility.utility_function import UtilityFunction

DST_FRONT = np.array([
    [1.0, -1.0],
    [2.0, -3.0],
    [3.0, -5.0],
    [5.0, -7.0],
    [8.0, -8.0],
    [16.0, -9.0],
    [24.0, -13.0],
    [50.0, -14.0],
    [74.0, -17.0],
    [124.0, -19.0]
])


def utility_ranking(u_func: UtilityFunction):
    """Compute utility ranking."""
    utilities = u_func(DST_FRONT)
    ranks = np.argsort(utilities)[::-1]
    for rank in ranks:
        print(f'{rank + 1}: {DST_FRONT[rank]} - {utilities[rank]}')


if __name__ == '__main__':
    u_config = {
        'u_type': 'leontief',
        'u_name': 'leontief_dst',
        'coefficients': [2, 8],
        'offset': [0.0, 50.0],
        'scale': 1.0
    }
    u_config = OmegaConf.create(u_config)
    min_vec = np.array([1, -19])
    max_vec = np.array([124, -1])

    u_f = make_u(u_config, min_vec, max_vec)
    utility_ranking(u_f)
