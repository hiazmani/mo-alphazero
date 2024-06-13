import numpy as np

from omegaconf import DictConfig, OmegaConf

from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utility.functions import make_dot_product, make_leontief, make_cobb_douglas


def make_u(u_config: DictConfig, min_vec: np.ndarray, max_vec: np.ndarray) -> UtilityFunction:
    """Make a utility function from a specific name."""
    if u_config.u_name == 'dot_product':
        np_dot_product, torch_dot_product = make_dot_product(u_config.coefficients)
        f = UtilityFunction(
            u_func_np=np_dot_product,
            u_func_torch=torch_dot_product,
            min_vec=min_vec,
            max_vec=max_vec,
            u_config=OmegaConf.to_container(u_config, resolve=True),
        )
    elif u_config.u_name == 'leontief':
        np_leontief, torch_leontief = make_leontief(
            coefficients=u_config.coefficients,
            offset=u_config.offset,
            scale=u_config.scale,
        )
        f = UtilityFunction(
            u_func_np=np_leontief,
            u_func_torch=torch_leontief,
            min_vec=min_vec,
            max_vec=max_vec,
            u_config=OmegaConf.to_container(u_config, resolve=True),
        )
    elif u_config.u_name == 'cobb_douglas':
        np_cobb_douglas, torch_cobb_douglas = make_cobb_douglas(u_config.coefficients)
        f = UtilityFunction(
            u_func_np=np_cobb_douglas,
            u_func_torch=torch_cobb_douglas,
            min_vec=min_vec,
            max_vec=max_vec,
            u_config=OmegaConf.to_container(u_config, resolve=True),
        )
    else:
        raise NotImplementedError
    return f
