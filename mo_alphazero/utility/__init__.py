import numpy as np

from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utility.functions import make_dot_product, make_leontief, make_cobb_douglas


def make_u(u_name: str, min_vec: np.ndarray, max_vec: np.ndarray) -> UtilityFunction:
    """Make a utility function from a specific name."""
    coefficients = u_name.split('_')
    coefficients = [float(c) for c in coefficients[1:]]

    if u_name.startswith('dp'):
        np_dot_product, torch_dot_product = make_dot_product(coefficients)
        f = UtilityFunction(
            u_func_np=np_dot_product,
            u_func_torch=torch_dot_product,
            min_vec=min_vec,
            max_vec=max_vec,
            u_name=u_name
        )
    elif u_name.startswith('l'):
        np_leontief, torch_leontief = make_leontief(coefficients)
        f = UtilityFunction(
            u_func_np=np_leontief,
            u_func_torch=torch_leontief,
            min_vec=min_vec,
            max_vec=max_vec,
            u_name=u_name
        )
    elif u_name.startswith('cd'):
        np_cobb_douglas, torch_cobb_douglas = make_cobb_douglas(coefficients)
        f = UtilityFunction(
            u_func_np=np_cobb_douglas,
            u_func_torch=torch_cobb_douglas,
            min_vec=min_vec,
            max_vec=max_vec,
            u_name=u_name
        )
    else:
        raise NotImplementedError
    return f
