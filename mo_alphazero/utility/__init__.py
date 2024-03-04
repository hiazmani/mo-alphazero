import numpy as np

from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utility.functions import make_dot_product


def make_u(u_name: str, min_vec: np.ndarray, max_vec: np.ndarray) -> UtilityFunction:
    """Make a utility function from a specific name."""
    if u_name.startswith('dp'):
        coefficients = u_name.split('_')
        coefficients = [float(c) for c in coefficients[1:]]
        np_dot_product, torch_dot_product = make_dot_product(coefficients)
        f = UtilityFunction(u_func_np=np_dot_product,
                            u_func_torch=torch_dot_product,
                            min_vec=min_vec,
                            max_vec=max_vec,
                            u_name=u_name)
        return f
    else:
        raise NotImplementedError
