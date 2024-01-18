from mo_alphazero.utility.utility_function import UtilityFunction
from mo_alphazero.utility.functions import sum_func_np, sum_func_torch, make_obj


def make_u(func_name: str) -> UtilityFunction:
    """Make a utility function from a specific name."""
    if func_name == 'sum':
        f = UtilityFunction(u_func_np=sum_func_np,
                            u_func_b_np=sum_func_np,
                            u_func_bb_np=sum_func_np,
                            u_func_torch=sum_func_torch,
                            u_func_b_torch=sum_func_torch,
                            u_func_bb_torch=sum_func_torch,
                            u_name='sum')
        return f
    if func_name.startswith('obj'):
        obj = int(func_name.split('_')[1])
        f, f_b, f_bb = make_obj(obj)
        f = UtilityFunction(u_func_np=f,
                            u_func_b_np=f_b,
                            u_func_bb_np=f_bb,
                            u_func_torch=f,
                            u_func_b_torch=f_b,
                            u_func_bb_torch=f_bb,
                            u_name=f'obj_{obj}')
        return f
    else:
        raise NotImplementedError
