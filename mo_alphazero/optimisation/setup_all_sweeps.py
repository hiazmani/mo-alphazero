from collections import namedtuple

from mo_alphazero.optimisation.setup_sweep import create_sweep
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.utils.search_utils import calc_num_experiments


def setup_all_sweeps(default_params: dict, agent_combos: list[dict]) -> list:
    sweeps = []

    for agent_combo in agent_combos:
        args = default_params.copy()
        args.update(agent_combo)
        args = namedtuple("Args", args.keys())(*args.values())
        config = load_config(args)
        num_experiments = calc_num_experiments(config)
        sweep_config = config.pop('hyperparams')
        logger_config = config.pop('logger')
        sweep_id = create_sweep(config, sweep_config, logger_config)
        sweeps.append((sweep_id, num_experiments))

    for sweep_id, num_experiments in sweeps:
        print(f"Sweep ID: {sweep_id} - Needs {num_experiments} runs.")

    print(f'For easy copy and pasting...')

    for sweep_id, _ in sweeps:
        print(sweep_id)
    return sweeps


if __name__ == '__main__':
    default_params = {
        'config_dir': '../configs',
        'experiment': 'hpc_synchronous',
        'logger': 'base',
        'utility_function': 'linear_samegame',
        'environment': 'samegame',
        'buffer': 'base',
        'override_config': None,
    }
    agent_combos = [
        {'agent': 'scalar_mo_az', 'hyperparams': 'scalar_mo_az', 'network': 'scalar'},
        {'agent': 'scalar_mo_gz', 'hyperparams': 'scalar_mo_gz', 'network': 'scalar'},
        {'agent': 'dist_mo_az', 'hyperparams': 'dist_mo_az', 'network': 'wgan'},
        {'agent': 'dist_mo_gz', 'hyperparams': 'dist_mo_gz', 'network': 'wgan'},
    ]

    sweep_ids = setup_all_sweeps(default_params, agent_combos)
    print(sweep_ids)
