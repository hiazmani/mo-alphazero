import argparse

import numpy as np
from omegaconf import OmegaConf, DictConfig
from mo_alphazero.experiments.run_experiment import run_experiment
from mo_alphazero.experiments.load_config import load_config


def grid_search(config: DictConfig, exp_id: int, offset: int):
    """Run a grid search."""
    structured_hyperparams = OmegaConf.to_container(config.pop('hyperparams'), resolve=True)
    hyperparams = {}
    for part, params in structured_hyperparams.items():
        hyperparams.update({(part, key): values for key, values in params.items()})

    # Extract and sort the grid which is useful for logging.
    grid = list(hyperparams.items())
    grid = [(key, choices) for key, choices in grid]
    grid = sorted(grid, key=lambda x: x[0])
    grid_shape = tuple([len(v) for k, v in grid])
    print(f'Grid needs {np.prod(grid_shape)} experiments.')

    # Create key values for the experiment.
    idx = np.unravel_index(exp_id + offset - 1, grid_shape)  # Determine the parameter combination from the flat id.
    selected_hyperparams = {}
    for ((part, key), values), i in zip(grid, idx):
        if part not in selected_hyperparams:
            selected_hyperparams[part] = {}
        selected_hyperparams[part][key] = values[i]
    filled_config = OmegaConf.merge(config, selected_hyperparams)

    return run_experiment(filled_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument(
        '--exp_id',
        type=int,
        default=1,
        help='The id of the experiment.'
    )
    parser.add_argument(
        '--offset',
        type=int,
        default=0,
        help='The offset of the experiment.'
    )
    parser.add_argument(
        '--config_dir',
        type=str,
        default='../configs',
        help='The directory containing the config files.'
    )
    parser.add_argument(
        '--experiment',
        type=str,
        default='local',
        help='The config file for the experiment.'
    )
    parser.add_argument(
        '--agent',
        type=str,
        default='scalar_mo_gz',
        help='The config file for the agent.'
    )
    parser.add_argument(
        '--network',
        type=str,
        default='scalar',
        help='The config file for the network.'
    )
    parser.add_argument(
        '--utility_function',
        type=str,
        default='dp_99_01',
        help='The config file for the utility function.'
    )
    parser.add_argument(
        '--environment',
        type=str,
        default='dst',
        help='The config file for the environment.'
    )
    parser.add_argument(
        '--buffer',
        type=str,
        default='base',
        help='The config file for the buffer.'
    )
    parser.add_argument(
        '--logger',
        type=str,
        default='no_log',
        help='The config file for the logger.'
    )
    parser.add_argument(
        '--hyperparams',
        type=str,
        default='scalar_mo_gz',
        help='The config file for the hyperparameters.'
    )
    parser.add_argument(
        '--override_config',
        nargs="+",
        type=str,
        default=[],
        help='Override parameters from the config file.'
    )
    args = parser.parse_args()
    config = load_config(args)
    grid_search(config, args.exp_id, args.offset)
