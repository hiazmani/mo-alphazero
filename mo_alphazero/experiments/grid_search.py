import json
import argparse

import numpy as np
from omegaconf import OmegaConf, DictConfig
from mo_alphazero.experiments.run_experiment import run_experiment


def grid_search(config: DictConfig, exp_id: int, offset: int):
    """Run a grid search."""
    hyperparameters = config.mo_az.pop('hyperparameters')
    hyperparams = OmegaConf.to_container(hyperparameters, resolve=True)

    # Extract and sort the grid which is useful for logging.
    grid = list(hyperparams.items())
    grid = [(key, choices) for key, choices in grid]
    grid = sorted(grid, key=lambda x: x[0])
    grid_shape = tuple([len(v) for k, v in grid])
    print(f'Grid needs {np.prod(grid_shape)} experiments.')

    # Create key values for the experiment.
    idx = np.unravel_index(exp_id + offset - 1, grid_shape)  # Determine the parameter combination from the flat id.
    selected_hyperparams = {key: values[i] for (key, values), i in zip(grid, idx)}
    filled_config = OmegaConf.merge(config, {"mo_az": selected_hyperparams})

    return run_experiment(filled_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument('--config',
                        type=str,
                        default='../configs/hyperparams/dst.yaml',
                        help='The config file for the experiment.')
    parser.add_argument('--exp_id',
                        type=int,
                        default=1,
                        help='The experiment id. This starts at 1 and so needs to be decremented by 1.')
    parser.add_argument('--offset',
                        type=int,
                        default=0,
                        help='The offset for the experiment id.')
    parser.add_argument('--override-config',
                        nargs="+",
                        type=str,
                        default=['experiment.num_workers=1', 'wandb.log=false'],
                        help='Override parameters from the config file.')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = OmegaConf.load(f)

    if args.override_config is not None:
        override_config = OmegaConf.from_cli(args.override_config)
        config = OmegaConf.merge(config, override_config)

    grid_search(config, args.exp_id, args.offset)
