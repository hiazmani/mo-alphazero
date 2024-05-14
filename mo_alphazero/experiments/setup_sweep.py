import os
import time
import wandb

from omegaconf import DictConfig, OmegaConf

from mo_alphazero.experiments.parser import get_sweep_parser
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.utils.search_utils import calc_num_experiments


def add_params_layers(config: dict) -> dict:
    assert type(config) == dict
    new_config = {}
    for key, value in config.items():
        if type(value) == dict:
            if len(value.keys()) == 1 and "values" in value:
                new_config[key] = value
            else:
                new_config[key] = add_params_layers(value)
        else:
            new_config[key] = {"value": value}
    return {"parameters": new_config}


def merge_configs(config: DictConfig, sweep_config: DictConfig) -> dict:
    """Merge the base config with the sweep config."""
    merged_config = OmegaConf.merge(config, sweep_config.parameters)
    merged_config = OmegaConf.to_container(merged_config, resolve=True)
    sweep_config.parameters = add_params_layers(merged_config)["parameters"]
    return OmegaConf.to_container(sweep_config, resolve=True)


def create_sweep(config: DictConfig, sweep_config: DictConfig, logger_config: DictConfig) -> str:
    """Create a sweep and return its ID."""
    sweep_wandb_config = merge_configs(config, sweep_config)
    sweep_id = wandb.sweep(
        sweep=sweep_wandb_config,
        project=logger_config.wandb_project_name,
        entity=logger_config.wandb_entity
    )
    return sweep_id


def save_sweep_id(sweep_config: DictConfig, sweep_id: str, sweep_dir='./sweeps'):
    """Save the sweep ID to the config file."""
    sweep_name = sweep_config.name
    sweep_path = os.path.join(sweep_dir, f"{sweep_name}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    os.makedirs(sweep_dir, exist_ok=True)
    with open(sweep_path, 'w') as f:
        f.write(sweep_id)
    print('Sweep ID saved to:', sweep_path)


if __name__ == "__main__":
    parser = get_sweep_parser()
    args = parser.parse_args()
    config = load_config(args)
    del config.experiment  # This is not part of the sweep config.
    logger_config = config.pop('logger')  # This is not part of the sweep config.
    num_experiments = calc_num_experiments(config)
    sweep_config = config.pop('hyperparams')
    sweep_id = create_sweep(config, sweep_config, logger_config)
    print(f"Sweep ID: {sweep_id} - Needs {num_experiments} runs.")
    save_sweep_id(sweep_config, sweep_id)
