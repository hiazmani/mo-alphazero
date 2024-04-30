import wandb

from omegaconf import DictConfig, OmegaConf

from mo_alphazero.experiments.parser import get_hyperparams_parser
from mo_alphazero.experiments.load_config import load_config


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


def create_sweep(config: DictConfig, sweep_config: DictConfig) -> str:
    """Create a sweep and return its ID."""
    sweep_wandb_config = merge_configs(config, sweep_config)
    sweep_id = wandb.sweep(
        sweep=sweep_wandb_config,
        project=config.logger.wandb_project_name,
        entity=config.logger.wandb_entity
    )
    return sweep_id


if __name__ == "__main__":
    parser = get_hyperparams_parser()
    args = parser.parse_args()
    config = load_config(args)
    del config.experiment  # This is not part of the sweep config.
    sweep_config = config.pop('hyperparams')
    sweep_id = create_sweep(config, sweep_config)
    print(f"Sweep ID: {sweep_id}")
