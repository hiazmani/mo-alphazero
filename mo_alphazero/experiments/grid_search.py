import wandb

from typing import Any
from omegaconf import OmegaConf, DictConfig

from mo_alphazero.experiments.parser import get_hp_search_parser
from mo_alphazero.experiments.load_config import load_parts, override_config
from mo_alphazero.experiments.run_experiment import run_experiment


def run_hp_search(exp_config: DictConfig) -> Any:
    """Simple function to extract the config and run the experiment."""
    run = wandb.init()
    config = OmegaConf.merge(OmegaConf.create(dict(run.config)), exp_config)
    config.logger.use_wandb = True  # Always use wandb for hyperparameter search.
    return run_experiment(config)


def hp_search(exp_config: DictConfig, project: str, sweep_id: str, entity: str):
    """Run an agent for a sweep."""
    wandb.agent(
        sweep_id,
        function=lambda: run_hp_search(exp_config),
        project=project,
        entity=entity,
        count=1,
    )


if __name__ == "__main__":
    parser = get_hp_search_parser()
    args = parser.parse_args()
    exp_config = load_parts(['experiment', 'logger'], args)
    exp_config = override_config(exp_config, args)
    hp_search(exp_config, args.project, args.sweep_id, args.entity)
