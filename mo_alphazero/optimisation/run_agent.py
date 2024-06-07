import wandb

from typing import Any
from functools import partial
from omegaconf import OmegaConf, DictConfig

from mo_alphazero.experiments.parser import get_agent_runner_parser
from mo_alphazero.experiments.load_config import load_parts, override_config
from mo_alphazero.experiments.run_experiment import run_experiment


def run_hp_search(exp_config: DictConfig) -> Any:
    """Simple function to extract the config and run the experiment."""
    run = wandb.init()
    config = OmegaConf.merge(OmegaConf.create(dict(run.config)), exp_config)
    config.logger.use_wandb = True  # Always use wandb for hyperparameter search.
    return run_experiment(config)


def run_agent(exp_config: DictConfig, sweep_id: str, run_forever: bool = True):
    """Run an agent for a sweep."""
    agent_fun = partial(run_hp_search, exp_config)
    if run_forever:
        while True:
            wandb.agent(
                sweep_id,
                function=agent_fun,
                project=exp_config.logger.wandb_project_name,
                entity=exp_config.logger.wandb_entity,
                count=1,
            )
    else:
        wandb.agent(
            sweep_id,
            function=agent_fun,
            project=exp_config.logger.wandb_project_name,
            entity=exp_config.logger.wandb_entity,
            count=1,
        )


if __name__ == "__main__":
    parser = get_agent_runner_parser()
    args = parser.parse_args()
    exp_config = load_parts(['experiment', 'logger'], args)
    exp_config = override_config(exp_config, args)
    run_agent(exp_config, args.sweep_id, args.run_forever)
