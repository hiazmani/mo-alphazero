import wandb

from typing import Any
from omegaconf import OmegaConf

from mo_alphazero.experiments.parser import get_hp_search_parser
from mo_alphazero.experiments.run_experiment import run_experiment


def run_hp_search() -> Any:
    """Simple function to extract the config and run the experiment."""
    run = wandb.init()
    config = OmegaConf.create(dict(run.config))
    return run_experiment(config)


def hp_search(project: str, sweep_id: str, entity: str):
    """Run an agent for a sweep."""
    wandb.agent(
        sweep_id,
        function=lambda: run_hp_search(),
        project=project,
        entity=entity,
        count=1,
    )


if __name__ == "__main__":
    parser = get_hp_search_parser()
    args = parser.parse_args()
    hp_search(args.project, args.sweep_id, args.entity)
