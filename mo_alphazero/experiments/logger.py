import wandb
from typing import Optional
from mo_alphazero.custom_types import RolloutResults, TrainResults


class Logger:
    def __init__(
            self,
            use_prints: bool = False,
            use_wandb: bool = False,
            exp_name: str = "MO-AlphaZero",
            wandb_project_name: str = "MO-AlphaZero",
            wandb_entity: Optional[str] = None,
            wandb_mode: str = "online",
    ):
        self.use_prints = use_prints
        self.use_wandb = use_wandb
        self.exp_name = exp_name
        self.wandb_project_name = wandb_project_name
        self.wandb_entity = wandb_entity
        self.wandb_mode = wandb_mode

    def init(self, config):
        """Initialise wandb."""
        if self.use_wandb:
            wandb.init(
                project=self.wandb_project_name,
                entity=self.wandb_entity,
                config=config,
                name=self.exp_name,
                mode=self.wandb_mode,
            )

    def finish(self,
               mcts_results: Optional[RolloutResults] = None,
               prior_results: Optional[RolloutResults] = None,
               greedy_results: Optional[RolloutResults] = None):
        """Close wandb."""
        if self.use_wandb:
            if mcts_results is not None:
                wandb.run.summary['mcts_eu'] = mcts_results.eu
                wandb.run.summary['mcts_neu'] = mcts_results.neu
            if prior_results is not None:
                wandb.run.summary['prior_eu'] = prior_results.eu
                wandb.run.summary['prior_neu'] = prior_results.neu
            if greedy_results is not None:
                wandb.run.summary['greedy_eu'] = greedy_results.eu
                wandb.run.summary['greedy_neu'] = greedy_results.neu
            wandb.finish()

    def log_checkpoint(self, chkpt: int, rollout_results: RolloutResults, train_results: TrainResults):
        """Log the checkpoint."""
        if self.use_wandb:
            wandb.log({
                'eu': rollout_results.eu,
                'neu': rollout_results.neu,
                **train_results
            })

        if self.use_prints:
            loss_str = [f'{key}: {value:.2f}' for key, value in train_results.items()]
            loss_str = ' | '.join(loss_str)
            print(f'Checkpoint {chkpt}:')
            print(f'↪ EU: {rollout_results.eu:.2f}, NEU: {rollout_results.neu:.2f}')
            print(f'↪ {loss_str}')
