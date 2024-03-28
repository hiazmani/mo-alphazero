import wandb
from dataclasses import asdict
from typing import Optional
from mo_alphazero.utils.custom_types import RolloutResults, TrainResults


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

            # Define train metrics.
            wandb.define_metric('epoch')
            wandb.define_metric('train/loss', step_metric='epoch')
            wandb.define_metric('train/loss', step_metric='epoch')
            wandb.define_metric('train/loss', step_metric='epoch')
            wandb.define_metric('train/loss', step_metric='epoch')

            # Define checkpoint metrics.
            wandb.define_metric('checkpoint')
            wandb.define_metric('mcts/eu', step_metric='checkpoint')
            wandb.define_metric('mcts/neu', step_metric='checkpoint')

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

    def print_log(self, msg: str):
        """Print a log message."""
        if self.use_prints:
            print(msg)

    def wandb_log(self, metrics: dict):
        """Log metrics to wandb."""
        if self.use_wandb:
            wandb.log(metrics)

    def log_train(self, train_results: list[TrainResults]):
        """Log the training results."""
        for train_result in train_results:
            log_dict = {f'train/{k}'if k != 'epoch' else k: v for k, v in asdict(train_result).items()}
            loss_str = [f'{key}: {value:.2f}' for key, value in log_dict.items() if key != 'epoch']
            loss_str = ' | '.join(loss_str)
            self.print_log(f'Epoch {train_result.epoch} | {loss_str}')
            self.wandb_log(log_dict)

    def log_checkpoint(self, rollout_results: RolloutResults):
        """Log the checkpoint."""
        log_str = f'Checkpoint {rollout_results.chkpt} | EU: {rollout_results.eu:.2f} | NEU: {rollout_results.neu:.2f}'
        log_dict = {
            'checkpoint': rollout_results.chkpt,
            'mcts/eu': rollout_results.eu,
            'mcts/neu': rollout_results.neu,
        }
        self.print_log(log_str)
        self.wandb_log(log_dict)
