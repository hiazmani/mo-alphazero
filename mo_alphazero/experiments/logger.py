import wandb
import time
import random
import datetime
import numpy as np

from omegaconf import OmegaConf
from dataclasses import asdict
from typing import Optional
from mo_alphazero.utils.custom_types import RolloutResults, TrainResults, ScalarTrainResults, VecTrainResults, \
    DistTrainResults


class Logger:
    def __init__(
            self,
            use_prints: bool = False,
            decimals: int = 2,
            use_wandb: bool = False,
            exp_name: str = "MO-AlphaZero",
            wandb_project_name: str = "MO-AlphaZero",
            wandb_entity: Optional[str] = None,
            wandb_mode: str = "online",
            group_name: Optional[str] = None,
    ):
        self.use_prints = use_prints
        self.decimals = decimals
        self.use_wandb = use_wandb
        self.exp_name = exp_name
        self.wandb_project_name = wandb_project_name
        self.wandb_entity = wandb_entity
        self.wandb_mode = wandb_mode
        self.group_name = group_name

        self.initialised_train_metrics = False
        self.start_time = None
        self.stop_time = None

    def _init_train_metrics(self, metrics: dict):
        """Initialise the training metrics."""
        wandb.define_metric('epoch')
        for key, value in metrics.items():
            if key.startswith('train/'):
                wandb.define_metric(key, step_metric='epoch')
        self.initialised_train_metrics = True

    def init(self, config):
        """Initialise wandb."""
        if self.use_wandb:
            wandb.init(
                project=self.wandb_project_name,
                entity=self.wandb_entity,
                config=config,
                name=self.exp_name,
                mode=self.wandb_mode,
                group=self.group_name,
            )

            # Define rollout metrics.
            wandb.define_metric('iter')
            wandb.define_metric('mcts/eu', step_metric='iter')
            wandb.define_metric('mcts/neu', step_metric='iter')
            # New metrics
            wandb.define_metric('mcts/std_u', step_metric='iter')
            wandb.define_metric('mcts/vec_u_0', step_metric='iter')
            wandb.define_metric('mcts/vec_u_1', step_metric='iter')
            wandb.define_metric('mcts/vec_u_2', step_metric='iter')

        self.print_log(OmegaConf.to_yaml(config, resolve=True))
        self.start_time = time.time()
        self.print_log(f'Experiment: {self.exp_name} - Start: {datetime.datetime.now()}')

    # def finish(
    #         self,
    #         mcts: Optional[RolloutResults] = None,
    #         prior: Optional[RolloutResults] = None,
    #         greedy: Optional[RolloutResults] = None
    # ):
    #     """Close wandb."""
    #     if self.use_wandb:
    #         if mcts is not None:
    #             wandb.run.summary['mcts_eu'] = mcts.eu
    #             wandb.run.summary['mcts_neu'] = mcts.neu
    #         if prior is not None:
    #             wandb.run.summary['prior_eu'] = prior.eu
    #             wandb.run.summary['prior_neu'] = prior.neu
    #         if greedy is not None:
    #             wandb.run.summary['greedy_eu'] = greedy.eu
    #             wandb.run.summary['greedy_neu'] = greedy.neu
    #         wandb.finish()
    #     self.stop_time = time.time()
    #     self.log_eval_rollouts(mcts, prior, greedy)
    #     self.print_log(f'Experiment duration: {self.stop_time - self.start_time:.2f} s')

    def finish(
        self,
        mcts: Optional[RolloutResults] = None,
        prior: Optional[RolloutResults] = None,
        greedy: Optional[RolloutResults] = None
    ):
        """Close wandb."""
        if self.use_wandb:
            if mcts is not None:
                wandb.run.summary['mcts_eu'] = mcts.eu
                wandb.run.summary['mcts_neu'] = mcts.neu
                # NEW:
                wandb.run.summary['mcts_std_u'] = mcts.std_u
            if prior is not None:
                wandb.run.summary['prior_eu'] = prior.eu
                wandb.run.summary['prior_neu'] = prior.neu
                # NEW:
                wandb.run.summary['prior_std_u'] = prior.std_u
            if greedy is not None:
                wandb.run.summary['greedy_eu'] = greedy.eu
                wandb.run.summary['greedy_neu'] = greedy.neu
                # NEW:
                wandb.run.summary['greedy_std_u'] = greedy.std_u

        self.stop_time = time.time()
        self.log_eval_rollouts(mcts, prior, greedy)

        if self.use_wandb:
            wandb.finish()

        self.print_log(f'Experiment duration: {self.stop_time - self.start_time:.2f} s')



    def print_log(self, msg: str):
        """Print a log message."""
        if self.use_prints:
            print(msg)

    def wandb_log(self, metrics: dict):
        """Log metrics to wandb."""
        if self.use_wandb:
            if not self.initialised_train_metrics:
                self._init_train_metrics(metrics)
            while True:
                try:
                    wandb.log(metrics)
                    break
                except wandb.Error as e:
                    print(f"wandb got error {e}")
                    time.sleep(random.randint(10, 100))

    def log_train(self, train_results: list[TrainResults]):
        """Log the training results."""
        for train_result in train_results:
            log_dict = {}
            log_str = []

            for key, value in asdict(train_result).items():
                if key == 'epoch':
                    log_dict[key] = value
                else:
                    log_dict[f'train/{key}'] = value
                    if isinstance(value, float):
                        value = round(value, self.decimals)
                    else:
                        value = str(np.around(value, decimals=self.decimals))
                    log_str.append(f'{key}: {value}')

            log_str = ' | '.join(log_str)
            self.print_log(f'Epoch {train_result.epoch} | {log_str}')
            self.wandb_log(log_dict)

    def log_rollouts(self, iteration: int, rollout_results: RolloutResults):
        """Log the rollouts."""
        vec = np.asarray(rollout_results.vector)
        log_str = (
            f'Iteration {iteration} | EU: {rollout_results.eu:.2f} | '
            f'NEU: {rollout_results.neu:.2f} | STD_U: {rollout_results.std_u:.2f} | '
            f'VEC_U: {np.around(vec, decimals=self.decimals)}'
        )
        self.print_log(log_str)

        # Build the metrics dict
        log_dict = {
            'iter': iteration,
            'mcts/eu': rollout_results.eu,
            'mcts/neu': rollout_results.neu,
            'mcts/std_u': rollout_results.std_u,
        }
        # Log per-dimension means for vector return
        for i in range(min(3, len(vec))):  # adjust if objectives != 3
            log_dict[f'mcts/vec_u_{i}'] = vec[i]

        # Histogram of per-episode utilities (if available)
        if self.use_wandb and rollout_results.utilities is not None:
            try:
                log_dict['mcts/utility_hist'] = wandb.Histogram(rollout_results.utilities)
            except Exception as e:
                # Keep logging robust even if histogram creation fails
                self.print_log(f'Warning: failed to log utility histogram: {e}')

        self.wandb_log(log_dict)

    # def log_rollouts(self, iteration: int, rollout_results: RolloutResults):
    #     """Log the rollouts."""
    #     log_str = f'Iteration {iteration} | EU: {rollout_results.eu:.2f} | NEU: {rollout_results.neu:.2f} | STD_U: {rollout_results.std_u:.2f} | VEC_U: {np.around(rollout_results.vector, decimals=self.decimals)}'
    #     log_dict = {
    #         'iter': iteration,
    #         'mcts/eu': rollout_results.eu,
    #         'mcts/neu': rollout_results.neu,
    #         'mcts/std_u': rollout_results.std_u,
    #         'mcts/vec_u': rollout_results.vector,
    #     }
    #     self.print_log(log_str)
    #     self.wandb_log(log_dict)

    # def log_eval_rollouts(
    #         self,
    #         mcts: Optional[RolloutResults] = None,
    #         prior: Optional[RolloutResults] = None,
    #         greedy: Optional[RolloutResults] = None,
    # ):
    #     """Log the evaluation rollouts."""
    #     for name, rollout in zip(['MCTS', 'Prior', 'Greedy'], [mcts, prior, greedy]):
    #         if rollout is not None:
    #             log_str = f'{name} | EU: {rollout.eu:.2f} | NEU: {rollout.neu:.2f} | STD_U: {rollout.std_u:.2f} | VEC_U: {np.around(rollout.vector, decimals=self.decimals)}'
    #             self.print_log(log_str)

    def log_eval_rollouts(
        self,
        mcts: Optional[RolloutResults] = None,
        prior: Optional[RolloutResults] = None,
        greedy: Optional[RolloutResults] = None,
    ):
        """Log the evaluation rollouts."""
        triples = [('MCTS', mcts), ('Prior', prior), ('Greedy', greedy)]
        for name, rollout in triples:
            if rollout is None:
                continue

            vec = np.asarray(rollout.vector)
            log_str = (
                f'{name} | EU: {rollout.eu:.2f} | NEU: {rollout.neu:.2f} | '
                f'STD_U: {rollout.std_u:.2f} | VEC_U: {np.around(vec, decimals=self.decimals)}'
            )
            self.print_log(log_str)

            if self.use_wandb:
                tag = name.lower()  # mcts/prior/greedy
                log_dict = {
                    f'eval/{tag}/eu': rollout.eu,
                    f'eval/{tag}/neu': rollout.neu,
                    f'eval/{tag}/std_u': rollout.std_u,
                }
                for i in range(min(3, len(vec))):
                    log_dict[f'eval/{tag}/vec_u_{i}'] = vec[i]

                # Histogram of per-episode utilities (if available)
                if rollout.utilities is not None:
                    try:
                        log_dict[f'eval/{tag}/utility_hist'] = wandb.Histogram(rollout.utilities)
                    except Exception as e:
                        self.print_log(f'Warning: failed to log eval utility histogram for {name}: {e}')

                self.wandb_log(log_dict)

