import uuid
import multiprocessing

from omegaconf import DictConfig, OmegaConf
from mo_alphazero.agents import init_agent
from mo_alphazero.experiments.logger import Logger
from mo_alphazero.experiments.parser import get_run_parser
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.experiments.run_experiment import init_logger
from mo_alphazero.utils.custom_types import RolloutResults, TrainResults


def run_finetune(config: DictConfig):
    """Run an experiment with a single worker."""
    exp_id = str(uuid.uuid4())
    agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    logger = init_logger(config)
    logger.init(agent.config())
    agent.load_checkpoint(config.finetuning.checkpoint)

    for i in range(config.experiment.num_train_iters):
        rollout_results = agent.collect_episodes(config.finetuning.finetune_type)
        logger.log_rollouts(i, rollout_results)
        train_results = agent.train()
        logger.log_train(train_results)
        if i % config.experiment.checkpoint_freq == 0:
            agent.save_checkpoint()

    results = {}
    for eval_type in config.experiment.evals:
        results[eval_type] = agent.eval(policy_type=eval_type, eval_episodes=config.experiment.eval_episodes)
    logger.finish(**results)

