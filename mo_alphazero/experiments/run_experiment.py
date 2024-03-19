import argparse
import random
import torch
import uuid
import math
import multiprocessing
import numpy as np

from omegaconf import DictConfig, OmegaConf
from mo_alphazero.environments import make_env, min_max_vec
from mo_alphazero.mo_alphazero import MOAlphaZero
from mo_alphazero.utility import make_u
from mo_alphazero.experiments.logger import Logger
from mo_alphazero.custom_types import RolloutResults, TrainResults


def generate_exp_name(config: DictConfig) -> str:
    """Generate the experiment name."""
    run_name = f"{config.environment.env_id}_{config.utility_function.u_name}_{config.mo_az.seed}"
    return run_name


def process_results(results: list[RolloutResults]) -> RolloutResults:
    """Process the results from the worker processes."""
    eu = 0
    neu = 0
    num_samples = 0

    for result in results:
        num_samples += result.num_samples
        eu += result.eu * result.num_samples
        neu += result.neu * result.num_samples
    eu /= num_samples
    neu /= num_samples
    return RolloutResults(eu=eu, neu=neu, num_samples=num_samples)


def init_logger(config: DictConfig) -> Logger:
    """Initialise a logger."""
    logger_params = OmegaConf.to_container(config.logger, resolve=True)
    logger = Logger(exp_name=generate_exp_name(config), **logger_params)
    return logger


def init_agent(config: DictConfig, exp_id: str) -> MOAlphaZero:
    """Initialise an MO-AlphaZero agent."""
    # Seeding
    torch.manual_seed(config.mo_az.seed)
    np.random.seed(config.mo_az.seed)
    random.seed(config.mo_az.seed)

    env, num_objectives = make_env(config.environment.env_id, config.environment.gamma, config.environment.args)
    min_vec, max_vec = min_max_vec(config.environment.env_id)
    u_func = make_u(config.utility_function.u_name, min_vec, max_vec)

    # Extract parameters and initialise agent.
    mo_az_params = OmegaConf.to_container(config.mo_az, resolve=True)
    agent = MOAlphaZero(env=env,
                        num_objectives=num_objectives,
                        gamma=config.environment.gamma,
                        network_config=config.network,
                        u_func=u_func,
                        exp_id=exp_id,
                        **mo_az_params,
                        )
    return agent


def run_single_worker(config: DictConfig):
    """Run an experiment with a single worker."""
    exp_id = str(uuid.uuid4())
    agent = init_agent(config, exp_id=exp_id)
    logger = init_logger(config)
    logger.init(agent.config())
    chkpt = agent.checkpointer.load_last_checkpoint()

    for i in range(config.experiment.num_train_iters):
        rollout_results = agent.collect_episodes()
        train_results = agent.train()
        logger.log_checkpoint(chkpt, rollout_results, train_results)
        chkpt = agent.checkpointer.load_last_checkpoint()

    results = {}
    for eval_type in config.experiment.evals:
        results[eval_type] = agent.eval(eval_type)
    logger.finish(**results)


def collector_worker(worker_input: tuple[DictConfig, str, str]) -> RolloutResults:
    """Initialise a collector worker to collect episodes until there is enough training data."""
    config, exp_id, job = worker_input
    total_episodes = config.mo_az.num_episodes
    num_chunks = math.ceil(total_episodes / config.experiment.chunk_size)
    config.mo_az.num_episodes = config.experiment.chunk_size
    agent = init_agent(config, exp_id)
    chkpt = agent.checkpointer.load_last_checkpoint()

    if job == 'fill':
        done = lambda: agent.buffer.get_num_chunks(chkpt) >= num_chunks
    else:
        done = lambda: agent.checkpointer.new_checkpoint_available(search_disk=True)

    res_lst = []
    while not done():
        res = agent.collect_episodes()
        res_lst.append(res)

    return process_results(res_lst)


def train_worker(worker_input: tuple[DictConfig, str, str]) -> TrainResults:
    """Initialise a trainer worker to train the agent."""
    config, exp_id, job = worker_input
    agent = init_agent(config, exp_id)
    agent.checkpointer.load_last_checkpoint()
    return agent.train()


def train_or_wait_worker(worker_input: tuple[DictConfig, str, str]) -> RolloutResults | TrainResults:
    """Initialise a trainer worker to train the agent."""
    config, exp_id, job = worker_input

    if job == 'train':
        return train_worker(worker_input)
    else:
        return collector_worker(worker_input)


def run_multi_worker(config: DictConfig):
    """Run an experiment with multiple workers."""
    exp_id = str(uuid.uuid4())
    logger_agent = init_agent(config, exp_id=exp_id)
    logger = init_logger(config)
    logger.init(logger_agent.config())
    chkpt = logger_agent.checkpointer.load_last_checkpoint()

    # Override the number of iterations to process chunks.
    num_chunks = config.mo_az.num_episodes // config.experiment.num_workers
    config.mo_az.num_episodes = num_chunks  # Override the number of iterations to match the number of workers.

    # Setup worker jobs.
    collect_mcts_inputs = [(config, exp_id, 'mcts') for _ in range(config.experiment.num_workers)]
    train_inputs = [(config, exp_id, 'await') for _ in range(config.experiment.num_workers - 1)]
    train_inputs.insert(0, (config, exp_id, 'train'))

    with multiprocessing.Pool(processes=config.experiment.num_workers) as pool:
        for i in range(config.experiment.num_train_iters):
            rollout_results_lst = pool.map(collector_worker, collect_mcts_inputs)
            rollout_results = process_results(rollout_results_lst)
            loss_dict = pool.map(train_or_wait_worker, train_inputs)[0]
            logger.log_checkpoint(chkpt, rollout_results, loss_dict)
            chkpt = logger_agent.checkpointer.load_last_checkpoint()

        results = {}
        for eval_type in config.experiment.evals:
            worker_inputs = [(config, exp_id, eval_type) for _ in range(config.experiment.num_workers)]
            worker_results = pool.map(collector_worker, worker_inputs)
            results[eval_type] = process_results(worker_results)

    logger.finish(**results)


def run_experiment(config: DictConfig):
    """Run an experiment."""
    if config.experiment.num_workers == 1:
        run_single_worker(config)
    else:
        run_multi_worker(config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/training/dst.yaml',
        help='The config file for the experiment.'
    )
    parser.add_argument(
        '--override-config',
        nargs="+",
        type=str,
        default=[
            'experiment.num_workers=1',
            'logger.use_wandb=false',
            'mo_az.num_episodes=50'
        ],
        help='Override parameters from the config file.'
    )
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = OmegaConf.load(f)

    if args.override_config is not None:
        override_config = OmegaConf.from_cli(args.override_config)
        config = OmegaConf.merge(config, override_config)

    run_experiment(config)
