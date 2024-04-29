import argparse
import uuid
import multiprocessing

from omegaconf import DictConfig, OmegaConf
from mo_alphazero.agents import init_agent
from mo_alphazero.experiments.logger import Logger
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.utils.custom_types import RolloutResults, TrainResults


def generate_exp_name(config: DictConfig) -> str:
    """Generate the experiment name."""
    run_name = f"{config.environment.env_id}_{config.utility_function.u_name}_{config.experiment.seed}"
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
    return RolloutResults(chkpt=results[0].chkpt, eu=eu, neu=neu, num_samples=num_samples)


def init_logger(config: DictConfig) -> Logger:
    """Initialise a logger."""
    logger_params = OmegaConf.to_container(config.logger, resolve=True)
    logger = Logger(exp_name=generate_exp_name(config), **logger_params)
    return logger


def run_single_worker(config: DictConfig):
    """Run an experiment with a single worker."""
    exp_id = str(uuid.uuid4())
    agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    logger = init_logger(config)
    logger.init(agent.config())
    agent.load_last_checkpoint()

    for i in range(config.experiment.num_train_iters):
        rollout_results = agent.collect_episodes()
        logger.log_checkpoint(rollout_results)
        train_results = agent.train()
        logger.log_train(train_results)
        agent.load_last_checkpoint()

    results = {}
    for eval_type in config.experiment.evals:
        results[eval_type] = agent.eval(policy_type=eval_type, eval_episodes=config.experiment.eval_episodes)
    logger.finish(**results)


def collector_worker(worker_input: tuple[DictConfig, str, str]) -> RolloutResults:
    """Initialise a collector worker to collect episodes until there is enough training data."""
    config, exp_id, job = worker_input
    agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    agent.load_last_checkpoint()
    res_lst = []

    if job == 'mcts':
        done = lambda: len(res_lst) >= 1
    elif job == 'await':
        agent.num_episodes = config.experiment.chunk_size  # Override the number of iterations to process chunks.
        done = lambda: agent.checkpointer.new_checkpoint_available(search_disk=True)
    else:
        raise ValueError(f'Unknown job: {job}')

    while not done():
        res = agent.collect_episodes()
        res_lst.append(res)

    return process_results(res_lst)


def train_worker(worker_input: tuple[DictConfig, str, str]) -> list[TrainResults]:
    """Initialise a trainer worker to train the agent."""
    config, exp_id, job = worker_input
    agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    agent.load_last_checkpoint()
    return agent.train()


def train_or_wait_worker(worker_input: tuple[DictConfig, str, str]) -> RolloutResults | list[TrainResults]:
    """Initialise a trainer worker to train the agent."""
    config, exp_id, job = worker_input

    if job == 'train':
        return train_worker(worker_input)
    else:
        return collector_worker(worker_input)


def run_multi_worker(config: DictConfig):
    """Run an experiment with multiple workers."""
    exp_id = str(uuid.uuid4())
    logger_agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    logger = init_logger(config)
    logger.init(logger_agent.config())
    logger_agent.load_last_checkpoint()

    # Override the number of episodes to divide the work among the workers.
    assigned_episodes = config.agent.num_episodes // config.experiment.num_workers
    config.agent.num_episodes = assigned_episodes

    # Setup worker jobs.
    collect_mcts_inputs = [(config, exp_id, 'mcts') for _ in range(config.experiment.num_workers)]
    train_inputs = [(config, exp_id, 'await') for _ in range(config.experiment.num_workers - 1)]
    train_inputs.insert(0, (config, exp_id, 'train'))

    with multiprocessing.Pool(processes=config.experiment.num_workers) as pool:
        for i in range(config.experiment.num_train_iters):
            rollout_results_lst = pool.map(collector_worker, collect_mcts_inputs)
            rollout_results = process_results(rollout_results_lst)
            logger.log_checkpoint(rollout_results)
            train_results = pool.map(train_or_wait_worker, train_inputs)[0]
            logger.log_train(train_results)
            logger_agent.load_last_checkpoint()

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
        '--config_dir',
        type=str,
        default='../configs',
        help='The directory containing the config files.'
    )
    parser.add_argument(
        '--experiment',
        type=str,
        default='local',
        help='The config file for the experiment.'
    )
    parser.add_argument(
        '--agent',
        type=str,
        default='scalar_mo_gz',
        help='The config file for the agent.'
    )
    parser.add_argument(
        '--network',
        type=str,
        default='scalar',
        help='The config file for the network.'
    )
    parser.add_argument(
        '--utility_function',
        type=str,
        default='dp_99_01',
        help='The config file for the utility function.'
    )
    parser.add_argument(
        '--environment',
        type=str,
        default='dst',
        help='The config file for the environment.'
    )
    parser.add_argument(
        '--buffer',
        type=str,
        default='base',
        help='The config file for the buffer.'
    )
    parser.add_argument(
        '--logger',
        type=str,
        default='no_log',
        help='The config file for the logger.'
    )
    parser.add_argument(
        '--override_config',
        nargs="+",
        type=str,
        default=[
            'experiment.num_workers=1',
            'logger.use_wandb=false',
            'environment.is_stochastic=true',
            #'agent.num_episodes=5'
        ],
        help='Override parameters from the config file.'
    )
    args = parser.parse_args()
    config = load_config(args)
    run_experiment(config)
