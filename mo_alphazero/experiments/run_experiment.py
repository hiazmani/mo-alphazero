import uuid
import multiprocessing

from omegaconf import DictConfig, OmegaConf
from mo_alphazero.agents import init_agent
from mo_alphazero.experiments.logger import Logger
from mo_alphazero.experiments.parser import get_run_parser
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.experiments.checkpointer import Checkpointer
from mo_alphazero.utils.custom_types import RolloutResults, TrainResults, WorkerInput


def generate_exp_name(config: DictConfig, prefix: str) -> str:
    """Generate the experiment name."""
    run_name = f"{prefix}_{config.environment.env_id}_{config.utility_function.u_name}_{config.experiment.seed}"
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


def init_logger(config: DictConfig, exp_name: str) -> Logger:
    """Initialise a logger."""
    logger_params = OmegaConf.to_container(config.logger, resolve=True)
    logger = Logger(exp_name=exp_name, **logger_params)
    return logger


def init_checkpointer(config: DictConfig, exp_id: str) -> Checkpointer:
    """Initialise a checkpointer."""
    checkpointer = Checkpointer(exp_id=exp_id, checkpoint_dir=config.experiment.checkpoint_dir)
    return checkpointer


def run_single_worker(config: DictConfig):
    """Run an experiment with a single worker."""
    exp_id = str(uuid.uuid4())
    agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    # Pop the prefix from the config to avoid logging it, it is simply a prefix for the exp_name. If it is not present, use ''
    prefix = config.logger.pop('prefix', None)
    prefix = prefix if prefix is not None else ''
    # Generate the experiment name based on the config.
    logger = init_logger(config, exp_name=generate_exp_name(config, prefix=prefix))
    logger.init(agent.config())
    checkpointer = init_checkpointer(config, exp_id)

    for i in range(config.experiment.num_train_iters):
        rollout_results = agent.collect_episodes(model_checkpoint=checkpointer.curr_chkpt)
        logger.log_rollouts(i, rollout_results)
        train_results = agent.train(checkpointer.curr_chkpt)
        logger.log_train(train_results)
        if i % config.experiment.checkpoint_freq == 0:
            checkpointer.save_checkpoint(agent.get_checkpoint())

    results = {}
    for eval_type in config.experiment.evals:
        eval_res = agent.eval(
        model_checkpoint=checkpointer.curr_chkpt,
        policy_type=eval_type,
        eval_episodes=config.experiment.eval_episodes
        )
        print(f"Final evaluation ({eval_type}): EU={eval_res.eu}, NEU={eval_res.neu}, STD_U={eval_res.std_u}, VECTOR={eval_res.vector}")
        results[eval_type] = eval_res
    logger.finish(**results)


def collector_worker(worker_input: WorkerInput) -> RolloutResults:
    """Initialise a collector worker to collect episodes until there is enough training data."""
    config, exp_id, model_checkpoint, job = worker_input
    agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    checkpointer = init_checkpointer(config, exp_id)
    agent.load_checkpoint(checkpointer.load_checkpoint(model_checkpoint))
    res_lst = []

    if job == 'mcts':
        done = lambda: len(res_lst) >= 1
    elif job == 'await':
        agent.num_episodes = config.experiment.chunk_size  # Override the number of iterations to process chunks.
        done = lambda: checkpointer.new_checkpoint_available(search_disk=True)
    else:
        raise ValueError(f'Unknown job: {job}')

    while not done():
        res = agent.collect_episodes(model_checkpoint=checkpointer.curr_chkpt)
        res_lst.append(res)

    return process_results(res_lst)


def train_worker(worker_input: WorkerInput) -> list[TrainResults]:
    """Initialise a trainer worker to train the agent."""
    agent = init_agent(config, seed=config.experiment.seed, exp_id=worker_input.exp_id)
    checkpointer = init_checkpointer(config, worker_input.exp_id)
    agent.load_checkpoint(checkpointer.load_checkpoint(worker_input.model_checkpoint))
    train_results = agent.train(worker_input.model_checkpoint)
    checkpointer.save_checkpoint(agent.get_checkpoint())
    return train_results


def train_or_wait_worker(worker_input: WorkerInput) -> RolloutResults | list[TrainResults]:
    """Initialise a trainer worker to train the agent."""
    if worker_input.job_type == 'train':
        return train_worker(worker_input)
    else:
        return collector_worker(worker_input)


def run_multi_worker(config: DictConfig):
    """Run an experiment with multiple workers."""
    exp_id = str(uuid.uuid4())
    logger_agent = init_agent(config, seed=config.experiment.seed, exp_id=exp_id)
    logger = init_logger(config, exp_name=generate_exp_name(config))
    logger.init(logger_agent.config())

    # Override the number of episodes to divide the work among the workers.
    assigned_episodes = config.agent.num_episodes // config.experiment.num_workers
    config.agent.num_episodes = assigned_episodes

    with multiprocessing.Pool(processes=config.experiment.num_workers) as pool:
        for i in range(config.experiment.num_train_iters):
            collect_inputs = []
            train_inputs = []
            for worker in range(config.experiment.num_workers):
                collect_input = WorkerInput(config=config, exp_id=exp_id, model_checkpoint=i, job_type='mcts')
                collect_inputs.append(collect_input)
                train_job_type = 'train' if worker == 0 else 'await'
                train_input = WorkerInput(config=config, exp_id=exp_id, model_checkpoint=i, job_type=train_job_type)
                train_inputs.append(train_input)

            rollout_results_lst = pool.map(collector_worker, collect_inputs)
            rollout_results = process_results(rollout_results_lst)
            logger.log_rollouts(i, rollout_results)
            train_results = pool.map(train_or_wait_worker, train_inputs)[0]
            logger.log_train(train_results)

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
    parser = get_run_parser()
    args = parser.parse_args()
    config = load_config(args)
    run_experiment(config)
