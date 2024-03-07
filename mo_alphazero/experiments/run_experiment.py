import argparse
import random
import torch
import multiprocessing
import uuid
import numpy as np

from omegaconf import DictConfig, OmegaConf
from mo_alphazero.environments import setup_env, min_max_vec
from mo_alphazero.mo_alphazero import MOAlphaZero
from mo_alphazero.utility import make_u


def setup_run_name(config: DictConfig) -> str:
    """Setup the run name."""
    run_name = f"{config.environment.env_id}_{config.utility_function.u_name}_{config.mo_az.seed}"
    return run_name


def setup_agent(config: DictConfig) -> MOAlphaZero:
    """Run an experiment by collecting episodes and training the agent."""
    # Seeding
    torch.manual_seed(config.mo_az.seed)
    np.random.seed(config.mo_az.seed)
    random.seed(config.mo_az.seed)

    env, num_objectives = setup_env(config.environment.env_id, config.environment.gamma)
    min_vec, max_vec = min_max_vec(config.environment.env_id)
    u_func = make_u(config.utility_function.u_name, min_vec, max_vec)
    name = setup_run_name(config)

    # Extract parameters.
    mo_az_params = OmegaConf.to_container(config.mo_az, resolve=True)
    wandb_params = OmegaConf.to_container(config.wandb, resolve=True)

    agent = MOAlphaZero(env=env,
                        num_objectives=num_objectives,
                        gamma=config.environment.gamma,
                        u_func=u_func,
                        name=name,
                        uid=str(uuid.uuid4()),
                        **mo_az_params,
                        **wandb_params, )
    return agent


def run_single_worker(config: DictConfig):
    agent = setup_agent(config)
    agent.setup_wandb()
    for i in range(config.experiment.num_train_iters):
        agent.collect_episodes()
        agent.train()


def collector_worker(config: DictConfig):
    """Initialise a collector worker to collect episodes."""
    agent = setup_agent(config)
    agent.collect_episodes()


def run_multi_worker(config: DictConfig):
    """Run an experiment with multiple workers."""
    train_agent = setup_agent(config)
    train_agent.setup_wandb()
    configs = [config for _ in range(config.experiment.num_workers)]

    with multiprocessing.Pool(processes=config.experiment.num_workers) as pool:
        for i in range(config.experiment.num_train_iters):
            pool.map(collector_worker, configs)
            train_agent.train()


def run_experiment(config: DictConfig):
    """Run an experiment."""
    if config.experiment.num_workers == 1:
        run_single_worker(config)
    else:
        run_multi_worker(config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument('--config',
                        type=str,
                        default='configs/training/dst.yaml',
                        help='The config file for the experiment.')
    parser.add_argument('--override-config',
                        nargs="+",
                        type=str,
                        default=['experiment.num_workers=1', 'wandb.log=false'],
                        help='Override parameters from the config file.')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = OmegaConf.load(f)

    if args.override_config is not None:
        override_config = OmegaConf.from_cli(args.override_config)
        config = OmegaConf.merge(config, override_config)

    run_experiment(config)
