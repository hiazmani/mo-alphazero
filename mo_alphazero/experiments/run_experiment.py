import argparse
import random
import torch
import numpy as np
from mo_alphazero.environments import setup_env
from mo_alphazero.mo_alphazero import MOAlphaZero
from mo_alphazero.utility import make_u


def run_experiment(env_id: str,
                   gamma: float,
                   utility_func_name: str,
                   num_train_iters: int = 5,
                   seed: int = 42):
    """Run an experiment by collecting episodes and training the agent."""
    # Seeding
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    env, num_objectives = setup_env(env_id, gamma=gamma)
    utility_func = make_u(utility_func_name)
    agent = MOAlphaZero(env, num_objectives, gamma, utility_func, seed=seed)
    for i in range(num_train_iters):
        agent.collect_episodes()
        agent.train()
        utility = agent.eval()
        print(f'Iteration {i} - Utility: {utility}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument('--env_id', type=str, default='deep-sea-treasure-concave-v0', help='The environment ID.')
    parser.add_argument('--gamma', type=float, default=1., help='The discount factor.')
    parser.add_argument('--utility_func_name', type=str, default='dp_0.99_0.01', help='The utility function name.')
    parser.add_argument('--num_train_iters', type=int, default='100', help='The number of training iterations.')
    parser.add_argument('--seed', type=int, default='42', help='The random seed.')
    args = parser.parse_args()

    run_experiment(args.env_id,
                   args.gamma,
                   args.utility_func_name,
                   num_train_iters=args.num_train_iters,
                   seed=args.seed)
