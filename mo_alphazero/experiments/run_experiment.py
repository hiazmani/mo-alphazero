import argparse
import mo_gymnasium as mo_gym
from mo_alphazero.mo_alphazero import MOAlphaZero
from mo_alphazero.utility_function import make_func


def run_experiment(env_id: str,
                   gamma: float,
                   utility_func_name: str,
                   num_iters: int = 5,
                   seed: int = 42):
    """Run an experiment by collecting episodes and training the agent."""
    env = mo_gym.make(env_id)
    utility_func = make_func(utility_func_name)
    agent = MOAlphaZero(env, gamma, utility_func, seed=seed)
    for i in range(num_iters):
        agent.collect_episodes()
        agent.train()
        reward, utility = agent.eval()
        print(f'Iteration {i} - Reward: {reward} - Utility: {utility}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument('--env_id', type=str, default='deep-sea-treasure-concave-v0', help='The environment ID.')
    parser.add_argument('--gamma', type=float, default=1., help='The discount factor.')
    parser.add_argument('--utility_func_name', type=str, default='obj_0', help='The utility function name.')
    parser.add_argument('--num_iters', type=int, default='5', help='The number of iterations.')
    parser.add_argument('--seed', type=int, default='42', help='The random seed.')
    args = parser.parse_args()

    run_experiment(args.env_id, args.gamma, args.utility_func_name, num_iters=args.num_iters, seed=args.seed)
