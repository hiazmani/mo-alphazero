import argparse
import mo_gymnasium as mo_gym
from gymnasium.wrappers import TimeLimit
from mo_alphazero.mo_alphazero import MOAlphaZero
from mo_alphazero.utility import make_u


def default_timesteps(env_id):
    if env_id == 'deep-sea-treasure-concave-v0':
        max_episode_steps = 50
    elif env_id == 'mo-reacher-v4':
        max_episode_steps = 50
    elif env_id == 'minecart-v0':
        max_episode_steps = 1000
    else:
        raise NotImplementedError
    return max_episode_steps


def setup_env(env_id: str, gamma: float = 1.0, max_episode_steps: int = None):
    """Setup the environment."""
    env = mo_gym.make(env_id)
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
    env = mo_gym.MORecordEpisodeStatistics(env, gamma=gamma)
    env.env_id = env_id
    return env, env.reward_space.shape[0]


def run_experiment(env_id: str,
                   gamma: float,
                   utility_func_name: str,
                   num_train_iters: int = 5,
                   num_episodes: int = 50,
                   seed: int = 42):
    """Run an experiment by collecting episodes and training the agent."""
    env, num_objectives = setup_env(env_id, max_episode_steps=default_timesteps(env_id), gamma=gamma)
    utility_func = make_u(utility_func_name)
    agent = MOAlphaZero(env, num_objectives, gamma, utility_func, num_episodes=num_episodes, seed=seed)
    for i in range(num_train_iters):
        agent.collect_episodes()
        agent.train()
        utility = agent.eval()
        print(f'Iteration {i} - Utility: {utility}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an experiment.')
    parser.add_argument('--env_id', type=str, default='deep-sea-treasure-concave-v0', help='The environment ID.')
    parser.add_argument('--gamma', type=float, default=1., help='The discount factor.')
    parser.add_argument('--utility_func_name', type=str, default='obj_0', help='The utility function name.')
    parser.add_argument('--num_train_iters', type=int, default='5', help='The number of training iterations.')
    parser.add_argument('--num_episodes', type=int, default='10', help='The number of episodes to collect.')
    parser.add_argument('--seed', type=int, default='42', help='The random seed.')
    args = parser.parse_args()

    run_experiment(args.env_id,
                   args.gamma,
                   args.utility_func_name,
                   num_train_iters=args.num_train_iters,
                   num_episodes=args.num_episodes,
                   seed=args.seed)
