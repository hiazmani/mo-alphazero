import numpy as np

from omegaconf import DictConfig, OmegaConf

from mo_alphazero.environments import make_env
from mo_alphazero.experiments.parser import get_multi_policy_parser
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.multi_policy.envelope import Envelope
from mo_alphazero.multi_policy.gpi_ls import GPILS
from mo_alphazero.multi_policy.gpi_ls_continuous import GPILSContinuousAction


def generate_exp_name(config: DictConfig) -> str:
    """Generate the experiment name."""
    run_name = f"{config.environment.env_id}_{config.multi_policy.algorithm}_{config.experiment.seed}"
    return run_name


def run_experiment(config: DictConfig):
    """Run an experiment with a single worker."""
    env, _ = make_env(config.environment)
    eval_env, _ = make_env(config.environment)
    multi_policy = OmegaConf.to_container(config.multi_policy, resolve=True)
    if config.multi_policy.algorithm == "Envelope":
        agent = Envelope(env, **multi_policy["init"], gamma=config.environment.gamma)
    elif config.multi_policy.algorithm == "GPI-LS":
        agent = GPILS(env, **multi_policy["init"], gamma=config.environment.gamma)
    elif config.multi_policy.algorithm == "GPI-LS-Continuous-Action":
        agent = GPILSContinuousAction(env, **multi_policy["init"], gamma=config.environment.gamma)
    else:
        raise ValueError(f"Unknown algorithm: {config.multi_policy.algorithm}")

    total_timesteps = multi_policy["train"].pop("total_timesteps")
    ref_point = np.array(config.environment.ref_point)
    save_dir = f'weights/{config.environment.env_id}'
    agent.train(total_timesteps, eval_env, ref_point, save_dir=save_dir, **multi_policy["train"])


if __name__ == '__main__':
    parser = get_multi_policy_parser()
    args = parser.parse_args()
    config = load_config(args)
    run_experiment(config)
