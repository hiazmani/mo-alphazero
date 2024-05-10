import torch
import random
import numpy as np

from omegaconf import DictConfig, OmegaConf

from mo_alphazero.environments import make_env, min_max_vec
from mo_alphazero.utility import make_u
from mo_alphazero.agents.agent import Agent
from mo_alphazero.agents.vec_mo_alphazero import VecMOAlphaZero
from mo_alphazero.agents.vec_mo_gumbelzero import VecMOGumbelZero
from mo_alphazero.agents.scalar_mo_alphazero import ScalarMOAlphaZero
from mo_alphazero.agents.scalar_mo_gumbelzero import ScalarMOGumbelZero
from mo_alphazero.agents.dist_mo_alphazero import DistMOAlphaZero
from mo_alphazero.agents.dist_mo_gumbelzero import DistMOGumbelZero
from mo_alphazero.agents.vec_stochastic_mo_alphazero import VecStochasticMOAlphaZero
from mo_alphazero.agents.vec_stochastic_mo_gumbelzero import VecStochasticMOGumbelZero
from mo_alphazero.agents.scalar_stochastic_mo_alphazero import ScalarStochasticMOAlphaZero
from mo_alphazero.agents.scalar_stochastic_mo_gumbelzero import ScalarStochasticMOGumbelZero
from mo_alphazero.agents.dist_stochastic_mo_alphazero import DistStochasticMOAlphaZero
from mo_alphazero.agents.dist_stochastic_mo_gumbelzero import DistStochasticMOGumbelZero


def init_agent(
        config: DictConfig,
        seed: int,
        exp_id: str,
) -> Agent:
    """Initialise an MO-AlphaZero agent."""
    # Seeding
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    env, num_objectives = make_env(
        env_id=config.environment.env_id,
        gamma=config.environment.gamma,
        env_args=config.environment.args,
        sticky_actions=config.environment.sticky_actions,
        sticky_action_probability=config.environment.sticky_action_probability,
    )
    min_vec, max_vec = min_max_vec(config.environment.env_id)
    u_func = make_u(config.utility_function.u_name, min_vec, max_vec)

    # Extract parameters and initialise agent.
    agent_params = OmegaConf.to_container(config.agent, resolve=True)
    params = {
        "env": env,
        "num_objectives": num_objectives,
        "gamma": config.environment.gamma,
        "u_func": u_func,
        "seed": seed,
        "exp_id": exp_id,
        "network_config": config.network,
        "buffer_config": config.buffer,
        "checkpoint_dir": config.experiment.checkpoint_dir,
        "buffer_dir": config.experiment.buffer_dir,
        **agent_params,
    }
    if config.agent_type == 'scalar_mo_az':
        if config.environment.is_stochastic:
            agent = ScalarStochasticMOAlphaZero(**params)
        else:
            agent = ScalarMOAlphaZero(**params)
    elif config.agent_type == 'scalar_mo_gz':
        if config.environment.is_stochastic:
            agent = ScalarStochasticMOGumbelZero(**params)
        else:
            agent = ScalarMOGumbelZero(**params)
    elif config.agent_type == 'vector_mo_az':
        if config.environment.is_stochastic:
            agent = VecStochasticMOAlphaZero(**params)
        else:
            agent = VecMOAlphaZero(**params)
    elif config.agent_type == 'vector_mo_gz':
        if config.environment.is_stochastic:
            agent = VecStochasticMOGumbelZero(**params)
        else:
            agent = VecMOGumbelZero(**params)
    elif config.agent_type == 'dist_mo_az':
        if config.environment.is_stochastic:
            agent = DistStochasticMOAlphaZero(**params)
        else:
            agent = DistMOAlphaZero(**params)
    elif config.agent_type == 'dist_mo_gz':
        if config.environment.is_stochastic:
            agent = DistStochasticMOGumbelZero(**params)
        else:
            agent = DistMOGumbelZero(**params)
    else:
        raise ValueError(f'Unknown agent type: {config.agent_type}')
    return agent
