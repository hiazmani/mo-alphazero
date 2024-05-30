from omegaconf import DictConfig, OmegaConf

from mo_alphazero.environments import make_env, min_max_vec
from mo_alphazero.utility import make_u
from mo_alphazero.utils.functions import seed_everything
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
from mo_alphazero.agents.transfer_agent import TransferAgent
from mo_alphazero.agents.kl_regularised_transfer import KLRegularisedTransferAgent
from mo_alphazero.agents.improvement_potential_transfer import ImprovementPotentialTransferAgent


def init_agent(
        config: DictConfig,
        seed: int,
        exp_id: str,
) -> Agent:
    """Initialise an MO-AlphaZero agent."""
    seed_everything(seed)

    env, num_objectives = make_env(
        env_id=config.environment.env_id,
        gamma=config.environment.gamma,
        max_episode_steps=config.environment.max_episode_steps,
        env_args=config.environment.args,
        sticky_actions=config.environment.sticky_actions,
        sticky_action_probability=config.environment.sticky_action_probability,
    )
    min_vec, max_vec = min_max_vec(config.environment.env_id, config.environment.max_episode_steps)
    u_func = make_u(config.utility_function, min_vec, max_vec)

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


def init_transfer(
        agent: Agent,
        config: DictConfig,
        seed: int,
        exp_id: str,
) -> TransferAgent:
    seed_everything(seed)

    min_vec, max_vec = min_max_vec(config.environment.env_id, config.environment.max_episode_steps)
    u_func = make_u(config.transfer_utility_function, min_vec, max_vec)

    if config.transfer.transfer_type == 'continuing':
        agent = TransferAgent(
            u_func=u_func,
            agent=agent,
            buffer_config=config.buffer,
            planning_budget=config.transfer.planning_budget,
            seed=seed,
            buffer_dir=config.experiment.buffer_dir,
            exp_id=exp_id,
        )
    elif config.transfer.transfer_type == 'kl_regularised':
        agent = KLRegularisedTransferAgent(
            u_func=u_func,
            agent=agent,
            buffer_config=config.buffer,
            planning_budget=config.transfer.planning_budget,
            kl_beta=config.transfer.kl_beta,
            seed=seed,
            buffer_dir=config.experiment.buffer_dir,
            exp_id=exp_id,
        )
    elif config.transfer.transfer_type == 'improvement_potential':
        agent = ImprovementPotentialTransferAgent(
            u_func=u_func,
            agent=agent,
            buffer_config=config.buffer,
            planning_budget=config.transfer.planning_budget,
            start_improvement_threshold=config.transfer.start_improvement_threshold,
            end_improvement_threshold=config.transfer.end_improvement_threshold,
            improvement_decay=config.transfer.improvement_decay,
            seed=seed,
            buffer_dir=config.experiment.buffer_dir,
            exp_id=exp_id,
        )
    else:
        raise ValueError(f'Unknown transfer type: {config.transfer.transfer_type}')
    return agent
