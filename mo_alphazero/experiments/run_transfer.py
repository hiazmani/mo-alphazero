import uuid

from omegaconf import DictConfig
from mo_alphazero.agents import init_agent, init_transfer
from mo_alphazero.experiments.run_experiment import init_checkpointer, init_logger
from mo_alphazero.experiments.parser import get_transfer_parser
from mo_alphazero.experiments.load_config import load_config


def generate_exp_name(config: DictConfig) -> str:
    """Generate the experiment name."""
    run_name = f"{config.environment.env_id}_{config.transfer_utility_function.u_name}_{config.experiment.seed}"
    return run_name


def run_transfer(config: DictConfig):
    """Run an experiment with a single worker."""
    # Load the teacher.
    transfer_exp_id = str(uuid.uuid4())
    teacher = init_agent(config, seed=config.experiment.seed, exp_id=transfer_exp_id)
    teacher_checkpointer = init_checkpointer(config, config.transfer.teacher_exp_id)
    teacher.load_checkpoint(teacher_checkpointer.load_checkpoint(config.transfer.teacher_checkpoint))

    # Load the transfer agent.
    transfer_agent = init_transfer(teacher, config, seed=config.experiment.seed, exp_id=transfer_exp_id)
    transfer_checkpointer = init_checkpointer(config, transfer_exp_id)

    # Load the logger.
    exp_name = generate_exp_name(config)
    logger = init_logger(config, exp_name)
    logger.init(transfer_agent.config())

    for i in range(config.experiment.num_train_iters):
        rollout_results = transfer_agent.transfer(model_checkpoint=transfer_checkpointer.curr_chkpt)
        logger.log_rollouts(i, rollout_results)
        train_results = transfer_agent.train(model_checkpoint=transfer_checkpointer.curr_chkpt)
        logger.log_train(train_results)
        if i % config.experiment.checkpoint_freq == 0:
            transfer_checkpointer.save_checkpoint(transfer_agent.agent.get_checkpoint())

    results = {}
    for eval_type in config.transfer.evals:
        results[eval_type] = transfer_agent.agent.eval(
            model_checkpoint=transfer_checkpointer.curr_chkpt,
            policy_type=eval_type,
            eval_episodes=config.experiment.eval_episodes
        )
    logger.finish(**results)


if __name__ == '__main__':
    parser = get_transfer_parser()
    args = parser.parse_args()
    config = load_config(args)
    run_transfer(config)
