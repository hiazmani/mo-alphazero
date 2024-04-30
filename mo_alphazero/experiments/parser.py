import argparse


def add_experiment_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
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
    return parser


def add_override_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the option to override the config."""
    parser.add_argument(
        '--override_config',
        nargs="+",
        type=str,
        default=[
            'experiment.num_workers=1',
            'logger.use_wandb=false',
            'environment.is_stochastic=true',
            # 'agent.num_episodes=5'
        ],
        help='Override parameters from the config file.'
    )
    return parser


def get_run_parser() -> argparse.ArgumentParser:
    """Get the parser for the run."""
    parser = argparse.ArgumentParser(description='Run an experiment.')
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
    parser = add_experiment_parser(parser)
    parser = add_override_parser(parser)
    return parser


def get_hyperparams_parser() -> argparse.ArgumentParser:
    """Get the parser for the hyperparameter sweep."""
    parser = get_run_parser()
    parser.description = 'Create a hyperparameter sweep.'
    parser.add_argument(
        '--hyperparams',
        type=str,
        default='scalar_mo_gz',
        help='The path to the sweep config file.'
    )
    return parser


def get_hp_search_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an agent for a hyperparameter search.")
    parser.add_argument(
        "--entity",
        type=str,
        default=None,
        help="The entity to log to.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default='MO-AlphaZero',
        help="The name of the project in the entity.",
    )
    parser.add_argument(
        "--sweep_id",
        type=str,
        default='jo9y6jyj',
        help="The ID of the sweep.",
    )
    parser = add_experiment_parser(parser)
    parser = add_override_parser(parser)
    return parser
