import argparse
from omegaconf import OmegaConf, DictConfig

ARG_DIR_DICT = {
    'experiment': 'experiment',
    'agent': 'agent',
    'utility_function': 'utility_function',
    'environment': 'environment',
    'policy': 'policy',
    'critic': 'critic',
    'buffer': 'buffer',
    'logger': 'logger',
    'transfer': 'transfer',
    'transfer_utility_function': 'utility_function',
    'multi_policy': 'multi_policy',
    'hyperparams': 'hyperparams',
}

CONFIG_ARGS = list(ARG_DIR_DICT.keys())


def load_parts(config_parts: list[str], args: argparse.Namespace) -> DictConfig:
    """Load a specific list of parts from the configuration files."""
    config = OmegaConf.create()
    for part in config_parts:
        try:
            yaml_file = getattr(args, part)
        except AttributeError:
            continue
        path = f'{args.config_dir}/{ARG_DIR_DICT[part]}/{yaml_file}.yaml'
        with open(path, 'r') as f:
            part_config = OmegaConf.load(f)
        config[part] = part_config
    return config


def override_config(config: DictConfig, args: argparse.Namespace) -> DictConfig:
    """Override the configuration with specific arguments."""
    if args.override_config is not None:
        override_config = OmegaConf.from_cli(args.override_config)
        config = OmegaConf.merge(config, override_config)
    return config


def load_config(args: argparse.Namespace | tuple) -> DictConfig:
    """Load the configuration file from the arguments."""
    config = load_parts(CONFIG_ARGS, args)
    base_search_config = OmegaConf.load(f'{args.config_dir}/agent/base_{config.agent.search_type}.yaml')
    base_net_config = OmegaConf.load(f'{args.config_dir}/agent/base_{config.agent.net_type}.yaml')
    if config.agent.agent is None:
        config.agent = OmegaConf.merge(base_search_config, base_net_config)
    else:
        config.agent = OmegaConf.merge(base_search_config, base_net_config, config.agent.agent)

    config = override_config(config, args)
    config.agent_type = config.critic.target + '_' + config.agent.pop('search_policy')
    return config
