from omegaconf import OmegaConf


def load_config(args):
    """Load the configuration file from the arguments."""
    config_parts = [
        'experiment',
        'agent',
        'utility_function',
        'environment',
        'network',
        'buffer',
        'logger',
        'hyperparams',
    ]

    config = OmegaConf.create()
    for part in config_parts:
        try:
            yaml_file = getattr(args, part)
        except AttributeError:
            continue
        path = f'{args.config_dir}/{part}/{yaml_file}.yaml'
        with open(path, 'r') as f:
            part_config = OmegaConf.load(f)
        config[part] = part_config

    base_search_config = OmegaConf.load(f'{args.config_dir}/agent/base_{config.agent.search_type}.yaml')
    base_net_config = OmegaConf.load(f'{args.config_dir}/agent/base_{config.agent.net_type}.yaml')
    if config.agent.agent is None:
        config.agent = OmegaConf.merge(base_search_config, base_net_config)
    else:
        config.agent = OmegaConf.merge(base_search_config, base_net_config, config.agent.agent)

    if args.override_config is not None:
        override_config = OmegaConf.from_cli(args.override_config)
        config = OmegaConf.merge(config, override_config)

    config.agent_type = config.network.target + '_' + config.agent.pop('search_policy')
    return config
