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
    ]

    config = OmegaConf.create()
    for part in config_parts:
        path = getattr(args, part)
        with open(path, 'r') as f:
            part_config = OmegaConf.load(f)
        config[part] = part_config

    if args.override_config is not None:
        override_config = OmegaConf.from_cli(args.override_config)
        config = OmegaConf.merge(config, override_config)

    config.agent.agent_type = config.network.target + '_' + config.agent.agent_type  # Add the target to the agent type.

    return config
