from omegaconf import DictConfig

from mo_alphazero.experiments.parser import get_hyperparams_parser
from mo_alphazero.experiments.load_config import load_parts, override_config


def calc_num_experiments(config: DictConfig) -> int:
    parameters = config.hyperparams.parameters
    num_experiments = 1
    for top_key, sub_dict in parameters.items():
        for key, value in sub_dict.items():
            num_experiments *= len(value['values'])
    return num_experiments


if __name__ == '__main__':
    parser = get_hyperparams_parser()
    args = parser.parse_args()
    hp_config = load_parts(['hyperparams'], args)
    hp_config = override_config(hp_config, args)
    num_experiments = calc_num_experiments(hp_config)
    print(f'Number of experiments: {num_experiments}')
