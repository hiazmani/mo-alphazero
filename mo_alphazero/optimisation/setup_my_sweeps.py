from collections import namedtuple
import os

from mo_alphazero.optimisation.setup_sweep import create_sweep, save_sweep_id
from mo_alphazero.experiments.load_config import load_config
from mo_alphazero.utils.search_utils import calc_num_experiments


def setup_specific_sweeps(default_params: dict, agent_combos: list[dict]) -> list[str]:
    """Creates a list of sweeps based on the provided configurations."""
    sweep_ids = []

    for agent_combo in agent_combos:
        args = default_params.copy()
        args.update(agent_combo)
        # Use namedtuple to simulate command-line arguments
        args = namedtuple("Args", args.keys())(*args.values())
        
        config = load_config(args)
        num_experiments = calc_num_experiments(config)
        sweep_config = config.pop('hyperparams')
        logger_config = config.pop('logger')
        
        print(f"--- Creating sweep for: {agent_combo['agent']} on {agent_combo['environment']} ---")
        sweep_id = create_sweep(config, sweep_config, logger_config)
        print(f"Sweep created with ID: {sweep_id} ({num_experiments} total runs)")
        sweep_ids.append(sweep_id)

    return sweep_ids


if __name__ == '__main__':
    # --- Define the base configuration for all experiments ---
    default_params = {
        'config_dir': '../configs',
        'experiment': 'hpc_synchronous',
        'logger': 'base',
        'buffer': 'base',
        'override_config': None,
    }

    # --- Define the specific configurations for each of our three experiments ---
    agent_combinations = [
        # 2. Main Experiment: ESR on MO-ItemGathering
        {
            'agent': 'dist_mo_gz', 
            'hyperparams': 'dist_mo_gz', 
            'network': 'wgan',
            'utility_function': 'leontief_item_gathering',
            'environment': 'mo_item_gathering',
        },
        # 3. Main Experiment: SER on MO-ItemGathering
        {
            'agent': 'vector_mo_gz', 
            'hyperparams': 'vector_mo_gz', 
            'network': 'vector',
            'utility_function': 'leontief_item_gathering',
            'environment': 'mo_item_gathering',
        },
    ]

    # --- Create the sweeps and save their IDs ---
    all_sweep_ids = setup_specific_sweeps(default_params, agent_combinations)
    
    sweep_file = "my_sweep_ids.txt"
    with open(sweep_file, 'w') as f:
        for sweep_id in all_sweep_ids:
            f.write(f"{sweep_id}\n")
    
    print("\n--- All sweeps created successfully! ---")
    print(f"Sweep IDs have been saved to '{sweep_file}'.")
    print("You can now use these IDs in your SBATCH script to launch the agents.")


