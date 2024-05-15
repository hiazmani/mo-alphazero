#!/bin/bash

#SBATCH --job-name=grid_search
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --mem=4gb
#SBATCH --nodelist=node[102-103]
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL
#SBATCH --array=1-30

export OMP_NUM_THREADS=1

# Define variables.
PROJ_DIR="${HOME}/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
CHKPT_DIR="${HOME}/checkpoints"
BUFFER_DIR="${HOME}/replay_buffers"

# Get the experiment id.
NUM_LINES=$(wc -l <"${PROJ_DIR}"/hpc/sweep_ids.txt)
LINE=$((${SLURM_ARRAY_TASK_ID} % ${NUM_LINES} + 1))
SWEEP_ID=$(head -${LINE} ${PROJ_DIR}/hpc/sweep_ids.txt | tail -1)

# Sleep for a random number of seconds to avoid overloading the file system and/or wandb.
sleep $((($RANDOM % 200) + 1))s

# Set pythonpath
export PYTHONPATH="${PYTHONPATH}:$HOME/mo-alphazero"

# Load the virtual environment.
source "${PROJ_DIR}/venv/bin/activate"

# Run the experiments.
python3 ${MO_AZ_DIR}/experiments/grid_search.py \
  --sweep_id "${SWEEP_ID}" \
  --config_dir "${MO_AZ_DIR}"/configs \
  --experiment hpc_synchronous \
  --override_config experiment.checkpoint_dir="${CHKPT_DIR}" experiment.buffer_dir="${BUFFER_DIR}"
