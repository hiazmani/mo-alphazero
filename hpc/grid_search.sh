#!/bin/bash

#SBATCH --job-name=grid_search
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --mem=4gb
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL
#SBATCH --array=1-324

# Load the necessary modules.
module load Python/3.10.4-GCCcore-11.3.0 \
  SciPy-bundle/2022.05-foss-2022a \
  PyTorch/1.12.0-foss-2022a \
  wandb/0.13.4-GCCcore-11.3.0

export OMP_NUM_THREADS=1

# Define variables.
PROJ_DIR="${VSC_HOME}/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
CHKPT_DIR="${VSC_SCRATCH}/checkpoints"
BUFFER_DIR="${VSC_SCRATCH}/replay_buffers"

# Get the experiment id.
NUM_LINES=$(wc -l <"${PROJ_DIR}"/hpc/sweep_ids.txt)
LINE=$((${SLURM_ARRAY_TASK_ID} % ${NUM_LINES} + 1))
SWEEP_ID=$(head -${LINE} ${PROJ_DIR}/hpc/sweep_ids.txt | tail -1)

# Sleep for a random number of seconds to avoid overloading the file system and/or wandb.
sleep $((($RANDOM % 200) + 1))s

# Set pythonpath
export PYTHONPATH="${PYTHONPATH}:$VSC_HOME/mo-alphazero"

# Set wandb directory.
export WANDB_DIR=$VSC_SCRATCH/MO-AlphaZero

# Load the virtual environment.
source "${PROJ_DIR}/venv/bin/activate"

# Run the experiments.
python3 ${MO_AZ_DIR}/experiments/grid_search.py \
  --sweep_id "${SWEEP_ID}" \
  --config_dir "${MO_AZ_DIR}"/configs \
  --experiment hpc_synchronous \
  --override_config experiment.checkpoint_dir="${CHKPT_DIR}" experiment.buffer_dir="${BUFFER_DIR}"
