#!/bin/bash

#SBATCH --job-name=moaz_gs
#SBATCH --time=120:00:00
#SBATCH --ntasks=1
#SBATCH --mem=4gb
#SBATCH --partition=skylake,skylake_mpi
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/moaz_gs_%A_%a.out
#SBATCH --array=1-40

# Load the necessary modules.
module load Python/3.10.4-GCCcore-11.3.0

export OMP_NUM_THREADS=1

# Define variables.
PROJ_DIR="${VSC_SCRATCH}/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
CHKPT_DIR="${VSC_SCRATCH}/checkpoints"
BUFFER_DIR="${VSC_SCRATCH}/replay_buffers"

# load virtual environments and set some variables.
source "${PROJ_DIR}/venv/bin/activate"
export PYTHONPATH="${PYTHONPATH}:$VSC_SCRATCH/mo-alphazero"
export WANDB_DIR="$VSC_SCRATCH/MOAZ-wandb"

# Get the sweep id.
NUM_LINES=$(wc -l <"${PROJ_DIR}"/hpc/sweep_ids.txt)
LINE=$((${SLURM_ARRAY_TASK_ID} % ${NUM_LINES} + 1))
SWEEP_ID=$(head -${LINE} ${PROJ_DIR}/hpc/sweep_ids.txt | tail -1)

# This forces the jobs to start sequentially. The startup time is estimated at 2 seconds.
sleep $(((${SLURM_ARRAY_TASK_ID} - 1) * 2))s

# Run the experiments.
python3 ${MO_AZ_DIR}/optimisation/run_agent.py \
  --sweep_id "${SWEEP_ID}" \
  --config_dir "${MO_AZ_DIR}"/configs \
  --experiment hpc_synchronous \
  --logger base \
  --run_forever \
  --override_config experiment.checkpoint_dir="${CHKPT_DIR}" experiment.buffer_dir="${BUFFER_DIR}"
