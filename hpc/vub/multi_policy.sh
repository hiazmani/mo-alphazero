#!/bin/bash

#SBATCH --job-name=multi_policy
#SBATCH --time=120:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --partition=skylake,skylake_mpi
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/mp_%A_%a.out
#SBATCH --array=1-7

# Load the necessary modules.
module load Python/3.10.4-GCCcore-11.3.0

export OMP_NUM_THREADS=1

# Define variables.
PROJ_DIR="${VSC_SCRATCH}/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
ENVS=("dst" "sdst" "water_reservoir" "minecart" "mo_highway" "mo_lunar_lander" "mo_lunar_lander_continuous")
ALGS=("gpi_ls" "gpi_ls" "gpi_ls_continuous" "gpi_ls" "gpi_ls" "gpi_ls" "gpi_ls_continuous")

# load virtual environments and set some variables.
source "${PROJ_DIR}/venv/bin/activate"
export PYTHONPATH="${PYTHONPATH}:$VSC_SCRATCH/mo-alphazero"
export WANDB_DIR="$VSC_SCRATCH/MOAZ-wandb"

# This forces the jobs to start sequentially. The startup time is estimated at 2 seconds.
sleep $(((${SLURM_ARRAY_TASK_ID} - 1) * 2))s

# Run the experiments.
python3 ${MO_AZ_DIR}/experiments/run_multi_policy.py \
  --config_dir "${MO_AZ_DIR}"/configs \
  --multi_policy "${ALGS[${SLURM_ARRAY_TASK_ID} - 1]}" \
  --environment "${ENVS[${SLURM_ARRAY_TASK_ID} - 1]}" \
