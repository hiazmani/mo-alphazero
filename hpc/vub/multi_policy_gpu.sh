#!/bin/bash

#SBATCH --job-name=multi_policy
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8gb
#SBATCH --partition=ampere_gpu
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/mp_%A_%a.out

# Load the necessary modules.
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1
module load wandb/0.16.1-GCC-12.3.0

export OMP_NUM_THREADS=1

# Define variables.
PROJ_DIR="${VSC_SCRATCH}/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
ENV="mo_highway"
ALG="gpi_ls"

# load virtual environments and set some variables.
source "${PROJ_DIR}/cuda-venv/bin/activate"
export PYTHONPATH="${PYTHONPATH}:$VSC_SCRATCH/mo-alphazero"
export WANDB_DIR="$VSC_SCRATCH/MOAZ-wandb"

# This forces the jobs to start sequentially. The startup time is estimated at 2 seconds.
sleep $(((${SLURM_ARRAY_TASK_ID} - 1) * 2))s

# Run the experiments.
python3 ${MO_AZ_DIR}/experiments/run_multi_policy.py \
  --config_dir "${MO_AZ_DIR}"/configs \
  --multi_policy "${ALG}" \
  --environment "${ENV}" \
