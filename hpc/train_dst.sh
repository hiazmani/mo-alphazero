#!/bin/bash

#SBATCH --job-name=train
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=3gb
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL

# Load the necessary modules.
module load Python/3.10.4-GCCcore-11.3.0
module load SciPy-bundle/2022.05-foss-2022a
module load PyTorch/1.12.0-foss-2022a
module load wandb/0.13.4-GCCcore-11.3.0
module load MuJoCo/2.2.2-GCCcore-11.3.0

export OMP_NUM_THREADS=1

# Define variables.
EXPERIMENT_DIR="${VSC_HOME}/mo-alphazero/mo_alphazero/experiments"
CHKPT_DIR="${VSC_SCRATCH}/checkpoints"
BUFFERS_DIR="${VSC_SCRATCH}/replay_buffers"

# Set pythonpath
export PYTHONPATH="${PYTHONPATH}:$VSC_HOME/mo-alphazero"

# Set wandb directory.
export WANDB_DIR=$VSC_SCRATCH

# Run the experiments.
python3 ${EXPERIMENT_DIR}/run_experiment.py \
  --config ${EXPERIMENT_DIR}/configs/dst.yaml \
  --override-config mo_az.checkpoint_dir=${CHKPT_DIR} mo_az.buffer_dir=${BUFFERS_DIR}
