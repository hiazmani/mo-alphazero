#!/bin/bash

#SBATCH --job-name=grid_search
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --mem=4gb
#SBATCH --mail-user=willem.ropke@vub.be
#SBATCH --mail-type=ALL
#SBATCH --array=1-324

# Load the necessary modules.
module load Python/3.10.4-GCCcore-11.3.0
module load SciPy-bundle/2022.05-foss-2022a
module load PyTorch/1.12.0-foss-2022a
module load wandb/0.13.4-GCCcore-11.3.0

export OMP_NUM_THREADS=1

# Define variables.
PROJ_DIR="${VSC_HOME}/mo-alphazero/mo_alphazero"
CHKPT_DIR="${VSC_SCRATCH}/checkpoints"
BUFFER_DIR="${VSC_SCRATCH}/replay_buffers"

# Set pythonpath
export PYTHONPATH="${PYTHONPATH}:$VSC_HOME/ipro"

# Set pythonpath
export PYTHONPATH="${PYTHONPATH}:$VSC_HOME/mo-alphazero"

# Set wandb directory.
export WANDB_DIR=$VSC_SCRATCH

# Run the experiments.
python3 ${PROJ_DIR}/experiments/grid_search.py \
  --exp_id ${SLURM_ARRAY_TASK_ID} \
  --offset 0 \
  --config_dir ${PROJ_DIR}/configs \
  --experiment cluster \
  --agent scalar_mo_gz \
  --network scalar \
  --utility_function dp_99_01 \
  --environment dst \
  --buffer base \
  --logger base \
  --hyperparams scalar_mo_gz \
  --override_config experiment.checkpoint_dir="${CHKPT_DIR}" experiment.buffer_dir="${BUFFER_DIR}"
