#!/bin/bash

#SBATCH --job-name=momaland_az_full
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-60       # Launch all 60 parallel jobs (3 exp * 4 agents * 5 seeds)
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/momarl_full_comparison_%A_%a.out

# --- Environment Setup ---
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/../momaland/.venv/bin/activate"

# --- Task-Specific Configuration ---
# This logic maps the job ID (1-60) to a unique experiment configuration

# Determine the experiment type (Default, Easy, Linear)
if [ ${SLURM_ARRAY_TASK_ID} -le 20 ]; then
    GROUP_NAME="Default"
    ENVIRONMENT="ig_stoch"
    UTILITY="leontief_ig"
    TASK_ID_IN_GROUP=$((SLURM_ARRAY_TASK_ID))
elif [ ${SLURM_ARRAY_TASK_ID} -le 40 ]; then
    GROUP_NAME="Easy"
    ENVIRONMENT="ig_easy"
    UTILITY="leontief_ig"
    TASK_ID_IN_GROUP=$((SLURM_ARRAY_TASK_ID - 20))
else
    GROUP_NAME="Linear"
    ENVIRONMENT="ig_stoch" # The linear utility uses the 'hard' stochastic env
    UTILITY="linear_ig"
    TASK_ID_IN_GROUP=$((SLURM_ARRAY_TASK_ID - 40))
fi

# Determine the agent type and seed within the group
if [ ${TASK_ID_IN_GROUP} -le 5 ]; then
    AGENT="scalar_mo_az"
    NETWORK="scalar"
    SEED=${TASK_ID_IN_GROUP}
elif [ ${TASK_ID_IN_GROUP} -le 10 ]; then
    AGENT="vector_mo_az"
    NETWORK="vector"
    SEED=$((TASK_ID_IN_GROUP - 5))
elif [ ${TASK_ID_IN_GROUP} -le 15 ]; then
    AGENT="scalar_mo_gz"
    NETWORK="scalar"
    SEED=$((TASK_ID_IN_GROUP - 10))
else
    AGENT="vector_mo_gz"
    NETWORK="vector"
    SEED=$((TASK_ID_IN_GROUP - 15))
fi

echo "LAUNCHING JOB ${SLURM_ARRAY_TASK_ID}: Group=${GROUP_NAME}, Agent=${AGENT}, Seed=${SEED}"

# --- Execute the Single-Worker Experiment ---
cd ${EXP_DIR}
python run_experiment.py \
    --agent ${AGENT} \
    --network ${NETWORK} \
    --environment ${ENVIRONMENT} \
    --utility ${UTILITY} \
    --experiment hpc_synchronous \
    --override_config experiment.seed=${SEED} logger.group_name=${GROUP_NAME}

echo "--- JOB ${SLURM_ARRAY_TASK_ID} (${GROUP_NAME} - ${AGENT} - Seed ${SEED}) COMPLETED ---"

