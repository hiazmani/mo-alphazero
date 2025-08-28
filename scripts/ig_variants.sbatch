#!/bin/bash

#SBATCH --job-name=momarl_ig_variants
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-20       # Launch 20 jobs (2 envs * 2 agents * 5 seeds)
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/momarl_variants_%A_%a.out

# --- Environment Setup ---
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/.venv/bin/activate"

# --- Task-Specific Configuration ---
# Map the job ID (1-20) to a unique experiment configuration

# Determine the environment type (Sticky vs. Distortion)
if [ ${SLURM_ARRAY_TASK_ID} -le 10 ]; then
    GROUP_NAME="StickyAction_Leontief"
    ENVIRONMENT="ig_sticky"
    TASK_ID_IN_GROUP=$((SLURM_ARRAY_TASK_ID))
else
    GROUP_NAME="UniformDistortion_Leontief"
    ENVIRONMENT="ig_distortion"
    TASK_ID_IN_GROUP=$((SLURM_ARRAY_TASK_ID - 10))
fi

# Determine the agent type (ESR vs. SER) and seed within the group
if [ ${TASK_ID_IN_GROUP} -le 5 ]; then
    AGENT="scalar_mo_gz"
    NETWORK="scalar"
    SEED=${TASK_ID_IN_GROUP}
else
    AGENT="vector_mo_gz"
    NETWORK="vector"
    SEED=$((TASK_ID_IN_GROUP - 5))
fi

echo "LAUNCHING JOB ${SLURM_ARRAY_TASK_ID}: Group=${GROUP_NAME}, Agent=${AGENT}, Seed=${SEED}"

# --- Execute the Single-Worker Experiment ---
cd ${EXP_DIR}
python run_experiment.py \
    --agent ${AGENT} \
    --network ${NETWORK} \
    --environment ${ENVIRONMENT} \
    --utility leontief_ig \
    --experiment hpc_synchronous \
    --override_config experiment.seed=${SEED} logger.group_name=${GROUP_NAME}

echo "--- JOB ${SLURM_ARRAY_TASK_ID} (${GROUP_NAME} - ${AGENT} - Seed ${SEED}) COMPLETED ---"

