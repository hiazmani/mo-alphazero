#!/bin/bash

#SBATCH --job-name=hail_mary
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-90
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --nodelist=node[101-103]
#SBATCH --output=logs/hail_mary_%A_%a.out

# ------------- Environment Setup -------------
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

mkdir -p logs
export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/.venv/bin/activate"
cd "${EXP_DIR}"

# ------------- Sweep Layout -----------------
#  3 envs × 3 utils × (2 agents × 5 seeds) = 90 jobs total
#  Blocks of size 10: each block = (env, utility)
TASK_ID_IN_BLOCK=$(( (SLURM_ARRAY_TASK_ID - 1) % 10 + 1 ))

if   [ ${SLURM_ARRAY_TASK_ID} -le 10 ]; then ENV="ig_small_gamble";       UTILITY="linear_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 20 ]; then ENV="ig_small_gamble";       UTILITY="cobb_douglas_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 30 ]; then ENV="ig_small_gamble";       UTILITY="leontief_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 40 ]; then ENV="ig_sticky";     UTILITY="linear_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 50 ]; then ENV="ig_sticky";     UTILITY="cobb_douglas_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 60 ]; then ENV="ig_sticky";     UTILITY="leontief_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 70 ]; then ENV="ig_distortion"; UTILITY="linear_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 80 ]; then ENV="ig_distortion"; UTILITY="cobb_douglas_ig"
else                                    ENV="ig_distortion"; UTILITY="leontief_ig"
fi

# Agent + seed within each 10-job block
if [ ${TASK_ID_IN_BLOCK} -le 5 ]; then
  AGENT="scalar_mo_gz"   # ESR (risk-aware)
  NETWORK="scalar"
  SEED=${TASK_ID_IN_BLOCK}
else
  AGENT="vector_mo_gz"   # SER (risk-neutral)
  NETWORK="vector"
  SEED=$((TASK_ID_IN_BLOCK - 5))
fi

# ------------- Naming / Grouping -------------
# Group runs by env+utility; prefix all run names with 'hail_mary'
GROUP_NAME="${ENV}_${UTILITY}"
RUN_PREFIX="hail_mary"

echo "LAUNCHING JOB ${SLURM_ARRAY_TASK_ID}: Group=${GROUP_NAME}, Agent=${AGENT}, Seed=${SEED}"

# ------------- Common Overrides -------------
# Dirichlet split: alpha/epsilon; eval epsilon=0.0 (off)
DIR_OVR="agent.dirichlet_alpha=0.3 agent.dirichlet_epsilon=0.25 agent.dirichlet_epsilon_eval=0.0 agent.add_dirichlet_noise=true"

# More evaluation episodes for clearer separation
EVAL_OVR="experiment.eval_episodes=100"

# Prefix the experiment name in your logger/generator
LOG_OVR="logger.group_name=${GROUP_NAME} logger.prefix=${RUN_PREFIX}"

# ------------- Run --------------------------
python run_experiment.py \
  --agent "${AGENT}" \
  --network "${NETWORK}" \
  --environment "${ENV}" \
  --utility "${UTILITY}" \
  --experiment hpc_synchronous \
  --override_config \
    experiment.seed=${SEED} \
    ${LOG_OVR} \
    ${DIR_OVR} \
    ${EVAL_OVR}

echo "--- JOB ${SLURM_ARRAY_TASK_ID} (${GROUP_NAME} - ${AGENT} - Seed ${SEED}) COMPLETED ---"

