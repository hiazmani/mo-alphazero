#!/bin/bash

#SBATCH --job-name=hail_2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-60                # 3 envs × 2 utils × (2 agents × 5 seeds)
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --nodelist=node[101-103]
#SBATCH --output=logs/norm_scaled_%A_%a.out

# ------------- Environment Setup -------------
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

mkdir -p logs
export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/.venv/bin/activate"
cd "${EXP_DIR}"

# ------------- Sweep Layout -----------------
# Blocks of size 10: env × utility; within each block: 2 agents × 5 seeds
TASK_ID_IN_BLOCK=$(( (SLURM_ARRAY_TASK_ID - 1) % 10 + 1 ))

# Blocks:
#  1–10 : ig_small_gamble × cobb_douglas_ig
# 11–20 : ig_small_gamble × leontief_ig
# 21–30 : ig_sticky       × cobb_douglas_ig
# 31–40 : ig_sticky       × leontief_ig
# 41–50 : ig_distortion   × cobb_douglas_ig
# 51–60 : ig_distortion   × leontief_ig
if   [ ${SLURM_ARRAY_TASK_ID} -le 10 ]; then ENV="ig_small_gamble"; UTILITY="cobb_douglas_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 20 ]; then ENV="ig_small_gamble"; UTILITY="leontief_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 30 ]; then ENV="ig_sticky";       UTILITY="cobb_douglas_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 40 ]; then ENV="ig_sticky";       UTILITY="leontief_ig"
elif [ ${SLURM_ARRAY_TASK_ID} -le 50 ]; then ENV="ig_distortion";   UTILITY="cobb_douglas_ig"
else                                      ENV="ig_distortion";   UTILITY="leontief_ig"
fi

# Agent + seed within each 10-job block
if [ ${TASK_ID_IN_BLOCK} -le 5 ]; then
  AGENT="scalar_mo_gz"   # ESR
  NETWORK="scalar"
  SEED=${TASK_ID_IN_BLOCK}
else
  AGENT="vector_mo_gz"   # SER
  NETWORK="vector"
  SEED=$((TASK_ID_IN_BLOCK - 5))
fi

# ------------- Naming / Grouping -------------
GROUP_NAME="norm_scaled__${ENV}_${UTILITY}"
RUN_PREFIX="norm_scaled"
echo "LAUNCHING ${SLURM_ARRAY_TASK_ID}: Group=${GROUP_NAME}, Agent=${AGENT}, Seed=${SEED}"

# ------------- Overrides specific to this sweep -------------
# Use the split Dirichlet with smaller training epsilon; eval noise off.
DIR_OVR="agent.dirichlet_alpha=0.3 agent.dirichlet_epsilon=0.15 agent.dirichlet_epsilon_eval=0.0 agent.add_dirichlet_noise=true"

# Stronger search for non-linear utilities
SEARCH_OVR="agent.num_rollouts=1000 agent.c_visit=30.0"

# Evaluate with more episodes
EVAL_OVR="experiment.eval_episodes=100"

# Tag/label runs clearly
LOG_OVR="logger.group_name=${GROUP_NAME} logger.prefix=${RUN_PREFIX} logger.project=hail_v2"

# If you patched _gumbel_q_utilities to normalise internally, no extra flag is needed.
# If instead you exposed a toggle, add it here (e.g., agent.normalise_gumbel=true).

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
    ${SEARCH_OVR} \
    ${EVAL_OVR}

echo "--- JOB ${SLURM_ARRAY_TASK_ID} (${GROUP_NAME} - ${AGENT} - Seed ${SEED}) COMPLETED ---"

