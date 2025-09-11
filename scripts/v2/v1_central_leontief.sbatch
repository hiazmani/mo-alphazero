#!/bin/bash
#SBATCH --job-name=v1_central_leo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-10
#SBATCH --nodelist=node[101-103]
#SBATCH --exclude=master
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/v2_v1_central_leo_%A_%a.out

export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"
mkdir -p logs
export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/.venv/bin/activate"
cd "${EXP_DIR}"

TASK=$SLURM_ARRAY_TASK_ID
INBLOCK=$(( (TASK - 1) % 10 + 1 ))
ENV="ig_small_gamble_v1_central"
UTILITY="leontief_ig"

if [ ${INBLOCK} -le 5 ]; then
  AGENT="scalar_mo_gz"; NETWORK="scalar"; SEED=${INBLOCK}
else
  AGENT="vector_mo_gz"; NETWORK="vector"; SEED=$((INBLOCK - 5))
fi

GROUP="v2__${ENV}_${UTILITY}"
PREFIX="v2"

DIR_OVR="agent.dirichlet_alpha=0.3 agent.dirichlet_epsilon=0.15 agent.dirichlet_epsilon_eval=0.0 agent.add_dirichlet_noise=true"
SEARCH_OVR="agent.num_rollouts=1000 agent.c_visit=30.0"
EVAL_OVR="experiment.eval_episodes=100"
LOG_OVR="logger.group_name=${GROUP} logger.prefix=${PREFIX}"

echo "Launching ${TASK}: ${GROUP} | ${AGENT} | seed=${SEED}"
python run_experiment.py \
  --agent "${AGENT}" --network "${NETWORK}" \
  --environment "${ENV}" --utility "${UTILITY}" \
  --experiment hpc_synchronous \
  --override_config experiment.seed=${SEED} ${LOG_OVR} ${DIR_OVR} ${SEARCH_OVR} ${EVAL_OVR}

