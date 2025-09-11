#!/bin/bash

#SBATCH --job-name=momarl_final_gz
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-10       # Launch 10 jobs (2 agents x 5 seeds)
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/small_gamble_%A_%a.out

# --- Environment Setup ---
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/.venv/bin/activate"

# --- Task-Specific Configuration ---
if [ ${SLURM_ARRAY_TASK_ID} -le 5 ]; then
    # --- Tasks 1-5: ESR GumbelZero (scalar critic) ---
    AGENT="scalar_mo_gz"
    NETWORK="scalar"
    SEED=${SLURM_ARRAY_TASK_ID}
else
    # --- Tasks 6-10: SER GumbelZero (vector critic) ---
    AGENT="vector_mo_gz"
    NETWORK="vector"
    SEED=$((SLURM_ARRAY_TASK_ID - 5))
fi

echo "LAUNCHING GAMBLER'S CHOICE: Agent=${AGENT}, Seed=${SEED}"

# --- Execute the Experiment ---
cd ${EXP_DIR}
python run_experiment.py \
    --agent ${AGENT} \
    --network ${NETWORK} \
    --environment ig_small_gamble \
    --utility leontief_ig \
    --experiment hpc_synchronous \
    --override_config experiment.seed=${SEED} logger.group_name="Small_Gambler"

echo "--- JOB ${SLURM_ARRAY_TASK_ID} (${AGENT} Seed ${SEED}) COMPLETED ---"

