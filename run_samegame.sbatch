#!/bin/bash

#SBATCH --job-name=momarl_samegame
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --array=1-20       # Launch 20 parallel jobs (4 agents x 5 seeds)
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/momarl_samegame_%A_%a.out

# --- Environment Setup ---
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/../momaland/.venv/bin/activate"

# --- Task-Specific Configuration ---
# Use the SLURM_ARRAY_TASK_ID to select the configuration for this job
if [ ${SLURM_ARRAY_TASK_ID} -le 5 ]; then
    # --- Tasks 1-5: ESR AlphaZero (scalar critic) ---
    SEED=${SLURM_ARRAY_TASK_ID}
    AGENT="scalar_mo_az"
    NETWORK="scalar"
    echo "LAUNCHING SameGame ESR AlphaZero RUN with Seed ${SEED}"

elif [ ${SLURM_ARRAY_TASK_ID} -le 10 ]; then
    # --- Tasks 6-10: SER AlphaZero (vector critic) ---
    SEED=$((SLURM_ARRAY_TASK_ID - 5))
    AGENT="vector_mo_az"
    NETWORK="vector"
    echo "LAUNCHING SameGame SER AlphaZero RUN with Seed ${SEED}"

elif [ ${SLURM_ARRAY_TASK_ID} -le 15 ]; then
    # --- Tasks 11-15: ESR GumbelZero (scalar critic) ---
    SEED=$((SLURM_ARRAY_TASK_ID - 10))
    AGENT="scalar_mo_gz"
    NETWORK="scalar"
    echo "LAUNCHING SameGame ESR GumbelZero RUN with Seed ${SEED}"

else
    # --- Tasks 16-20: SER GumbelZero (vector critic) ---
    SEED=$((SLURM_ARRAY_TASK_ID - 15))
    AGENT="vector_mo_gz"
    NETWORK="vector"
    echo "LAUNCHING SameGame SER GumbelZero RUN with Seed ${SEED}"
fi

# --- Execute the Single-Worker Experiment ---
cd ${EXP_DIR}
python run_experiment.py \
    --agent ${AGENT} \
    --network ${NETWORK} \
    --environment samegame \
    --utility leontief_samegame \
    --experiment hpc_synchronous \
    --override_config experiment.seed=${SEED}

echo "--- JOB ${SLURM_ARRAY_TASK_ID} (${AGENT} Seed ${SEED}) COMPLETED ---"

