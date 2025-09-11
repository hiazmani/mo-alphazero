#!/bin/bash

#SBATCH --job-name=ig_linear_mo_az
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2  # A couple of cores is fine for a single run
#SBATCH --mem=8gb
#SBATCH --array=1-10       # Launch 10 parallel jobs for 5 seeds each
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --output=logs/linear_ig_%A_%a.out

# --- Environment Setup ---
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
EXP_DIR="${PROJ_DIR}/mo_alphazero/experiments"

export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/.venv/bin/activate"

# --- Task-Specific Configuration ---
# Use the SLURM_ARRAY_TASK_ID to select the configuration for this job
if [ ${SLURM_ARRAY_TASK_ID} -le 5 ]; then
    # --- Tasks 1-5: ESR Agent (scalar critic) ---
    SEED=${SLURM_ARRAY_TASK_ID}
    AGENT="scalar_mo_gz"
    NETWORK="scalar"
    echo "LAUNCHING ESR RUN with Seed ${SEED}"
else
    # --- Tasks 6-10: SER Agent (vector critic) ---
    SEED=$((SLURM_ARRAY_TASK_ID - 5))
    AGENT="vector_mo_gz"
    NETWORK="vector"
    echo "LAUNCHING SER RUN with Seed ${SEED}"
fi

# --- Execute the Single-Worker Experiment ---
cd ${EXP_DIR}
python run_experiment.py \
    --agent ${AGENT} \
    --network ${NETWORK} \
    --environment ig_easy \
    --utility linear_ig \
    --experiment hpc_synchronous \
    --override_config experiment.seed=${SEED} logger.prefix="LINEAR" 
echo "--- JOB ${SLURM_ARRAY_TASK_ID} (Seed ${SEED}) COMPLETED ---"
