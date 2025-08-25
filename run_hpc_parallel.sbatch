#!/bin/bash

#SBATCH --job-name=momaland-disco
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --ntasks=1
#SBATCH --mem=4gb
#SBATCH --mail-user=hicham.azmani@vub.be
#SBATCH --mail-type=ALL
#SBATCH --array=1-40  # Launch 40 parallel workers
#SBATCH --output=logs/momarl_sweep_%A_%a.out

# --- Environment Setup ---
export OMP_NUM_THREADS=1
PROJ_DIR="${HOME}/projects/MOMALAND/mo-alphazero"
MO_AZ_DIR="${PROJ_DIR}/mo_alphazero"
OPTIM_DIR="${PROJ_DIR}/mo_alphazero/optimisation"
SWEEP_ID_FILE="${OPTIM_DIR}/my_sweep_ids.txt"

CHKPT_DIR="${HOME}/checkpoints"
BUFFER_DIR="${HOME}/replay_buffers"

export PYTHONPATH="${PYTHONPATH}:${PROJ_DIR}"
source "${PROJ_DIR}/../momaland/.venv/bin/activate"

# --- Step 1: Create Sweeps (only if not already created) ---
# The master task (ID=1) will be responsible for creating the sweeps.
if [ ${SLURM_ARRAY_TASK_ID} -eq 1 ]; then

    echo "Task 1: Cleaning up old sweep ID file..."
    rm -f ${SWEEP_ID_FILE}

    echo "Task 1: Creating WandB sweeps..."
    cd ${OPTIM_DIR}
    python setup_my_sweeps.py
    # Add a small delay to ensure the sweep ID file is written before other tasks try to read it
    sleep 10 
fi

# All tasks wait here until the sweep ID file is created by the master task.
while [ ! -f ${SWEEP_ID_FILE} ]; do
  echo "Waiting for sweep ID file to be created by task 1..."
  sleep 5
done

# --- Step 2: Distribute Workers Across Sweeps ---
# Each worker picks a sweep ID based on its task ID.
NUM_SWEEPS=$(wc -l < "${SWEEP_ID_FILE}")
# Assign this worker to a sweep using the modulo operator
# e.g., Task 1 -> Sweep 1, Task 2 -> Sweep 2, Task 3 -> Sweep 3, Task 4 -> Sweep 1, etc.
LINE_NUM=$(( (${SLURM_ARRAY_TASK_ID} - 1) % ${NUM_SWEEPS} + 1 ))
SWEEP_ID=$(sed -n "${LINE_NUM}p" "${SWEEP_ID_FILE}")

echo "Worker ${SLURM_ARRAY_TASK_ID} assigned to Sweep ID: ${SWEEP_ID}"

# --- Step 3: Run the WandB Agent ---
# Each worker starts pulling jobs from its assigned sweep.
cd ${OPTIM_DIR}
python run_agent.py \
    --sweep_id "${SWEEP_ID}" \
    --experiment hpc_synchronous \
    --logger base \
    --override_config experiment.checkpoint_dir="${CHKPT_DIR}" experiment.buffer_dir="${BUFFER_DIR}"

echo "Worker ${SLURM_ARRAY_TASK_ID} has completed its job."


