#!/bin/bash
#SBATCH --job-name=dustfil_batch
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=72:00:00
#SBATCH --array=1-50
#SBATCH --output=slurm-%A_%a.out
#SBATCH --mail-type=begin
#SBATCH --mail-type=end
#SBATCH --mail-type=fail
#SBATCH --mail-user=hshao@princeton.edu

# Load environment
module purge
module load anaconda3/2021.11
conda activate dustfilaments

# Set OpenMP threads to match cpus-per-task
export OMP_NUM_THREADS=8

# Prepare simulation parameters
NSIDE=1024
NFIL=180500000
FREQ=220.0
ELL_LIMIT=2000

# Generate a unique seed based on the array task ID
# Use a large prime number as a base to reduce seed correlation
SEED=$((42424242 + SLURM_ARRAY_TASK_ID * 104729))

# Create a unique parameter file for each array job
PARAM_FILE="test_params_${SLURM_ARRAY_TASK_ID}.yml"

# Log simulation parameters and label
echo "=================================================================================="
echo "                              SLURM JOB STARTED"
echo "=================================================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Nodes: $SLURM_NNODES"
echo "Tasks: $SLURM_NTASKS"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "Memory per CPU: $SLURM_MEM_PER_CPU"
echo "Time limit: $SLURM_TIME_LIMIT"
echo "Start time: $(date)"
echo ""

echo "=================================================================================="
echo "                              SIMULATION PARAMETERS"
echo "=================================================================================="
echo "Reading parameters from: $PARAM_FILE"
echo ""
echo "nside: $NSIDE"
echo "Nfil: $NFIL"
echo "label: test_nside${NSIDE}_nfil${NFIL}_lmax${ELL_LIMIT}_f${FREQ}_run${SLURM_ARRAY_TASK_ID}"
echo "freqs: [${FREQ}]"
echo "ell_limit: $ELL_LIMIT"
echo "Nthreads: $SLURM_CPUS_PER_TASK"
echo "Seed: $SEED"
echo ""

echo "=================================================================================="
echo "                              JOB EXECUTION"
echo "=================================================================================="
echo "Running: mpiexec -n $SLURM_NTASKS python Example-script.py $PARAM_FILE"
echo ""

# Create parameter file
cat << EOF > $PARAM_FILE
nside: $NSIDE
Nfil: $NFIL
label: test_nside${NSIDE}_nfil${NFIL}_lmax${ELL_LIMIT}_f${FREQ}_run${SLURM_ARRAY_TASK_ID}
freqs: [${FREQ}]
ell_limit: ${ELL_LIMIT}
Nthreads: ${SLURM_CPUS_PER_TASK}
seed: ${SEED}  # Unique seed for each simulation
EOF

# Run the simulation
SECONDS=0
mpiexec -n 16 python Example-script.py $PARAM_FILE

# Log completion
echo ""
echo "=================================================================================="
echo "                              JOB COMPLETED"
echo "=================================================================================="
echo "End time: $(date)"
echo "Job duration: $SECONDS seconds"
echo "Output label: test_nside${NSIDE}_nfil${NFIL}_lmax${ELL_LIMIT}_f${FREQ}_run${SLURM_ARRAY_TASK_ID}"
echo "=================================================================================="

# Optional: Clean up parameter file after simulation
rm $PARAM_FILE 