#!/bin/bash
# Script to submit individual SLURM jobs for each frequency and simulation range combination
# Total: 12 jobs (4 frequencies × 3 simulation ranges)

# Create logs directory if it doesn't exist
mkdir -p logs

echo "========================================================================"
echo "Submitting 12 separate SLURM jobs for T and E mode processing"
echo "Each job: 250GB memory, 24 hours"
echo "========================================================================"
echo ""

# Define frequency and simulation ranges
FREQUENCIES=(95 145 220 270)
SIM_RANGES=("0 50" "51 100" "101 150")

# Counter for tracking
JOB_COUNT=0

# Loop through each frequency
for FREQ in "${FREQUENCIES[@]}"; do
    # Loop through each simulation range
    for RANGE in "${SIM_RANGES[@]}"; do
        # Parse the range into start and end
        read START_SIM END_SIM <<< "$RANGE"
        
        JOB_COUNT=$((JOB_COUNT + 1))
        
        # Create job name
        JOB_NAME="dust_T_E_f${FREQ}_s${START_SIM}-${END_SIM}"
        
        echo "Submitting job ${JOB_COUNT}/12: ${JOB_NAME}"
        
        # Submit the SLURM job
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=hshao@alumni.princeton.edu

echo "========================================================================"
echo "Job: ${JOB_NAME}"
echo "Frequency: ${FREQ} GHz"
echo "Simulation Range: ${START_SIM}-${END_SIM}"
echo "========================================================================"
echo ""

# Run the Python script
python /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/analyze_multi_freq_dust_filaments_T_E.py \
    --start_sim ${START_SIM} \
    --end_sim ${END_SIM} \
    --freq ${FREQ} \
    --save_to_tigress

# Check exit status
if [ \$? -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "SUCCESS: Completed freq ${FREQ} GHz, sims ${START_SIM}-${END_SIM}"
    echo "========================================================================"
    echo ""
    echo "Output files:"
    echo "  - /tigress/hshao/DustFilaments_data/concatenated_patches_T_E/sim${START_SIM}-${END_SIM}_freq${FREQ}_E_patches.npy"
    echo "  - /tigress/hshao/DustFilaments_data/concatenated_patches_T_E/sim${START_SIM}-${END_SIM}_freq${FREQ}_T_patches.npy"
else
    echo ""
    echo "========================================================================"
    echo "ERROR: Failed for freq ${FREQ} GHz, sims ${START_SIM}-${END_SIM}"
    echo "========================================================================"
    exit 1
fi
EOF
        
        # Brief pause to avoid overwhelming the scheduler
        sleep 0.5
    done
done

echo ""
echo "========================================================================"
echo "All 12 jobs submitted successfully!"
echo "========================================================================"
echo ""
echo "Check job status with: squeue -u \$USER"
echo "Monitor logs in: logs/"
echo ""
echo "Expected output files (24 total) in:"
echo "  /tigress/hshao/DustFilaments_data/concatenated_patches_T_E/"
echo ""
echo "Job naming convention: dust_T_E_f{FREQ}_s{START}-{END}"
echo ""
echo "Examples:"
echo "  dust_T_E_f95_s0-50      (95 GHz, sims 0-50)"
echo "  dust_T_E_f145_s51-100   (145 GHz, sims 51-100)"
echo "  dust_T_E_f220_s101-150  (220 GHz, sims 101-150)"
echo "  dust_T_E_f270_s0-50     (270 GHz, sims 0-50)"
echo "  ... etc"
echo ""
echo "========================================================================"

