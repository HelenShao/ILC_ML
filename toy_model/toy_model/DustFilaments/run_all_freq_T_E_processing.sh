#!/bin/bash
#SBATCH --job-name=dust_T_E_all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/dust_T_E_processing_%j.out
#SBATCH --error=logs/dust_T_E_processing_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

# Define frequency and simulation ranges
FREQUENCIES=(95 145 220 270)
SIM_RANGES=("0 50" "51 100" "101 150")

echo "========================================================================"
echo "Starting Multi-Frequency T and E Mode Processing"
echo "Processing 4 frequencies × 3 simulation ranges = 12 total runs"
echo "========================================================================"
echo ""

# Counter for tracking progress
TOTAL_RUNS=12
CURRENT_RUN=0

# Loop through each frequency
for FREQ in "${FREQUENCIES[@]}"; do
    echo "========================================================================"
    echo "FREQUENCY: ${FREQ} GHz"
    echo "========================================================================"
    
    # Loop through each simulation range
    for RANGE in "${SIM_RANGES[@]}"; do
        CURRENT_RUN=$((CURRENT_RUN + 1))
        
        # Parse the range into start and end
        read START_SIM END_SIM <<< "$RANGE"
        
        echo ""
        echo "------------------------------------------------------------------------"
        echo "Run ${CURRENT_RUN}/${TOTAL_RUNS}: Processing freq ${FREQ} GHz, sims ${START_SIM}-${END_SIM}"
        echo "------------------------------------------------------------------------"
        
        # Run the Python script
        python analyze_multi_freq_dust_filaments_T_E.py \
            --start_sim ${START_SIM} \
            --end_sim ${END_SIM} \
            --freq ${FREQ} \
            --save_to_tigress
        
        # Check if the command succeeded
        if [ $? -eq 0 ]; then
            echo "✓ Successfully completed: freq ${FREQ} GHz, sims ${START_SIM}-${END_SIM}"
        else
            echo "✗ ERROR: Failed for freq ${FREQ} GHz, sims ${START_SIM}-${END_SIM}"
            echo "Continuing with next run..."
        fi
        
        echo ""
    done
    
    echo ""
done

echo "========================================================================"
echo "ALL PROCESSING COMPLETE!"
echo "========================================================================"
echo ""
echo "Output files saved to: /tigress/hshao/DustFilaments_data/concatenated_patches_T_E/"
echo ""
echo "Expected files (24 total - 2 per run):"
echo "  Frequency 95 GHz:"
echo "    - sim0-50_freq95_E_patches.npy"
echo "    - sim0-50_freq95_T_patches.npy"
echo "    - sim51-100_freq95_E_patches.npy"
echo "    - sim51-100_freq95_T_patches.npy"
echo "    - sim101-150_freq95_E_patches.npy"
echo "    - sim101-150_freq95_T_patches.npy"
echo ""
echo "  Frequency 145 GHz:"
echo "    - sim0-50_freq145_E_patches.npy"
echo "    - sim0-50_freq145_T_patches.npy"
echo "    - sim51-100_freq145_E_patches.npy"
echo "    - sim51-100_freq145_T_patches.npy"
echo "    - sim101-150_freq145_E_patches.npy"
echo "    - sim101-150_freq145_T_patches.npy"
echo ""
echo "  Frequency 220 GHz:"
echo "    - sim0-50_freq220_E_patches.npy"
echo "    - sim0-50_freq220_T_patches.npy"
echo "    - sim51-100_freq220_E_patches.npy"
echo "    - sim51-100_freq220_T_patches.npy"
echo "    - sim101-150_freq220_E_patches.npy"
echo "    - sim101-150_freq220_T_patches.npy"
echo ""
echo "  Frequency 270 GHz:"
echo "    - sim0-50_freq270_E_patches.npy"
echo "    - sim0-50_freq270_T_patches.npy"
echo "    - sim51-100_freq270_E_patches.npy"
echo "    - sim51-100_freq270_T_patches.npy"
echo "    - sim101-150_freq270_E_patches.npy"
echo "    - sim101-150_freq270_T_patches.npy"
echo ""
echo "========================================================================"

