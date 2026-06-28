#!/bin/bash

# Create a log directory
mkdir -p logs

# Function to run visualization with error handling
run_visualization() {
    local model_type=$1
    local train_size=$2
    
    echo "Running visualization for ${model_type} with train_size=${train_size}"
    echo "Starting at $(date)"
    
    # Run the visualization script
    python visualize_results.py \
        --model_type ${model_type} \
        --train_size ${train_size} \
        2>&1 | tee "logs/visualization_${model_type}_${train_size}.log"
    
    # Check if the command was successful
    if [ $? -eq 0 ]; then
        echo "Successfully completed visualization for ${model_type} with train_size=${train_size}"
        echo "Completed at $(date)"
        echo "----------------------------------------"
    else
        echo "Error running visualization for ${model_type} with train_size=${train_size}"
        echo "Failed at $(date)"
        echo "----------------------------------------"
        return 1
    fi
}

# Define the configurations to run
model_types=("scale_mod" "simple_scaling")
train_sizes=(100 500 1000 2000 5000 10000)

# Create a summary log file
summary_log="logs/visualization_summary.log"
echo "Visualization Run Summary" > ${summary_log}
echo "Started at: $(date)" >> ${summary_log}
echo "----------------------------------------" >> ${summary_log}

# Run visualizations for all configurations
for model_type in "${model_types[@]}"; do
    for train_size in "${train_sizes[@]}"; do
        echo "Processing ${model_type} with train_size=${train_size}" >> ${summary_log}
        if run_visualization ${model_type} ${train_size}; then
            echo "Status: SUCCESS" >> ${summary_log}
        else
            echo "Status: FAILED" >> ${summary_log}
        fi
        echo "----------------------------------------" >> ${summary_log}
    done
done

# Add completion message to summary
echo "All visualizations completed at: $(date)" >> ${summary_log}
echo "----------------------------------------" >> ${summary_log}

echo "All visualizations completed!"
echo "Check logs/visualization_summary.log for a summary of the run"

# Run visualization for each training size
for size in 100 500 1000 2000 5000 10000; do
    echo "Running visualization for train_size=$size"
    # Change to the experiment directory
    cd "experiment_${size}"
    # Run visualization using the stats from this experiment's directory
    python ../visualize_results.py --train_size $size --model_type scale_mod --num_samples 10
    # Go back to main directory
    cd ..
done

echo "All visualizations completed!"
echo "Check experiment_*/results_scale_mod/visualizations_*/ for the output"