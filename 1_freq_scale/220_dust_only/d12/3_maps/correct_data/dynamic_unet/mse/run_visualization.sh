#!/bin/bash

# Loop through slurm folders 0-5
for i in {0..5}
do
    # Check if the slurm folder exists
    if [ -d "slurm$i" ]; then
        echo "Processing slurm$i folder..."
        
        # Change to the slurm folder
        cd "slurm$i"
        
        # Loop through ranks 0-2
        for j in {0..2}
        do
            echo "Running visualization for rank $j"
            python ../visualize_best_model.py --rank $j --num_samples 1000 --fp16 --no-visualize
        done
        
        # Return to the parent directory
        cd ..
    else
        echo "Warning: slurm$i folder not found"
    fi
done 
