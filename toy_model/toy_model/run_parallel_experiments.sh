#!/bin/bash

# Create directories for each training size
for size in 100 500 1000 2000 5000 10000; do
    # Create directory for this size
    dir="experiment_${size}"
    mkdir -p $dir
    
    # # Run the experiment in the background
    # cd $dir
    # python ../unet_overfitting_test.py $size > training.log 2>&1 &
    # python ../unet_overfitting_test.py 100
    # cd ..
    
    # echo "Started experiment for train_size=$size in directory $dir"
done

# echo "All experiments started. Check individual directories for logs."
# echo "To monitor progress:"
# echo "  - Check training.log in each experiment directory"
# echo "  - Look for best_model_${size}.pt files"
# echo "  - Monitor GPU usage with nvidia-smi"
# echo ""
# echo "Note: train_size=100 was skipped as it's already running" 