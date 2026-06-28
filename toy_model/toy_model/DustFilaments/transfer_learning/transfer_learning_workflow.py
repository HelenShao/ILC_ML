#!/usr/bin/env python3
"""
Transfer Learning Workflow for U-Net Training

This script demonstrates how to:
1. Train a model on a large dataset (pre-training)
2. Use transfer learning to fine-tune on a smaller dataset

Usage:
    # Step 1: Train on large dataset
    python unet.py  # This trains on full DustFilaments dataset
    
    # Step 2: Transfer learning on smaller dataset
    python unet.py --transfer experiment_full_dataset/results_DustFilaments/best_model_800_100.pt --lr-factor 0.1
    
    # Step 3: Transfer learning with frozen encoder
    python unet.py --transfer experiment_full_dataset/results_DustFilaments/best_model_800_100.pt --freeze-encoder --lr-factor 0.01
"""

import os
import sys
import torch
import numpy as np
import pickle
from unet import main, main_transfer_learning, organize_numpy_arrays

def create_smaller_dataset(image_dict, subset_ratio=0.2, random_state=42):
    """
    Create a smaller subset of the dataset for transfer learning experiments
    
    Args:
        image_dict: Full dataset dictionary
        subset_ratio: Fraction of data to use (0.1 = 10% of data)
        random_state: Random seed for reproducibility
    
    Returns:
        Smaller dataset dictionary
    """
    print(f"Creating smaller dataset with {subset_ratio*100}% of original data...")
    
    # Set random seed
    np.random.seed(random_state)
    
    # Get original dataset sizes
    n_train = len(image_dict['train']['input'])
    n_val = len(image_dict['valid']['input'])
    n_test = len(image_dict['test']['input'])
    
    print(f"Original dataset sizes: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Calculate new sizes
    n_train_small = int(n_train * subset_ratio)
    n_val_small = int(n_val * subset_ratio)
    n_test_small = int(n_test * subset_ratio)
    
    print(f"New dataset sizes: Train={n_train_small}, Val={n_val_small}, Test={n_test_small}")
    
    # Create random indices
    train_indices = np.random.choice(n_train, n_train_small, replace=False)
    val_indices = np.random.choice(n_val, n_val_small, replace=False)
    test_indices = np.random.choice(n_test, n_test_small, replace=False)
    
    # Create smaller dataset
    small_image_dict = {
        'train': {
            'input': image_dict['train']['input'][train_indices],
            'target': image_dict['train']['target'][train_indices]
        },
        'valid': {
            'input': image_dict['valid']['input'][val_indices],
            'target': image_dict['valid']['target'][val_indices]
        },
        'test': {
            'input': image_dict['test']['input'][test_indices],
            'target': image_dict['test']['target'][test_indices]
        }
    }
    
    return small_image_dict

def run_pretraining(image_dict, init_weights_stats):
    """
    Step 1: Train the model on the full dataset (pre-training)
    """
    print("\n" + "="*60)
    print("STEP 1: PRE-TRAINING ON FULL DATASET")
    print("="*60)
    
    # This will train on the full dataset
    main(image_dict=image_dict, init_weights_stats=init_weights_stats)
    
    print("\nPre-training completed!")
    print("Best model saved to: experiment_full_dataset/results_DustFilaments/best_model_800_100.pt")

def run_transfer_learning(pretrained_model_path, small_image_dict, init_weights_stats, 
                         freeze_encoder=False, freeze_decoder=False, lr_factor=0.1):
    """
    Step 2: Transfer learning on smaller dataset
    """
    print("\n" + "="*60)
    print("STEP 2: TRANSFER LEARNING ON SMALLER DATASET")
    print("="*60)
    
    # Set up command line arguments for transfer learning
    original_argv = sys.argv.copy()
    
    # Build transfer learning command
    transfer_args = ["unet.py", "--transfer", pretrained_model_path]
    
    if freeze_encoder:
        transfer_args.append("--freeze-encoder")
    if freeze_decoder:
        transfer_args.append("--freeze-decoder")
    
    transfer_args.extend(["--lr-factor", str(lr_factor)])
    
    # Replace sys.argv for the transfer learning call
    sys.argv = transfer_args
    
    try:
        # Run transfer learning
        main_transfer_learning(pretrained_model_path, small_image_dict, init_weights_stats)
    finally:
        # Restore original argv
        sys.argv = original_argv
    
    print("\nTransfer learning completed!")

def compare_results():
    """
    Step 3: Compare results between pre-training and transfer learning
    """
    print("\n" + "="*60)
    print("STEP 3: COMPARING RESULTS")
    print("="*60)
    
    # Load and compare training curves
    pretrain_losses_file = "experiment_full_dataset/results_DustFilaments/losses_800_100.txt"
    transfer_losses_file = "experiment_full_dataset/results_DustFilaments_transfer/losses_800_100.txt"
    
    if os.path.exists(pretrain_losses_file) and os.path.exists(transfer_losses_file):
        print("Training curves saved to:")
        print(f"  Pre-training: {pretrain_losses_file}")
        print(f"  Transfer learning: {transfer_losses_file}")
        
        # You can add code here to plot and compare the results
        print("\nTo compare results, check the training curves and final validation losses.")
    else:
        print("Training files not found. Make sure both pre-training and transfer learning completed successfully.")

def main_workflow():
    """
    Complete transfer learning workflow
    """
    print("TRANSFER LEARNING WORKFLOW FOR U-NET")
    print("="*60)
    
    # Load your DustFilaments data
    print("Loading DustFilaments data...")
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_global_pixel_statistics.npz"
    
    # Load the .npz file and convert to pickle format
    npz_data = np.load(init_weights_file)
    stats_dict = {
        "train_x_mean": float(npz_data['train_x_mean']),
        "train_x_std": float(npz_data['train_x_std']),
        "train_y_mean": float(npz_data['train_y_mean']),
        "train_y_std": float(npz_data['train_y_std'])
    }
    
    # Save as pickle file
    pickle_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(stats_dict, f)
    
    print("init_weights_stats['train_y_mean']", stats_dict['train_y_mean'])

    # Load data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)

    # Organize the full dataset
    full_image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42
    )
    
    # Check if pre-trained model exists
    pretrained_model_path = "experiment_full_dataset/results_DustFilaments/best_model_800_100.pt"
    
    if not os.path.exists(pretrained_model_path):
        print(f"Pre-trained model not found at {pretrained_model_path}")
        print("Starting pre-training...")
        run_pretraining(full_image_dict, pickle_file)
    else:
        print(f"Pre-trained model found at {pretrained_model_path}")
    
    # Create smaller dataset for transfer learning
    small_image_dict = create_smaller_dataset(full_image_dict, subset_ratio=0.2)
    
    # Run transfer learning experiments
    print("\nRunning transfer learning experiments...")
    
    # Experiment 1: Full fine-tuning
    print("\nExperiment 1: Full fine-tuning (all layers)")
    run_transfer_learning(pretrained_model_path, small_image_dict, pickle_file, 
                         freeze_encoder=False, freeze_decoder=False, lr_factor=0.1)
    
    # Experiment 2: Frozen encoder
    print("\nExperiment 2: Frozen encoder")
    run_transfer_learning(pretrained_model_path, small_image_dict, pickle_file, 
                         freeze_encoder=True, freeze_decoder=False, lr_factor=0.01)
    
    # Experiment 3: Frozen decoder
    print("\nExperiment 3: Frozen decoder")
    run_transfer_learning(pretrained_model_path, small_image_dict, pickle_file, 
                         freeze_encoder=False, freeze_decoder=True, lr_factor=0.1)
    
    # Compare results
    compare_results()
    
    print("\n" + "="*60)
    print("TRANSFER LEARNING WORKFLOW COMPLETED!")
    print("="*60)
    print("\nResults saved in:")
    print("  experiment_full_dataset/results_DustFilaments/ (pre-training)")
    print("  experiment_full_dataset/results_DustFilaments_transfer/ (transfer learning)")

if __name__ == "__main__":
    main_workflow()
