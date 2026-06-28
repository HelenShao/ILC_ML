#!/usr/bin/env python3
"""
Simple example script to run Optuna hyperparameter optimization for U-Net.
This script demonstrates how to use the Optuna integration with your existing U-Net code.
"""

import numpy as np
import pickle
import os
import sys

# Add parent directory to path for relative imports
# This allows the script to be run from anywhere
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from optuna_optimization import run_optuna_optimization, train_best_model
    from unet import organize_numpy_arrays
except ImportError:
    # If running as module, try relative imports
    from .optuna_optimization import run_optuna_optimization, train_best_model
    from ..unet import organize_numpy_arrays

def main():
    """Run Optuna optimization for DustFilaments model"""
    
    print("="*60)
    print("OPTUNA HYPERPARAMETER OPTIMIZATION FOR U-NET")
    print("="*60)
    
    # Data paths
    input_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_small.npy"
    target_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_large.npy"
    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.npz"
    
    # Check if files exist
    for file_path in [input_file, target_file, init_weights_file]:
        if not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            return
    
    print("Loading data...")
    
    # Load data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)
    
    print(f"Input patches shape: {input_patches.shape}")
    print(f"Target patches shape: {target_patches.shape}")
    
    # Load initialization statistics for normalization
    npz_data = np.load(init_weights_file)
    stats_dict = {
        "train_x_mean": float(npz_data['train_x_mean']),
        "train_x_std": float(npz_data['train_x_std']),
        "train_y_mean": float(npz_data['train_y_mean']),
        "train_y_std": float(npz_data['train_y_std'])
    }
    
    # Save as pickle
    pickle_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(stats_dict, f)
    
    print("Statistics loaded and saved to pickle format")
    
    # NOTE: We are normalizing the data using global statistics before creating image_dict
    # This is z-score standardization: (x - mean) / std
    print("\nNormalizing data using global statistics...")
    
    # Normalize input patches
    input_patches_normalized = (input_patches - stats_dict['train_x_mean']) / (stats_dict['train_x_std'] + 1e-8)
    
    # Normalize target patches  
    target_patches_normalized = (target_patches - stats_dict['train_y_mean']) / (stats_dict['train_y_std'] + 1e-8)
    
    # Verify normalization worked correctly
    print("\nVerifying normalization:")
    print(f"Original input - Mean: {np.mean(input_patches):.6f}, Std: {np.std(input_patches):.6f}")
    print(f"Normalized input - Mean: {np.mean(input_patches_normalized):.6f}, Std: {np.std(input_patches_normalized):.6f}")
    print(f"Original target - Mean: {np.mean(target_patches):.6f}, Std: {np.std(target_patches):.6f}")
    print(f"Normalized target - Mean: {np.mean(target_patches_normalized):.6f}, Std: {np.std(target_patches_normalized):.6f}")
    
    # Check that normalization is close to expected values (mean~0, std~1)
    input_mean_check = abs(np.mean(input_patches_normalized)) < 0.1
    input_std_check = abs(np.std(input_patches_normalized) - 1.0) < 0.1
    target_mean_check = abs(np.mean(target_patches_normalized)) < 0.1
    target_std_check = abs(np.std(target_patches_normalized) - 1.0) < 0.1
    
    print(f"Input normalization check - Mean~0: {input_mean_check}, Std~1: {input_std_check}")
    print(f"Target normalization check - Mean~0: {target_mean_check}, Std~1: {target_std_check}")
    
    if not all([input_mean_check, input_std_check, target_mean_check, target_std_check]):
        print("WARNING: Normalization may not be working as expected!")
    else:
        print("✓ Normalization verified successfully!")
    
    # Organize normalized data
    image_dict = organize_numpy_arrays(
        input_data=input_patches_normalized,
        target_data=target_patches_normalized,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_state=42
    )
    
    # =============================================================================
    # TWO-STEP TRAINING PROCESS
    # =============================================================================
    # This optimization uses a two-phase approach:
    #
    # PHASE 1: OPTIMIZATION PHASE (Fast Training)
    # - Purpose: Quickly evaluate different hyperparameter combinations
    # - Duration: 20 trials × 50 epochs each = 1,000 total training epochs
    # - Goal: Identify which hyperparameters work well
    # - Features: Early stopping, pruning of bad trials, fast evaluation
    #
    # PHASE 2: FULL TRAINING PHASE (Complete Training)
    # - Purpose: Train the best model to completion
    # - Duration: 1 trial × 100 epochs = 100 training epochs
    # - Goal: Ensure the best model reaches full potential
    # - Features: Complete training, proper convergence, production-ready model
    #
    # This approach balances speed (Phase 1) with quality (Phase 2)
    # =============================================================================
    
    # Configuration
    n_trials = 20  # Start with fewer trials for testing
    optimization_epochs = 50  # Reduced epochs for faster optimization
    full_training_epochs = 100  # Full training epochs for best model
    
    print(f"\n" + "="*60)
    print("TWO-STEP TRAINING PROCESS")
    print("="*60)
    print(f"PHASE 1: Optimization Phase")
    print(f"  - {n_trials} trials × {optimization_epochs} epochs each")
    print(f"  - Purpose: Find best hyperparameters quickly")
    print(f"  - Features: Early stopping, pruning, fast evaluation")
    print(f"")
    print(f"PHASE 2: Full Training Phase")
    print(f"  - 1 trial × {full_training_epochs} epochs")
    print(f"  - Purpose: Train best model to completion")
    print(f"  - Features: Complete training, proper convergence")
    print(f"="*60)
    
    # Run optimization
    study, objective = run_optuna_optimization(
        train_size="full_dataset",
        val_size="full_dataset", 
        toy_model="DustFilaments",
        image_dict=image_dict,
        init_weights_stats=pickle_file,
        n_trials=n_trials
    )
    
    print("\n" + "="*60)
    print("OPTIMIZATION COMPLETED!")
    print("="*60)
    
    # Print best results
    print(f"Best trial number: {study.best_trial.number}")
    print(f"Best validation loss: {study.best_trial.value:.6f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")
    
    # Train the best model with full training
    print(f"\nTraining best model with full training ({full_training_epochs} epochs)...")
    
    best_model, final_loss, train_losses, val_losses = train_best_model(
        study, objective, "full_dataset", "full_dataset", "DustFilaments",
        image_dict=image_dict, 
        init_weights_stats=pickle_file, 
        full_epochs=full_training_epochs
    )
    
    print(f"\nFinal training completed!")
    print(f"Best optimized model validation loss: {final_loss:.6f}")
    print(f"Results saved in: {objective.output_dir}")
    
    # Print summary of what was saved
    print("\nFiles created:")
    print(f"  - Best parameters: {objective.output_dir}/best_params_DustFilaments.json")
    print(f"  - All trials: {objective.output_dir}/all_trials_DustFilaments.json")
    print(f"  - Optimization plots: {objective.output_dir}/optimization_plots_DustFilaments.png")
    print(f"  - Best model: {objective.output_dir}/best_optimized_model_DustFilaments.pt")
    
    print("\n" + "="*60)
    print("OPTIMIZATION COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main() 