#!/usr/bin/env python3
"""
Script to read Optuna database and train UNet using best hyperparameters.

This script:
1. Loads the Optuna study from a database file
2. Retrieves the best hyperparameters found during optimization
3. Trains a UNet model using those hyperparameters
4. Saves the trained model and training history

Usage:
    python train_best_model_from_db.py [database_path] [full_epochs]
    
Example:
    python train_best_model_from_db.py sqlite:///optuna_results_DustFilaments/database.db 200
"""

import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import pickle
import json
import argparse
from datetime import datetime
import logging

# Add parent directory to path for relative imports
# This allows the script to be run from anywhere
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import the existing functions from unet.py and optuna_optimization.py
try:
    from unet import (
        filter_patch, generate_map_pair, calculate_dataset_statistics,
        get_global_statistics, organize_numpy_arrays, SimpleDataset,
        get_gpu_memory_usage, get_system_memory_usage
    )
    from optuna_optimization import OptunaUNetObjective, train_best_model
except ImportError:
    # If running as module, try relative imports
    from ..unet import (
        filter_patch, generate_map_pair, calculate_dataset_statistics,
        get_global_statistics, organize_numpy_arrays, SimpleDataset,
        get_gpu_memory_usage, get_system_memory_usage
    )
    from .optuna_optimization import OptunaUNetObjective, train_best_model

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_study_from_database(database_path, study_name="unet_optimization_DustFilaments"):
    """
    Load Optuna study from database file.
    
    Args:
        database_path (str): Path to the database file
        study_name (str): Name of the study to load
        
    Returns:
        study: Optuna study object
    """
    try:
        # Create storage URL from file path
        if database_path.startswith('sqlite:///'):
            storage_url = database_path
        else:
            storage_url = f"sqlite:///{database_path}"
        
        # Load the study
        study = optuna.load_study(study_name=study_name, storage=storage_url)
        logger.info(f"Successfully loaded study '{study_name}' from {database_path}")
        logger.info(f"Number of trials: {len(study.trials)}")
        logger.info(f"Best trial number: {study.best_trial.number}")
        logger.info(f"Best validation loss: {study.best_trial.value:.6f}")
        
        return study
        
    except Exception as e:
        logger.error(f"Failed to load study from {database_path}: {e}")
        raise

def print_best_hyperparameters(study):
    """
    Print the best hyperparameters found during optimization.
    
    Args:
        study: Optuna study object
    """
    print("\n" + "="*60)
    print("BEST HYPERPARAMETERS FROM OPTUNA OPTIMIZATION")
    print("="*60)
    
    best_params = study.best_trial.params
    print(f"Best trial number: {study.best_trial.number}")
    print(f"Best validation loss: {study.best_trial.value:.6f}")
    print("\nBest hyperparameters:")
    
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    print("="*60)

def load_data_for_training(toy_model="DustFilaments"):
    """
    Load and prepare data for training.
    
    Args:
        toy_model (str): Type of toy model
        
    Returns:
        tuple: (image_dict, init_weights_stats_path)
    """
    if toy_model == "DustFilaments":
        # Data paths for DustFilaments
        input_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_small.npy"
        target_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_large.npy"
        init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.npz"
        
        # Check if files exist
        for file_path in [input_file, target_file, init_weights_file]:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
        
        logger.info("Loading DustFilaments data...")
        
        # Load data
        input_patches = np.load(input_file)
        target_patches = np.load(target_file)
        
        logger.info(f"Input patches shape: {input_patches.shape}")
        logger.info(f"Target patches shape: {target_patches.shape}")
        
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
        
        logger.info("Statistics loaded and saved to pickle format")
        
        # Normalize data using global statistics
        logger.info("Normalizing data using global statistics...")
        
        # Normalize input patches
        input_patches_normalized = (input_patches - stats_dict['train_x_mean']) / (stats_dict['train_x_std'] + 1e-8)
        
        # Normalize target patches  
        target_patches_normalized = (target_patches - stats_dict['train_y_mean']) / (stats_dict['train_y_std'] + 1e-8)
        
        # Verify normalization
        logger.info("Verifying normalization:")
        logger.info(f"Normalized input - Mean: {np.mean(input_patches_normalized):.6f}, Std: {np.std(input_patches_normalized):.6f}")
        logger.info(f"Normalized target - Mean: {np.mean(target_patches_normalized):.6f}, Std: {np.std(target_patches_normalized):.6f}")
        
        # Organize normalized data
        image_dict = organize_numpy_arrays(
            input_data=input_patches_normalized,
            target_data=target_patches_normalized,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_state=42
        )
        
        return image_dict, pickle_file
        
    else:
        raise ValueError(f"Unsupported toy_model: {toy_model}")

def train_model_with_best_params(study, toy_model="DustFilaments", full_epochs=200):
    """
    Train a UNet model using the best hyperparameters from Optuna optimization.
    
    Args:
        study: Optuna study object
        toy_model (str): Type of toy model
        full_epochs (int): Number of epochs for full training
        
    Returns:
        tuple: (model, best_val_loss, train_losses, val_losses)
    """
    logger.info("Starting training with best hyperparameters...")
    
    # Load data
    image_dict, init_weights_stats = load_data_for_training(toy_model)
    
    # Create objective object (needed for model creation and training)
    objective = OptunaUNetObjective(
        train_size="full_dataset",
        val_size="full_dataset",
        toy_model=toy_model,
        image_dict=image_dict,
        init_weights_stats=init_weights_stats,
        n_epochs=full_epochs  # Use full epochs for complete training
    )
    
    # Train the best model
    best_model, final_loss, train_losses, val_losses = train_best_model(
        study, objective, "full_dataset", "full_dataset", toy_model,
        image_dict=image_dict, 
        init_weights_stats=init_weights_stats, 
        full_epochs=full_epochs
    )
    
    return best_model, final_loss, train_losses, val_losses

def save_training_results(model, final_loss, train_losses, val_losses, 
                         best_params, output_dir, toy_model):
    """
    Save training results and create plots.
    
    Args:
        model: Trained PyTorch model
        final_loss (float): Final validation loss
        train_losses (list): Training loss history
        val_losses (list): Validation loss history
        best_params (dict): Best hyperparameters
        output_dir (str): Output directory
        toy_model (str): Type of toy model
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save training curves
    plt.figure(figsize=(12, 8))
    plt.plot(train_losses, label='Training Loss', alpha=0.7)
    plt.plot(val_losses, label='Validation Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training Curves - {toy_model} (Best Model)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"training_curves_best_model_{toy_model}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training curves saved to: {plot_path}")
    
    # Save training summary
    summary_path = os.path.join(output_dir, f"training_summary_best_model_{toy_model}.txt")
    with open(summary_path, 'w') as f:
        f.write(f"Training Summary - Best Model from Optuna\n")
        f.write(f"="*50 + "\n")
        f.write(f"Toy Model: {toy_model}\n")
        f.write(f"Final Validation Loss: {final_loss:.6f}\n")
        f.write(f"Number of Epochs: {len(train_losses)}\n")
        f.write(f"Best Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\nTraining completed at: {datetime.now()}\n")
    
    logger.info(f"Training summary saved to: {summary_path}")

def main():
    """Main function to run the script."""
    parser = argparse.ArgumentParser(description='Train UNet using best hyperparameters from Optuna database')
    parser.add_argument('database_path', type=str, 
                       help='Path to the Optuna database file (e.g., sqlite:///path/to/database.db)')
    parser.add_argument('--full-epochs', type=int, default=200,
                       help='Number of epochs for full training (default: 200)')
    parser.add_argument('--toy-model', type=str, default='DustFilaments',
                       help='Type of toy model (default: DustFilaments)')
    parser.add_argument('--study-name', type=str, default='unet_optimization_DustFilaments',
                       help='Name of the Optuna study (default: unet_optimization_DustFilaments)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for results (default: auto-generated)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("TRAIN UNET WITH BEST HYPERPARAMETERS FROM OPTUNA")
    print("="*60)
    print(f"Database path: {args.database_path}")
    print(f"Toy model: {args.toy_model}")
    print(f"Full epochs: {args.full_epochs}")
    print(f"Study name: {args.study_name}")
    print("="*60)
    
    try:
        # Load study from database
        study = load_study_from_database(args.database_path, args.study_name)
        
        # Print best hyperparameters
        print_best_hyperparameters(study)
        
        # Set output directory
        if args.output_dir is None:
            args.output_dir = f"optuna_best_model_{args.toy_model}"
        
        # Train model with best parameters
        best_model, final_loss, train_losses, val_losses = train_model_with_best_params(
            study, args.toy_model, args.full_epochs
        )
        
        # Save results
        save_training_results(
            best_model, final_loss, train_losses, val_losses,
            study.best_trial.params, args.output_dir, args.toy_model
        )
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Final validation loss: {final_loss:.6f}")
        print(f"Results saved in: {args.output_dir}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise

if __name__ == "__main__":
    main() 