#!/usr/bin/env python3
"""
Example script showing how to use train_best_model_from_db.py

This script demonstrates how to train a UNet model using the best hyperparameters
found during Optuna optimization.

Prerequisites:
1. You must have run Optuna optimization first (e.g., using run_optuna_example.py)
2. The optimization should have created a database.db file
3. The database should contain completed trials with best hyperparameters

Usage:
    python example_use_best_model.py
"""

import os
import sys
import subprocess
import argparse

# Add parent directory to path for relative imports
# This allows the script to be run from anywhere
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

def check_database_exists(database_path):
    """Check if the Optuna database file exists."""
    if not os.path.exists(database_path):
        print(f"Error: Database file not found: {database_path}")
        print("Please run Optuna optimization first using run_optuna_example.py")
        return False
    return True

def main():
    """Main function to demonstrate usage of train_best_model_from_db.py"""
    
    print("="*60)
    print("EXAMPLE: TRAIN UNET WITH BEST HYPERPARAMETERS")
    print("="*60)
    
    # Common database paths to check
    possible_database_paths = [
        "optuna_results_DustFilaments/database.db",
        "sqlite:///optuna_results_DustFilaments/database.db",
        "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/optuna_scripts/optuna_results_DustFilaments/database.db"
    ]
    
    # Find the database file
    database_path = None
    for path in possible_database_paths:
        if os.path.exists(path):
            database_path = path
            break
    
    if database_path is None:
        print("No Optuna database found. Please run optimization first:")
        print("  python run_optuna_example.py")
        return
    
    print(f"Found database: {database_path}")
    
    # Example 1: Basic usage with default settings
    print("\n" + "="*40)
    print("EXAMPLE 1: Basic Usage")
    print("="*40)
    
    cmd1 = [
        "python", "train_best_model_from_db.py",
        database_path,
        "--full-epochs", "100"
    ]
    
    print("Command:")
    print(" ".join(cmd1))
    print("\nThis will:")
    print("- Load the best hyperparameters from the database")
    print("- Train a UNet model for 100 epochs")
    print("- Save results to 'best_model_results_DustFilaments/'")
    
    # Example 2: Custom settings
    print("\n" + "="*40)
    print("EXAMPLE 2: Custom Settings")
    print("="*40)
    
    cmd2 = [
        "python", "train_best_model_from_db.py",
        database_path,
        "--full-epochs", "200",
        "--output-dir", "my_custom_results",
        "--study-name", "unet_optimization"
    ]
    
    print("Command:")
    print(" ".join(cmd2))
    print("\nThis will:")
    print("- Train for 200 epochs (longer training)")
    print("- Save results to 'my_custom_results/'")
    print("- Use study name 'unet_optimization'")
    
    # Example 3: Different toy model (if available)
    print("\n" + "="*40)
    print("EXAMPLE 3: Different Toy Model")
    print("="*40)
    
    cmd3 = [
        "python", "train_best_model_from_db.py",
        database_path,
        "--toy-model", "DustFilaments",
        "--full-epochs", "150"
    ]
    
    print("Command:")
    print(" ".join(cmd3))
    print("\nThis will:")
    print("- Use DustFilaments toy model")
    print("- Train for 150 epochs")
    
    # Show help
    print("\n" + "="*40)
    print("HELP")
    print("="*40)
    
    help_cmd = ["python", "train_best_model_from_db.py", "--help"]
    print("Command:")
    print(" ".join(help_cmd))
    print("\nThis will show all available options")
    
    # Ask user if they want to run an example
    print("\n" + "="*60)
    print("WOULD YOU LIKE TO RUN AN EXAMPLE?")
    print("="*60)
    
    while True:
        choice = input("Enter 1, 2, 3, or 'help' (or 'q' to quit): ").strip().lower()
        
        if choice == 'q':
            print("Exiting...")
            break
        elif choice == 'help':
            subprocess.run(["python", "train_best_model_from_db.py", "--help"])
        elif choice == '1':
            print("\nRunning Example 1...")
            subprocess.run(cmd1)
            break
        elif choice == '2':
            print("\nRunning Example 2...")
            subprocess.run(cmd2)
            break
        elif choice == '3':
            print("\nRunning Example 3...")
            subprocess.run(cmd3)
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, 'help', or 'q'")
    
    print("\n" + "="*60)
    print("EXAMPLE COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main() 