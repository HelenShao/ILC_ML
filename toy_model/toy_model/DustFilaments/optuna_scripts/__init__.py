"""
Optuna hyperparameter optimization package for U-Net training.

This package provides tools for hyperparameter optimization using Optuna
and training UNet models with the best found hyperparameters.

Usage:
    # Import and use functions
    from optuna_scripts import run_optuna_optimization, train_best_model_from_db
    
    # Run scripts from anywhere
    python -m optuna_scripts.run_optuna_example
    python -m optuna_scripts.train_best_model_from_db database.db
"""

import os
import sys

# Add parent directory to path for relative imports
# This allows the scripts to be run from anywhere
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import the main functions and classes
from .optuna_optimization import (
    OptunaUNetObjective,
    run_optuna_optimization,
    save_optimization_results,
    create_optimization_plots,
    train_best_model
)

# Import the new training script functions
try:
    from .train_best_model_from_db import (
        load_study_from_database,
        print_best_hyperparameters,
        load_data_for_training,
        train_model_with_best_params,
        save_training_results,
        main as train_best_model_from_db_main
    )
except ImportError:
    # If the new script doesn't exist yet, don't fail
    train_best_model_from_db_main = None

__all__ = [
    'OptunaUNetObjective',
    'run_optuna_optimization', 
    'save_optimization_results',
    'create_optimization_plots',
    'train_best_model',
    'load_study_from_database',
    'print_best_hyperparameters',
    'load_data_for_training',
    'train_model_with_best_params',
    'save_training_results',
    'train_best_model_from_db_main'
]

# Version information
__version__ = "1.0.0"
__author__ = "ILC_ML Team"

# Package metadata
__package_info__ = {
    "name": "optuna_scripts",
    "description": "Optuna hyperparameter optimization for UNet training",
    "version": __version__,
    "author": __author__,
    "scripts": [
        "run_optuna_example.py",
        "train_best_model_from_db.py",
        "example_use_best_model.py",
        "run_scripts.py"
    ]
} 