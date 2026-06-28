#!/usr/bin/env python3
"""
Main script to run Optuna hyperparameter optimization for U-Net.
This script imports from the optuna subdirectory.
"""

import sys
import os

# Add the optuna subdirectory to the path
optuna_dir = os.path.join(os.path.dirname(__file__), 'optuna_scripts')
sys.path.append(optuna_dir)

from run_optuna_example import main

if __name__ == "__main__":
    main() 