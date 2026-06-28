#!/usr/bin/env python3
"""
Launcher script for Optuna scripts.

This script allows you to run any of the Optuna scripts from anywhere
by providing a simple command-line interface.

Usage:
    python run_scripts.py <script_name> [script_arguments]
    
Examples:
    python run_scripts.py run_optuna_example
    python run_scripts.py train_best_model_from_db database.db --full-epochs 100
    python run_scripts.py example_use_best_model
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def get_script_path(script_name):
    """Get the full path to a script in the optuna_scripts directory."""
    # Get the directory where this launcher script is located
    current_dir = Path(__file__).parent.absolute()
    
    # Available scripts
    scripts = {
        'run_optuna_example': 'run_optuna_example.py',
        'train_best_model_from_db': 'train_best_model_from_db.py',
        'example_use_best_model': 'example_use_best_model.py',
        'optuna_optimization': 'optuna_optimization.py'
    }
    
    if script_name not in scripts:
        available = ', '.join(scripts.keys())
        raise ValueError(f"Unknown script '{script_name}'. Available scripts: {available}")
    
    script_path = current_dir / scripts[script_name]
    
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")
    
    return script_path

def run_script(script_name, script_args=None):
    """Run a script with the given arguments."""
    script_path = get_script_path(script_name)
    
    # Build command
    cmd = [sys.executable, str(script_path)]
    if script_args:
        cmd.extend(script_args)
    
    print(f"Running: {' '.join(cmd)}")
    print("="*60)
    
    # Run the script
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"Script failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\nScript interrupted by user")
        return 1

def list_available_scripts():
    """List all available scripts with descriptions."""
    scripts_info = {
        'run_optuna_example': 'Run Optuna hyperparameter optimization for UNet',
        'train_best_model_from_db': 'Train UNet using best hyperparameters from database',
        'example_use_best_model': 'Interactive example of using the training script',
        'optuna_optimization': 'Core Optuna optimization module (not directly runnable)'
    }
    
    print("Available scripts:")
    print("="*40)
    for script, description in scripts_info.items():
        print(f"  {script:<25} - {description}")
    print()

def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Launcher for Optuna scripts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_scripts.py run_optuna_example
  python run_scripts.py train_best_model_from_db database.db --full-epochs 100
  python run_scripts.py example_use_best_model
        """
    )
    
    parser.add_argument('script', nargs='?', 
                       help='Name of the script to run')
    parser.add_argument('args', nargs=argparse.REMAINDER,
                       help='Arguments to pass to the script')
    parser.add_argument('--list', action='store_true',
                       help='List all available scripts')
    
    args = parser.parse_args()
    
    if args.list:
        list_available_scripts()
        return 0
    
    if not args.script:
        print("Error: No script specified")
        print("Use --list to see available scripts")
        print("Use --help for usage information")
        return 1
    
    try:
        return run_script(args.script, args.args)
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}")
        return 1

if __name__ == "__main__":
    exit(main()) 