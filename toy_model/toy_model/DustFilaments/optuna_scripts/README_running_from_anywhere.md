# Running Optuna Scripts from Anywhere

This document explains how to run the Optuna scripts from any directory, not just from within the `optuna_scripts` folder.

## Methods to Run Scripts

### Method 1: Using the Launcher Script (Recommended)

The `run_scripts.py` launcher provides a simple way to run any script from anywhere:

```bash
# From any directory
python /path/to/optuna_scripts/run_scripts.py <script_name> [arguments]

# Examples:
python /path/to/optuna_scripts/run_scripts.py run_optuna_example
python /path/to/optuna_scripts/run_scripts.py train_best_model_from_db database.db --full-epochs 100
python /path/to/optuna_scripts/run_scripts.py example_use_best_model

# List available scripts
python /path/to/optuna_scripts/run_scripts.py --list
```

### Method 2: Using Python Module Syntax

You can run scripts as Python modules:

```bash
# From any directory
python -m optuna_scripts.run_optuna_example
python -m optuna_scripts.train_best_model_from_db database.db
python -m optuna_scripts.example_use_best_model
```

### Method 3: Direct Script Execution

You can run scripts directly by providing the full path:

```bash
# From any directory
python /path/to/optuna_scripts/run_optuna_example.py
python /path/to/optuna_scripts/train_best_model_from_db.py database.db
python /path/to/optuna_scripts/example_use_best_model.py
```

## Available Scripts

| Script | Description | Usage |
|--------|-------------|-------|
| `run_optuna_example` | Run Optuna hyperparameter optimization | `python run_scripts.py run_optuna_example` |
| `train_best_model_from_db` | Train UNet using best hyperparameters | `python run_scripts.py train_best_model_from_db database.db` |
| `example_use_best_model` | Interactive example script | `python run_scripts.py example_use_best_model` |

## Path Handling

The scripts now include automatic path handling that:

1. **Detects the script location** automatically
2. **Adds parent directories** to the Python path
3. **Handles relative imports** when running as modules
4. **Works from any directory** without manual path setup

## Examples

### Running from Home Directory

```bash
# Navigate to home directory
cd ~

# Run optimization
python /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/optuna_scripts/run_scripts.py run_optuna_example

# Train best model
python /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/optuna_scripts/run_scripts.py train_best_model_from_db optuna_results_DustFilaments/database.db
```

### Running from Different Project Directory

```bash
# Navigate to a different project
cd /some/other/project

# Run scripts using absolute paths
python /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/optuna_scripts/run_scripts.py run_optuna_example
```

### Using Module Syntax

```bash
# From any directory
cd /any/directory

# Run as module
python -m optuna_scripts.run_optuna_example
python -m optuna_scripts.train_best_model_from_db database.db
```

## Troubleshooting

### Import Errors

If you get import errors, make sure:

1. **Python path is set correctly** - The scripts automatically handle this
2. **Dependencies are installed** - All required packages should be available
3. **File paths are correct** - Use absolute paths when running from different directories

### Path Issues

If scripts can't find data files:

1. **Use absolute paths** for database files
2. **Check file permissions** - ensure scripts can read the files
3. **Verify file existence** - make sure the files actually exist

### Module Import Errors

If you get module import errors when using `-m` syntax:

1. **Make sure you're in the right directory** - the parent of `optuna_scripts`
2. **Check Python path** - the scripts should handle this automatically
3. **Try the launcher script** instead - `run_scripts.py` is more robust

## Best Practices

1. **Use the launcher script** (`run_scripts.py`) for the most reliable experience
2. **Use absolute paths** for database files when running from different directories
3. **Check the help** for each script to see available options
4. **Use `--list`** to see all available scripts

## Quick Reference

```bash
# List all scripts
python /path/to/optuna_scripts/run_scripts.py --list

# Run optimization
python /path/to/optuna_scripts/run_scripts.py run_optuna_example

# Train best model
python /path/to/optuna_scripts/run_scripts.py train_best_model_from_db database.db --full-epochs 200

# Interactive example
python /path/to/optuna_scripts/run_scripts.py example_use_best_model

# Get help
python /path/to/optuna_scripts/run_scripts.py --help
``` 