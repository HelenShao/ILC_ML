# Training UNet with Best Hyperparameters from Optuna Database

This document explains how to use the `train_best_model_from_db.py` script to train a UNet model using the best hyperparameters found during Optuna optimization.

## Overview

The script `train_best_model_from_db.py` allows you to:
1. Load an Optuna study from a database file
2. Retrieve the best hyperparameters found during optimization
3. Train a UNet model using those hyperparameters
4. Save the trained model and training history

## Prerequisites

Before using this script, you must have:
1. Run Optuna optimization (e.g., using `run_optuna_example.py`)
2. A database file (typically `database.db`) containing the optimization results
3. The required data files for your toy model

## Usage

### Basic Usage

```bash
python train_best_model_from_db.py <database_path> [options]
```

### Examples

#### Example 1: Basic training with default settings
```bash
python train_best_model_from_db.py optuna_results_DustFilaments/database.db
```

This will:
- Load the best hyperparameters from the database
- Train a UNet model for 200 epochs (default)
- Save results to `best_model_results_DustFilaments/`

#### Example 2: Custom training duration
```bash
python train_best_model_from_db.py optuna_results_DustFilaments/database.db --full-epochs 100
```

This will train for 100 epochs instead of the default 200.

#### Example 3: Custom output directory
```bash
python train_best_model_from_db.py optuna_results_DustFilaments/database.db \
    --full-epochs 150 \
    --output-dir my_custom_results
```

This will save results to `my_custom_results/` instead of the default directory.

## Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `database_path` | str | Required | Path to the Optuna database file |
| `--full-epochs` | int | 200 | Number of epochs for full training |
| `--toy-model` | str | DustFilaments | Type of toy model |
| `--study-name` | str | unet_optimization | Name of the Optuna study |
| `--output-dir` | str | auto-generated | Output directory for results |

## Database Path Formats

The script accepts database paths in these formats:
- `database.db` (relative path)
- `optuna_results_DustFilaments/database.db` (relative path)
- `sqlite:///path/to/database.db` (SQLite URL format)
- `/absolute/path/to/database.db` (absolute path)

## Output Files

The script creates the following output files:

1. **Trained Model**: `best_optimized_model_<toy_model>.pt`
   - Contains the trained PyTorch model state
   - Includes hyperparameters and training history

2. **Training Curves**: `training_curves_best_model_<toy_model>.png`
   - Plot showing training and validation loss over epochs

3. **Training Summary**: `training_summary_best_model_<toy_model>.txt`
   - Text file with training details and hyperparameters

4. **Best Parameters**: `best_params_<toy_model>.json`
   - JSON file containing the best hyperparameters

## Example Workflow

### Step 1: Run Optuna Optimization
```bash
python run_optuna_example.py
```

This creates a database file with optimization results.

### Step 2: Train Best Model
```bash
python train_best_model_from_db.py optuna_results_DustFilaments/database.db
```

This trains a model using the best hyperparameters.

### Step 3: Check Results
```bash
ls best_model_results_DustFilaments/
```

You should see:
- `best_optimized_model_DustFilaments.pt`
- `training_curves_best_model_DustFilaments.png`
- `training_summary_best_model_DustFilaments.txt`

## Error Handling

The script includes comprehensive error handling:

- **Database not found**: Checks if the database file exists
- **Study not found**: Verifies the study name exists in the database
- **Data files missing**: Validates required data files are present
- **Training errors**: Catches and reports training issues

## Troubleshooting

### Common Issues

1. **"Database file not found"**
   - Make sure you ran Optuna optimization first
   - Check the database path is correct

2. **"Study not found"**
   - Verify the study name matches what was used during optimization
   - Check the database contains completed trials

3. **"Data files not found"**
   - Ensure the required data files exist for your toy model
   - Check file paths in the script

### Getting Help

Run the help command to see all options:
```bash
python train_best_model_from_db.py --help
```

## Integration with Existing Code

The script integrates with your existing codebase:
- Uses the same `OptunaUNetObjective` class from `optuna_optimization.py`
- Leverages the `train_best_model` function
- Reuses data loading and normalization from `unet.py`
- Maintains consistency with your existing training pipeline

## Performance Notes

- The script loads the entire dataset into memory
- Training time depends on the number of epochs and dataset size
- GPU memory usage depends on batch size and model architecture
- Consider using `--full-epochs` to control training duration

## Example Script

See `example_use_best_model.py` for a demonstration of how to use this script interactively. 