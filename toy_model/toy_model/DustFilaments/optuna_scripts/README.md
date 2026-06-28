# Optuna Hyperparameter Optimization

This directory contains scripts for hyperparameter optimization using Optuna for the U-Net model.

## Two-Step Training Process

The optimization uses a **two-phase approach** to balance speed with quality:

### **Phase 1: Optimization Phase (Fast Training)**
- **Purpose**: Quickly evaluate different hyperparameter combinations
- **Duration**: 20 trials × 50 epochs each = 1,000 total training epochs
- **Goal**: Identify which hyperparameters work well
- **Features**: Early stopping, pruning of bad trials, fast evaluation
- **Time**: ~6-8 hours (depending on hardware)

### **Phase 2: Full Training Phase (Complete Training)**
- **Purpose**: Train the best model to completion
- **Duration**: 1 trial × 100 epochs = 100 training epochs
- **Goal**: Ensure the best model reaches full potential
- **Features**: Complete training, proper convergence, production-ready model
- **Time**: ~20-60 minutes

### **Why This Approach?**
- **Phase 1**: Efficient exploration of hyperparameter space
- **Phase 2**: Quality training of the best configuration
- **Result**: Best of both worlds - speed and quality

## Files

- `optuna_optimization.py`: Main Optuna optimization implementation
- `run_optuna_example.py`: Example script demonstrating Optuna usage
- `__init__.py`: Package initialization file

## Usage

### From the parent directory:
```bash
cd toy_model/DustFilaments
python run_optuna.py
```

### From the optuna directory:
```bash
cd toy_model/DustFilaments/optuna
python run_optuna_example.py
```

## Features

- **Two-Step Training**: Fast optimization + complete training
- **Hyperparameter Search**: Optimizes architecture, training, and regularization parameters
- **Pruning**: Stops unpromising trials early to save computation
- **Progress Tracking**: Comprehensive tqdm progress bars
- **Visualization**: Creates plots showing optimization history and parameter importance
- **Pre-normalization**: Uses global statistics to normalize data before training
- **Reproducibility**: Fixed seeds and proper logging

## Key Hyperparameters

- **Architecture**: `n_layers` (3-6), `base_channels` (16-64), `negative_slope` (0.01-0.2)
- **Training**: `learning_rate` (1e-5 to 1e-2), `weight_decay` (1e-6 to 1e-3), `batch_size` (16, 32, 64, 128)
- **Optimizer**: Choice between Adam, AdamW, SGD
- **Scheduler**: `scheduler_factor` (0.1-0.9), `scheduler_patience` (3-10)
- **Regularization**: `dropout_rate` (0.0-0.5), `use_augmentation` (True/False)

## Output

Results are saved in multiple locations:

### **Database Storage:**
- `database.db`: SQLite database containing all trial data and optimization history
- `database.db-journal`: SQLite journal file (temporary)

### **Results Directory (`optuna_results_DustFilaments/`):**
- `best_params_DustFilaments.json`: Best hyperparameters found
- `all_trials_DustFilaments.json`: Complete trial history
- `optimization_plots_DustFilaments.png`: Visualization plots
- `best_optimized_model_DustFilaments.pt`: Best trained model (Phase 2 result)

### **Database Benefits:**
- **Persistent Storage**: Optimization can be resumed if interrupted
- **Complete History**: All trial data stored in SQLite format
- **Analysis Ready**: Database can be queried for detailed analysis
- **Resume Capability**: Can continue optimization from where it left off

## Timeline Example

```
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 1: OPTIMIZATION                       │
│  Trial 1: 50 epochs  │  Trial 2: 50 epochs  │  ...  │  Trial 20: 50 epochs  │
│  (Fast evaluation)    │  (Fast evaluation)    │       │  (Fast evaluation)    │
└─────────────────────────────────────────────────────────────────┘
                                    ↓
                            Best hyperparameters found
                                    ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 2: FULL TRAINING                      │
│                    Best Model: 100 epochs                      │
│                    (Complete training)                         │
└─────────────────────────────────────────────────────────────────┘
``` 