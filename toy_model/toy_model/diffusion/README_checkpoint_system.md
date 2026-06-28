# Checkpoint System Documentation

## Overview

The diffusion training script now includes a robust checkpoint system that allows you to resume training from where you left off. This is especially useful for long training runs that might be interrupted.

## How It Works

### Automatic Checkpoint Detection
When you run the training script, it automatically:
1. Searches for existing checkpoints in the output directory
2. Loads the most recent checkpoint if found
3. Resumes training from the last saved epoch
4. Continues with the same model state, optimizer state, and learning rate scheduler

### Checkpoint Files

The system creates several types of files:

- **Checkpoint files**: `checkpoint_<epoch>_<train_size>.pt`
  - Contains model state, optimizer state, scheduler state, and training history
  - Saved after each epoch
  - Old checkpoints are automatically cleaned up (keeps last 3)

- **Final model**: `best_model_<train_size>.pt`
  - Saved at the end of training
  - Contains the final model state

- **Loss history**: `losses_<train_size>.txt`
  - CSV file with training and validation losses for each epoch

- **Training summary**: `training_summary_<train_size>.txt`
  - Summary of training results including best epoch and overfitting analysis

## Usage

### Basic Usage
```bash
# Start training (will create checkpoints automatically)
python diffusion_overfitting_test.py 1000

# If interrupted, simply run the same command again
# It will automatically detect and load the latest checkpoint
python diffusion_overfitting_test.py 1000
```

### Testing the Checkpoint System
```bash
# Run the test script to verify checkpoint functionality
python test_checkpoint_system.py
```

## Features

### Automatic Checkpoint Management
- **Detection**: Automatically finds the latest checkpoint
- **Validation**: Verifies checkpoint compatibility with current configuration
- **Error Handling**: Gracefully handles corrupted or incompatible checkpoints
- **Cleanup**: Automatically removes old checkpoints to save disk space

### Configuration Validation
The system validates that:
- Model architecture matches
- Training configuration is compatible
- Dataset size is consistent
- Critical parameters haven't changed

### State Preservation
The checkpoint system preserves:
- Model weights and architecture
- Optimizer state (momentum, etc.)
- Learning rate scheduler state
- Training history (losses for all epochs)
- Best validation loss
- Random seeds for reproducibility

## File Structure

```
experiment_<train_size>/
└── results_<toy_model>_diffusion/
    ├── checkpoint_1_<train_size>.pt
    ├── checkpoint_2_<train_size>.pt
    ├── ...
    ├── checkpoint_<epoch>_<train_size>.pt
    ├── best_model_<train_size>.pt
    ├── losses_<train_size>.txt
    └── training_summary_<train_size>.txt
```

## Troubleshooting

### Checkpoint Not Found
If no checkpoint is found, training will start from scratch. This is normal for:
- First time running the script
- Different training size or configuration
- Manually deleted checkpoints

### Configuration Mismatch
If the current configuration doesn't match the checkpoint:
- The system will detect this and start fresh
- You'll see validation error messages
- This prevents training with incompatible settings

### Corrupted Checkpoint
If a checkpoint is corrupted:
- The system will detect the error
- Training will start from scratch
- You'll see error messages in the console

## Best Practices

1. **Don't manually delete checkpoints** unless you want to start fresh
2. **Use consistent configurations** when resuming training
3. **Monitor disk space** - checkpoints can be large
4. **Test the system** with the provided test script before long runs

## Example Output

When resuming training, you'll see output like:
```
============================================================
CHECKPOINT SYSTEM
============================================================
Output directory: experiment_1000/results_scale_mod_diffusion
Checkpoint files: checkpoint_<epoch>_1000.pt
Final model: best_model_1000.pt
Loss history: losses_1000.txt
Training summary: training_summary_1000.txt
============================================================

Found existing checkpoint: checkpoint_15_1000.pt
Loading checkpoint from: experiment_1000/results_scale_mod_diffusion/checkpoint_15_1000.pt
✓ Checkpoint validation passed
✓ Model state loaded
✓ Optimizer state loaded
✓ Scheduler state loaded
✓ Training state loaded:
  - Starting epoch: 16
  - Previous training losses: 15 epochs
  - Previous validation losses: 15 epochs
  - Best validation loss: 0.123456

Resuming training from epoch 16
``` 