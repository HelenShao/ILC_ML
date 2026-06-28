# DustFilaments Model Visualization Tools

This directory contains scripts for visualizing and analyzing the performance of the DustFilaments U-Net model.

## Scripts Overview

### 1. `visualize_dustfilaments.py`
**Original visualization script with subsampling**

- Processes a subset of samples from each dataset (train/validation/test)
- Saves visualizations for all processed samples
- Uses subsampling to manage computational load
- Includes saliency maps and correlation metrics

**Usage:**
```bash
python visualize_dustfilaments.py --num_samples 10 --subsample_size 2000
```

**Key Arguments:**
- `--num_samples`: Number of samples to visualize (default: 10)
- `--subsample_size`: Number of samples to subsample from each dataset (default: 2000)
- `--model_path`: Path to trained model checkpoint
- `--visualize_all`: Visualize all subsampled samples instead of just num_samples

### 2. `visualize_dustfilaments_filtered.py`
**Filtered visualization script for high-quality predictions**

- Processes **ALL** samples from each dataset (no subsampling)
- Only saves visualizations when correlation coefficient > threshold
- Provides comprehensive statistics across all samples
- Focuses on model's best predictions

**Usage:**
```bash
# Basic usage with default correlation threshold (0.75)
python visualize_dustfilaments_filtered.py

# Custom correlation threshold
python visualize_dustfilaments_filtered.py --correlation_threshold 0.8

# Save detailed metrics to file
python visualize_dustfilaments_filtered.py --save_metrics

# Custom model path
python visualize_dustfilaments_filtered.py --model_path /path/to/model.pt --correlation_threshold 0.9
```

**Key Arguments:**
- `--correlation_threshold`: Minimum correlation coefficient to save visualization (default: 0.75)
- `--model_path`: Path to trained model checkpoint
- `--save_metrics`: Save detailed metrics to file

## Key Differences

| Feature | Original Script | Filtered Script |
|---------|----------------|-----------------|
| **Sample Processing** | Subsampled datasets | All samples |
| **Visualization Filtering** | None (saves all processed) | Correlation threshold |
| **Computational Load** | Lower (subsampling) | Higher (full datasets) |
| **Focus** | General overview | High-quality predictions |
| **Output Volume** | Fixed number of images | Variable (depends on threshold) |

## Output Structure

### Visualizations
Both scripts create visualizations with 4 panels:
1. **Input (Small-scale)**: Original small-scale dust filament patches
2. **Input with Saliency Overlay**: Input with gradient-based saliency map
3. **Prediction (Large-scale)**: Model's prediction with MSE and correlation metrics
4. **Target (Large-scale)**: Ground truth large-scale patches

### File Naming
- **Original**: `{split}_prediction_{index}.png`
- **Filtered**: `{split}_prediction_{index}_corr_{correlation}.png`

### Output Directories
- **Original**: `experiment_full_dataset/results_DustFilaments/visualizations/`
- **Filtered**: `experiment_full_dataset/results_DustFilaments/visualizations_filtered/`

## Metrics and Statistics

### Original Script
- MSE and correlation for subsampled datasets
- Metrics saved to `experiment_full_dataset/results_DustFilaments/metrics.txt`

### Filtered Script
- Comprehensive statistics for all samples:
  - Mean/Std MSE and correlation
  - Min/Max correlation values
  - Number and percentage of samples above threshold
- Optional detailed metrics file with `--save_metrics`

## When to Use Each Script

### Use Original Script (`visualize_dustfilaments.py`) when:
- You want a quick overview of model performance
- Computational resources are limited
- You need a fixed number of visualizations
- You're doing initial exploration

### Use Filtered Script (`visualize_dustfilaments_filtered.py`) when:
- You want to focus on the model's best predictions
- You need comprehensive statistics across all data
- You're analyzing model performance in detail
- You want to identify high-quality predictions for further analysis

## Example Workflow

1. **Initial Exploration**: Use original script to get quick overview
   ```bash
   python visualize_dustfilaments.py --num_samples 20
   ```

2. **Detailed Analysis**: Use filtered script to focus on best predictions
   ```bash
   python visualize_dustfilaments_filtered.py --correlation_threshold 0.8 --save_metrics
   ```

3. **High-Quality Focus**: For very selective analysis
   ```bash
   python visualize_dustfilaments_filtered.py --correlation_threshold 0.9
   ```

## Data Requirements

Both scripts expect:
- Input data: `/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_small.npy`
- Target data: `/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_large.npy`
- Model checkpoint: `experiment_full_dataset/results_DustFilaments/best_model_51200_6400.pt`

## Dependencies

- PyTorch
- NumPy
- Matplotlib
- SciPy
- tqdm
- Architecture and data modules from `/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq`

## Notes

- Both scripts use the same data organization and model loading logic
- The filtered script processes significantly more data but provides more comprehensive analysis
- Correlation threshold can be adjusted based on your specific needs
- Saliency maps help understand which input features the model focuses on
- All visualizations use the same color scheme (RdYlBu) for consistency 