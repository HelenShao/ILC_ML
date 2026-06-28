# DustFilaments UNet Visualization Script

This script visualizes predictions from a trained UNet model on the DustFilaments dataset, including saliency maps and performance metrics.

## Overview

The `visualize_dustfilaments.py` script performs the following tasks:
- Loads a trained UNet model checkpoint
- Processes DustFilaments data (small-scale to large-scale mapping)
- Generates visualizations with saliency maps
- Calculates performance metrics (MSE and correlation)
- Saves results to organized directories

## Prerequisites

### Required Files
1. **Model Checkpoint**: A trained UNet model saved as `.pt` file
2. **Data Files**:
   - `calibrated_all_patches_small.npy` - Small-scale DustFilaments patches
   - `calibrated_all_patches_large.npy` - Large-scale DustFilaments patches
   - `dust_filaments_statistics.npz` - Global normalization statistics

### Required Python Packages
```bash
torch
numpy
matplotlib
scipy
tqdm
```

### Directory Structure
```
toy_model/DustFilaments/normalized_UNet/
├── visualize_dustfilaments.py
├── README.md
├── experiment_full_dataset/
│   └── results_DustFilaments/
│       ├── best_model_51200_6400.pt  # Model checkpoint
│       ├── visualizations/           # Output visualizations
│       └── metrics.txt              # Performance metrics
└── [data files]
```

## Usage

### Basic Usage
```bash
python visualize_dustfilaments.py --model_path path/to/model.pt
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_path` | str | None | Path to the trained model checkpoint |
| `--num_samples` | int | 10 | Number of samples to visualize |
| `--subsample_size` | int | 2000 | Number of samples to use for metrics calculation |
| `--visualize_all` | flag | False | Visualize all subsampled samples instead of just num_samples |

### Usage Examples

#### 1. Default Run (Recommended for Large Datasets)
```bash
python visualize_dustfilaments.py --model_path experiment_full_dataset/results_DustFilaments/best_model_51200_6400.pt
```
- Uses 2000 samples per dataset for metrics
- Visualizes 10 samples per dataset
- Processes train/val/test sets

#### 2. Custom Subsampling
```bash
python visualize_dustfilaments.py \
    --model_path experiment_full_dataset/results_DustFilaments/best_model_51200_6400.pt \
    --subsample_size 1000 \
    --num_samples 5
```
- Uses 1000 samples per dataset for metrics
- Visualizes only 5 samples per dataset

#### 3. Visualize All Subsampled Samples
```bash
python visualize_dustfilaments.py \
    --model_path experiment_full_dataset/results_DustFilaments/best_model_51200_6400.pt \
    --visualize_all
```
- Uses 2000 samples per dataset for metrics
- Visualizes all 2000 samples per dataset (creates many images)

#### 4. Quick Test Run
```bash
python visualize_dustfilaments.py \
    --model_path experiment_full_dataset/results_DustFilaments/best_model_51200_6400.pt \
    --subsample_size 100 \
    --num_samples 3
```
- Uses only 100 samples per dataset for metrics
- Visualizes only 3 samples per dataset
- Fast execution for testing

## Output

### 1. Visualizations
Location: `experiment_full_dataset/results_DustFilaments/visualizations/`

For each visualized sample, the script creates a 4-panel figure:
- **Input (Small-scale)**: Original small-scale DustFilaments patch
- **Input with Saliency Overlay**: Input with attention heatmap overlay
- **Prediction (Large-scale)**: Model's predicted large-scale patch with MSE and correlation metrics
- **Target (Large-scale)**: Ground truth large-scale patch

File naming: `{split}_prediction_{index}.png`
- `split`: train, val, or test
- `index`: Sample index (0, 1, 2, ...)

### 2. Metrics File
Location: `experiment_full_dataset/results_DustFilaments/metrics.txt`

Contains:
- Model configuration details
- Subsampling information
- Performance metrics for each dataset split:
  - MSE (Mean Squared Error)
  - Correlation coefficient

### 3. Console Output
The script provides real-time feedback including:
- Data loading progress
- Model loading status
- Subsampling information
- Visualization progress
- Final metrics summary

## Workflow Steps

1. **Data Loading**: Loads small-scale and large-scale DustFilaments patches
2. **Data Organization**: Splits data into train/val/test sets (80/10/10)
3. **Subsampling**: Creates random subsamples for efficient processing
4. **Model Loading**: Loads trained UNet model and configuration
5. **Visualization**: Generates prediction visualizations with saliency maps
6. **Metrics Calculation**: Computes MSE and correlation for each dataset
7. **Results Saving**: Saves visualizations and metrics to organized directories

## Performance Considerations

### For Large Datasets
- **Default subsample size (2000)**: Good balance between accuracy and speed
- **Visualization samples (10)**: Sufficient for qualitative assessment
- **Memory usage**: Processes one sample at a time to minimize memory usage

### For Testing/Development
- Use smaller `--subsample_size` (e.g., 100-500)
- Use smaller `--num_samples` (e.g., 3-5)
- Monitor console output for progress

### For Production/Publication
- Use larger `--subsample_size` (e.g., 5000-10000) for more accurate metrics
- Use `--visualize_all` for comprehensive visualization
- Consider running on GPU for faster processing

## Troubleshooting

### Common Issues

1. **Model Loading Error**
   ```
   Error loading model: [error message]
   ```
   - Check that the model path is correct
   - Ensure the model file exists and is not corrupted

2. **Data Loading Error**
   ```
   FileNotFoundError: [data file path]
   ```
   - Verify that all required data files are in the correct locations
   - Check file permissions

3. **Memory Issues**
   - Reduce `--subsample_size`
   - Reduce `--num_samples`
   - Ensure sufficient RAM/VRAM

4. **CUDA Out of Memory**
   - The script automatically falls back to CPU if CUDA is unavailable
   - For GPU usage, ensure sufficient VRAM

### Expected Runtime
- **Small datasets** (< 1000 samples): 1-5 minutes
- **Medium datasets** (2000 samples): 5-15 minutes
- **Large datasets** (5000+ samples): 15-60 minutes

## File Dependencies

### Required Files
```
/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/
├── calibrated_all_patches_small.npy
├── calibrated_all_patches_large.npy
└── dust_filaments_statistics.npz
```

### Expected Output Structure
```
experiment_full_dataset/results_DustFilaments/
├── best_model_51200_6400.pt
├── visualizations/
│   ├── train_prediction_0.png
│   ├── train_prediction_1.png
│   ├── val_prediction_0.png
│   ├── val_prediction_1.png
│   ├── test_prediction_0.png
│   └── test_prediction_1.png
└── metrics.txt
```

## Advanced Usage

### Custom Model Paths
```bash
python visualize_dustfilaments.py --model_path /path/to/custom/model.pt
```

### Batch Processing Multiple Models
```bash
for model in models/*.pt; do
    python visualize_dustfilaments.py --model_path "$model" --num_samples 5
done
```

### Integration with Training Pipeline
The script can be integrated into training workflows to automatically evaluate model performance after training epochs. 