# DustFilaments U-Net Visualization

This directory contains scripts to visualize the results of your trained DustFilaments U-Net model with advanced features for efficient processing and flexible configuration.

## Files

- `visualize_dustfilaments.py`: Main visualization script with advanced features
- `run_visualization.py`: Simple runner script for easy execution
- `README_visualization.md`: This file

## Key Features

### **Performance Optimizations**
- **Subsampling**: Process large datasets efficiently by using only a subset for metrics
- **Flexible visualization**: Control exactly how many samples to visualize
- **Memory efficient**: Handle large datasets without memory issues

### **Enhanced Control**
- **Custom subsample sizes**: Balance speed vs. accuracy
- **Visualize all samples**: Option to process entire datasets
- **Reproducible results**: Fixed random seeds for consistent subsampling

### **Robust Error Handling**
- **Graceful degradation**: Continues processing even if individual samples fail
- **Better error messages**: Clear feedback on what went wrong
- **Progress tracking**: Real-time updates with tqdm progress bars

## Usage

### Basic Usage

Run the visualization with default settings:

```bash
python visualize_dustfilaments.py
```

This will:
- Load the model from the default path: `experiment_full_dataset/results_DustFilaments/best_model_51200_6400.pt`
- Load DustFilaments data from the specified paths
- Use 2000 samples per dataset for metrics (subsampling)
- Visualize 10 samples from each dataset
- Generate visualizations for train, validation, and test sets
- Save results to `experiment_full_dataset/results_DustFilaments/visualizations/`

### Advanced Usage Options

#### Custom Model Path

If your model is saved in a different location:

```bash
python visualize_dustfilaments.py --model_path /path/to/your/model.pt
```

#### Control Visualization Samples

```bash
# Visualize specific number of samples
python visualize_dustfilaments.py --num_samples 20

# Visualize ALL samples (use with caution on large datasets)
python visualize_dustfilaments.py --visualize_all
```

#### Adjust Subsampling for Metrics

```bash
# Use more samples for more accurate metrics (slower)
python visualize_dustfilaments.py --subsample_size 5000

# Use fewer samples for faster processing
python visualize_dustfilaments.py --subsample_size 1000
```

#### Combine Multiple Options

```bash
python visualize_dustfilaments.py \
    --model_path /path/to/model.pt \
    --num_samples 50 \
    --subsample_size 3000
```

### Using the Runner Script

For convenience, you can use the enhanced runner script:

```bash
# Basic usage
python run_visualization.py

# Advanced usage
python run_visualization.py --num_samples 20 --subsample_size 3000

# Visualize all samples
python run_visualization.py --visualize_all

# Custom model path
python run_visualization.py --model_path /path/to/model.pt

# Get help
python run_visualization.py --help
```

## Command Line Arguments

### `visualize_dustfilaments.py`

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--num_samples` | int | 10 | Number of samples to visualize |
| `--model_path` | str | None | Path to trained model checkpoint |
| `--subsample_size` | int | 2000 | Samples per dataset for metrics |
| `--visualize_all` | flag | False | Visualize all samples instead of num_samples |

### `run_visualization.py`

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_path` | str | None | Path to trained model checkpoint |
| `--num_samples` | int | 10 | Number of samples to visualize |
| `--subsample_size` | int | 2000 | Samples per dataset for metrics |
| `--visualize_all` | flag | False | Visualize all samples |
| `--help`, `-h` | flag | - | Show help message |

## Output

The script generates:

### 1. **Visualization Images**
Side-by-side comparisons showing:
- **Input** (small-scale dust filaments)
- **Input with saliency overlay** (shows model attention - red = high attention)
- **Model prediction** (large-scale features)
- **Target** (ground truth large-scale features)

### 2. **Metrics File**
`experiment_full_dataset/results_DustFilaments/metrics.txt` containing:
- Model configuration details
- Subsampling configuration
- MSE and correlation metrics for train/val/test sets
- Total samples used for metrics calculation

### 3. **Console Output**
- Real-time progress with tqdm bars
- Configuration summary
- Final metrics summary
- Error handling and status messages

## Performance Considerations

### **Subsampling Benefits**
- **Speed**: Process large datasets quickly
- **Memory**: Avoid out-of-memory errors
- **Reproducibility**: Consistent results with fixed seeds
- **Flexibility**: Balance speed vs. accuracy

### **Recommended Settings**
- **Quick testing**: `--subsample_size 1000`
- **Standard evaluation**: `--subsample_size 2000` (default)
- **High accuracy**: `--subsample_size 5000`
- **Full dataset**: `--visualize_all` (use carefully)

## Data Requirements

The script expects:

- **Input data**: `/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_small.npy`
- **Target data**: `/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_large.npy`

## Model Requirements

The trained model should be a U-Net with:
- Input channels: 1
- Output channels: 1
- Feature dimensions: [32, 64, 128, 256, 512]
- Negative slope: 0.01

## Troubleshooting

### Common Issues

1. **Model not found**: Check the model path and ensure the file exists
2. **Data not found**: Verify the data files exist at the specified paths
3. **CUDA out of memory**: 
   - Reduce `--subsample_size`
   - Use `--num_samples` to limit visualization
   - Set `device = torch.device('cpu')` in the script
4. **Slow processing**: Reduce `--subsample_size` for faster metrics

### Error Messages

- `FileNotFoundError`: Check file paths for model or data
- `RuntimeError: CUDA out of memory`: Reduce memory usage or use CPU
- `ValueError: Input and target must have same number of samples`: Check data consistency
- `Error processing sample X`: Individual sample failed, processing continues

### Performance Tips

- **For large datasets**: Start with `--subsample_size 1000`
- **For quick testing**: Use `--num_samples 5`
- **For comprehensive evaluation**: Use `--visualize_all` with smaller subsample
- **Memory issues**: Reduce batch size or use CPU

## Example Output Structure

```
experiment_full_dataset/
└── results_DustFilaments/
    ├── best_model_51200_6400.pt
    ├── metrics.txt
    └── visualizations/
        ├── train_prediction_0.png
        ├── train_prediction_1.png
        ├── val_prediction_0.png
        ├── val_prediction_1.png
        ├── test_prediction_0.png
        └── test_prediction_1.png
```

## Understanding the Visualizations

### **Four-Panel Layout**
1. **Input**: Small-scale dust filament structures
2. **Saliency Overlay**: Shows which parts of the input the model focuses on (red = high attention)
3. **Prediction**: Model's output (large-scale features)
4. **Target**: Ground truth large-scale features

### **Metrics Interpretation**
- **MSE (Mean Squared Error)**: Lower is better, measures prediction accuracy
- **Correlation**: Higher is better (0-1), measures linear relationship with target
- **Sample-level metrics**: Shown on each visualization for individual assessment

### **Subsampling Information**
The metrics are calculated on subsampled datasets for efficiency:
- **Default**: 2000 samples per dataset (train/val/test)
- **Total**: 6000 samples for complete evaluation
- **Reproducible**: Fixed random seeds ensure consistent results

## Advanced Features

### **Saliency Maps**
- Shows model attention patterns
- Helps understand what the model "sees"
- Useful for model interpretability

### **Error Handling**
- Continues processing even if individual samples fail
- Provides detailed error messages
- Graceful degradation for large datasets

### **Progress Tracking**
- Real-time progress bars for all operations 