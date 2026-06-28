# Ring Artifacts in U-Net Predictions: Analysis and Solutions

## Problem Description

Ring artifacts in U-Net predictions are a common issue that manifests as circular or ring-like patterns in the output images. These artifacts can significantly degrade the quality of predictions and are often caused by architectural choices in the U-Net implementation.

## Common Causes of Ring Artifacts

### 1. **Checkerboard Artifacts from Transposed Convolutions**
- **Cause**: `ConvTranspose2d` layers can create checkerboard patterns due to uneven weight distribution
- **Symptoms**: Alternating high/low values in a checkerboard pattern
- **Detection**: High checkerboard artifact score in analysis

### 2. **Boundary Effects from Padding**
- **Cause**: Zero padding at image boundaries creates artificial edges
- **Symptoms**: Ring-like patterns near image borders
- **Detection**: Higher variance in border regions vs center

### 3. **Skip Connection Issues**
- **Cause**: Improper handling of skip connections or normalization mismatches
- **Symptoms**: Ring patterns that follow the skip connection structure
- **Detection**: Analyze intermediate activations in skip connections

### 4. **Normalization Problems**
- **Cause**: Inconsistent normalization between training and inference
- **Symptoms**: Ring patterns that correlate with normalization artifacts
- **Detection**: Test with different normalization schemes

### 5. **Initialization Issues**
- **Cause**: Poor weight initialization, especially in final layers
- **Symptoms**: Systematic ring patterns across all predictions
- **Detection**: Analyze weight distributions in final layers

## Solutions Implemented

### 1. **Fixed U-Net Architecture** (`fixed_unet_architecture.py`)

#### Key Changes:
- **Replaced ConvTranspose2d with nearest neighbor upsampling + Conv2d**
  ```python
  # Instead of ConvTranspose2d
  nn.Upsample(scale_factor=2, mode='nearest')
  nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=3, padding=1)
  ```

- **Added reflection padding to reduce boundary effects**
  ```python
  x_padded = F.pad(x, (1, 1, 1, 1), mode='reflect')
  ```

- **Improved weight initialization**
  ```python
  nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
  ```

- **Proper final layer initialization**
  ```python
  nn.init.xavier_normal_(self.final.weight)
  nn.init.constant_(self.final.bias, train_y_mean)
  ```

### 2. **Improved U-Net Architecture** (`fixed_unet_architecture.py`)

#### Additional Improvements:
- **Bilinear upsampling instead of nearest neighbor**
  ```python
  nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
  ```

- **Instance normalization instead of batch normalization**
  ```python
  nn.InstanceNorm2d(out_channels)
  ```

- **Residual connections**
  ```python
  return x + residual
  ```

## Usage Instructions

### 1. **Analyze Your Current Model**

Run the analysis tool to diagnose the specific cause of ring artifacts:

```bash
cd /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments
python ring_artifacts_analysis.py
```

This will generate analysis plots in the `ring_artifacts_analysis/` directory.

### 2. **Train with Fixed Architecture**

Use the fixed U-Net architecture to address ring artifacts:

```bash
# For DustFilaments dataset
python unet_fixed.py

# For synthetic data models
python unet_fixed.py <train_size> --model-type fixed
python unet_fixed.py <train_size> --model-type improved
```

### 3. **Compare Results**

The fixed architecture will save results in:
- `experiment_full_dataset/results_DustFilaments_fixed/` (for DustFilaments)
- `experiment_<size>/results_<toy_model>_fixed/` (for synthetic models)

## Analysis Tools

### 1. **Checkerboard Artifact Detection**
- Tests with uniform input patterns
- Calculates checkerboard artifact score
- Visualizes deviation from uniform prediction

### 2. **Boundary Effect Analysis**
- Compares border vs center statistics
- Highlights border regions in predictions
- Measures border/center variance ratios

### 3. **Skip Connection Analysis**
- Captures intermediate activations
- Visualizes skip connection patterns
- Identifies potential skip connection issues

### 4. **Normalization Effect Testing**
- Tests different normalization schemes
- Compares prediction differences
- Identifies normalization-related artifacts

### 5. **Initialization Pattern Analysis**
- Analyzes final layer weights
- Visualizes weight distributions
- Checks bias initialization

## Expected Improvements

### 1. **Reduced Checkerboard Artifacts**
- Score should drop from >0.1 to <0.05
- More uniform predictions on test patterns

### 2. **Improved Boundary Handling**
- Border/Center variance ratio should be closer to 1.0
- Reduced ring patterns near edges

### 3. **Better Skip Connection Flow**
- More consistent activation patterns
- Reduced artifacts in skip connection layers

### 4. **Stable Normalization**
- Consistent predictions across different normalization schemes
- Reduced normalization-related artifacts

## Monitoring Training

### Key Metrics to Watch:
1. **Checkerboard artifact score**: Should be <0.05
2. **Border/Center variance ratio**: Should be close to 1.0
3. **Prediction consistency**: Similar patterns across different inputs
4. **Loss convergence**: Should converge without artifacts

### Visual Inspection:
1. **Test pattern predictions**: Should be smooth, not checkerboard
2. **Border regions**: Should not show ring patterns
3. **Skip connection activations**: Should be consistent
4. **Final layer weights**: Should be well-distributed

## Troubleshooting

### If Ring Artifacts Persist:

1. **Try Improved Architecture**
   ```bash
   python unet_fixed.py --model-type improved
   ```

2. **Check Data Normalization**
   - Ensure consistent normalization between train/val
   - Verify global statistics are stable

3. **Adjust Learning Rate**
   - Ring artifacts can sometimes be caused by training instability
   - Try reducing learning rate: `config["learning_rate"] = 5e-4`

4. **Add Gradient Clipping**
   - Ring artifacts can be caused by gradient explosions
   - Ensure `max_grad_norm=1.0` is working

5. **Check Initialization**
   - Verify final layer bias is initialized to target mean
   - Check that weights are properly initialized

## File Structure

```
toy_model/DustFilaments/
├── unet.py                          # Original U-Net implementation
├── unet_fixed.py                    # Fixed U-Net training script
├── fixed_unet_architecture.py       # Fixed U-Net architectures
├── ring_artifacts_analysis.py       # Analysis tools
└── RING_ARTIFACTS_SOLUTION.md      # This guide
```

## References

1. **Checkerboard Artifacts**: Odena, A., Dumoulin, V., & Olah, C. (2016). Deconvolution and checkerboard artifacts. Distill, 1(10), e3.

2. **U-Net Architecture**: Ronneberger, O., Fischer, P., & Brox, T. (2015). U-net: Convolutional networks for biomedical image segmentation.

3. **Weight Initialization**: He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving deep into rectifiers: Surpassing human-level performance on imagenet classification.

## Conclusion

Ring artifacts in U-Net predictions are typically caused by architectural choices, particularly the use of transposed convolutions and poor boundary handling. The fixed architecture provided in this solution addresses these issues by:

1. Replacing transposed convolutions with upsampling + convolution
2. Adding reflection padding to reduce boundary effects
3. Improving weight initialization
4. Using proper normalization

The analysis tools help diagnose the specific cause of artifacts in your model, and the fixed architecture provides a robust solution that should significantly reduce or eliminate ring artifacts in your U-Net predictions. 