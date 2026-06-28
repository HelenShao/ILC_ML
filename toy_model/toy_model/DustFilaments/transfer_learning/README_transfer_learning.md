# Transfer Learning for U-Net Training

This directory contains enhanced U-Net training code with transfer learning capabilities. You can now train a model on a large dataset and then fine-tune it on a smaller dataset using transfer learning techniques.

## Overview

The transfer learning workflow consists of two main steps:
1. **Pre-training**: Train the model on a large dataset to learn general features
2. **Fine-tuning**: Use the pre-trained weights to train on a smaller dataset

## Quick Start

### Step 1: Pre-training on Large Dataset

Train your model on the full DustFilaments dataset:

```bash
python unet.py
```

This will create a pre-trained model at:
`experiment_full_dataset/results_DustFilaments/best_model_800_100.pt`

### Step 2: Transfer Learning on Smaller Dataset

Use the pre-trained model for transfer learning:

```bash
# Full fine-tuning (all layers)
python unet.py --transfer experiment_full_dataset/results_DustFilaments/best_model_800_100.pt --lr-factor 0.1

# Frozen encoder (only train decoder)
python unet.py --transfer experiment_full_dataset/results_DustFilaments/best_model_800_100.pt --freeze-encoder --lr-factor 0.01

# Frozen decoder (only train encoder)
python unet.py --transfer experiment_full_dataset/results_DustFilaments/best_model_800_100.pt --freeze-decoder --lr-factor 0.1
```

## Command Line Options

### Transfer Learning Options

- `--transfer <model_path>`: Path to pre-trained model
- `--freeze-encoder`: Freeze encoder layers during training
- `--freeze-decoder`: Freeze decoder layers during training  
- `--lr-factor <factor>`: Learning rate multiplier (default: 0.1)

### Examples

```bash
# Basic transfer learning with 10x smaller learning rate
python unet.py --transfer path/to/pretrained_model.pt --lr-factor 0.1

# Transfer learning with frozen encoder (common for feature extraction)
python unet.py --transfer path/to/pretrained_model.pt --freeze-encoder --lr-factor 0.01

# Transfer learning with frozen decoder
python unet.py --transfer path/to/pretrained_model.pt --freeze-decoder --lr-factor 0.1

# Very conservative fine-tuning
python unet.py --transfer path/to/pretrained_model.pt --freeze-encoder --lr-factor 0.001
```

## Complete Workflow Script

For convenience, you can use the automated workflow script:

```bash
python transfer_learning_workflow.py
```

This script will:
1. Check if a pre-trained model exists, create one if needed
2. Create a smaller dataset (20% of original)
3. Run multiple transfer learning experiments
4. Compare results

## Output Structure

```
experiment_full_dataset/
├── results_DustFilaments/           # Pre-training results
│   ├── best_model_800_100.pt       # Pre-trained model
│   ├── training_curves.png
│   └── training_summary_800_100.txt
└── results_DustFilaments_transfer/  # Transfer learning results
    ├── best_model_800_100.pt       # Fine-tuned model
    ├── training_curves.png
    └── training_summary_800_100.txt
```

## Transfer Learning Strategies

### 1. Full Fine-tuning
- **Use case**: When the target task is similar to the source task
- **Command**: `--lr-factor 0.1` (no freezing)
- **Pros**: Can adapt all layers to new data
- **Cons**: May overfit on small datasets

### 2. Frozen Encoder
- **Use case**: When you want to preserve learned features
- **Command**: `--freeze-encoder --lr-factor 0.01`
- **Pros**: Preserves learned representations, less overfitting
- **Cons**: Limited adaptation to new data

### 3. Frozen Decoder
- **Use case**: When you want to adapt feature extraction
- **Command**: `--freeze-decoder --lr-factor 0.1`
- **Pros**: Can adapt to new input distributions
- **Cons**: May lose task-specific knowledge

## Best Practices

1. **Learning Rate**: Start with 0.1x the original learning rate
2. **Dataset Size**: Use at least 10% of original data for meaningful transfer
3. **Freezing Strategy**: 
   - For similar tasks: Full fine-tuning
   - For different tasks: Frozen encoder
   - For limited data: More aggressive freezing
4. **Monitoring**: Watch for overfitting on small datasets
5. **Validation**: Always validate on a held-out test set

## Troubleshooting

### Common Issues

1. **Model not loading**: Check that the pre-trained model path is correct
2. **Poor performance**: Try different learning rates or freezing strategies
3. **Overfitting**: Reduce learning rate or freeze more layers
4. **Underfitting**: Increase learning rate or unfreeze more layers

### Debugging

The code includes extensive logging. Check the console output for:
- Model loading confirmation
- Layer freezing information
- Training/validation loss curves
- Learning rate adjustments

## Advanced Usage

### Custom Dataset Sizes

To use different dataset sizes for transfer learning:

```python
# In transfer_learning_workflow.py
small_image_dict = create_smaller_dataset(full_image_dict, subset_ratio=0.1)  # 10% of data
```

### Custom Learning Rate Schedules

You can modify the learning rate schedule in the `train_transfer_learning` function:

```python
# More aggressive learning rate decay
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.3, patience=3, verbose=True
)
```

### Layer-wise Learning Rates

For more advanced control, you can implement layer-wise learning rates:

```python
# Different learning rates for different parts of the network
encoder_params = [p for name, p in model.named_parameters() if 'encoder' in name]
decoder_params = [p for name, p in model.named_parameters() if 'decoder' in name]

optimizer = torch.optim.AdamW([
    {'params': encoder_params, 'lr': config["learning_rate"] * 0.01},
    {'params': decoder_params, 'lr': config["learning_rate"] * 0.1}
])
```
