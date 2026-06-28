#!/usr/bin/env python3
"""
Inspect model configuration and architecture parameters from a saved PyTorch model.
"""

import torch
import sys
import json
from pprint import pprint

def inspect_model(model_path):
    """Load and inspect model configuration from checkpoint."""
    
    print("="*80)
    print(f"Inspecting model: {model_path}")
    print("="*80)
    
    # Load checkpoint
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    print("\nCheckpoint keys:")
    print("-" * 80)
    for key in checkpoint.keys():
        print(f"  - {key}")
    
    # Extract and display configuration
    if 'config' in checkpoint:
        print("\n" + "="*80)
        print("MODEL CONFIGURATION")
        print("="*80)
        config = checkpoint['config']
        
        # Architecture parameters
        print("\nArchitecture Parameters:")
        print("-" * 80)
        arch_params = ['in_channels', 'out_channels', 'feature_dims', 'negative_slope']
        for param in arch_params:
            if param in config:
                print(f"  {param}: {config[param]}")
        
        # Training parameters
        print("\nTraining Parameters:")
        print("-" * 80)
        train_params = ['batch_size', 'learning_rate', 'weight_decay', 'num_epochs', 
                       'max_grad_norm', 'use_warmup', 'warmup_epochs', 'warmup_start_lr',
                       'scale_lr_by_dataset_size', 'lr_reference_size', 'log_gradients',
                       'gradient_log_freq']
        for param in train_params:
            if param in config:
                print(f"  {param}: {config[param]}")
        
        # Other config parameters
        print("\nOther Configuration:")
        print("-" * 80)
        other_params = [k for k in config.keys() if k not in arch_params + train_params]
        for param in other_params:
            print(f"  {param}: {config[param]}")
        
        # Full config (pretty printed)
        print("\n" + "="*80)
        print("FULL CONFIGURATION (pretty printed)")
        print("="*80)
        pprint(config, indent=2, width=80)
    else:
        print("\n⚠ WARNING: No 'config' key found in checkpoint!")
    
    # Display training info
    print("\n" + "="*80)
    print("TRAINING INFORMATION")
    print("="*80)
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'val_loss' in checkpoint:
        print(f"  Validation Loss: {checkpoint['val_loss']:.6e}")
    if 'best_val_loss' in checkpoint:
        print(f"  Best Validation Loss: {checkpoint['best_val_loss']:.6e}")
    if 'val_correlation' in checkpoint:
        print(f"  Validation Correlation: {checkpoint['val_correlation']:.6f}" if checkpoint['val_correlation'] is not None else "  Validation Correlation: N/A")
    if 'best_val_correlation' in checkpoint:
        best_corr = checkpoint['best_val_correlation']
        if best_corr is not None and best_corr > -float('inf'):
            print(f"  Best Validation Correlation: {best_corr:.6f}")
        else:
            print(f"  Best Validation Correlation: N/A")
    
    # Model state dict info
    if 'model_state_dict' in checkpoint:
        print("\n" + "="*80)
        print("MODEL STATE DICT INFO")
        print("="*80)
        state_dict = checkpoint['model_state_dict']
        print(f"  Number of parameters: {len(state_dict)}")
        
        # Count total parameters
        total_params = 0
        trainable_params = 0
        for key, value in state_dict.items():
            param_count = value.numel()
            total_params += param_count
            if 'weight' in key or 'bias' in key:
                trainable_params += param_count
        
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        # Show layer structure
        print("\n  Layer structure:")
        for key in sorted(state_dict.keys()):
            shape = list(state_dict[key].shape)
            print(f"    {key}: {shape}")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    model_path = "/scratch/gpfs/JDUNKLEY/hshao/old_data/ILC_interscale_unet_64/unnormalized_full/best_model_153600_19200_nonorm.pt"
    inspect_model(model_path)

