#!/usr/bin/env python3
"""
Check what's in the checkpoint file to verify it has all necessary info for resuming.
"""

import torch
import sys

checkpoint_path = "/scratch/gpfs/JDUNKLEY/hshao/old_data/ILC_interscale_unet_64/normalized_full_et/checkpoint_153600_19200_norm.pt"

print("="*80)
print(f"Checking checkpoint: {checkpoint_path}")
print("="*80)

try:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    print("\nCheckpoint keys:")
    print("-" * 80)
    for key in checkpoint.keys():
        print(f"  - {key}")
    
    # Check for config
    if 'config' in checkpoint:
        print("\n" + "="*80)
        print("CONFIGURATION FOUND IN CHECKPOINT")
        print("="*80)
        config = checkpoint['config']
        
        print("\nArchitecture Parameters:")
        print("-" * 80)
        arch_params = ['in_channels', 'out_channels', 'feature_dims', 'negative_slope']
        for param in arch_params:
            if param in config:
                print(f"  {param}: {config[param]}")
        
        print("\nTraining Parameters:")
        print("-" * 80)
        train_params = ['batch_size', 'learning_rate', 'weight_decay', 'num_epochs']
        for param in train_params:
            if param in config:
                print(f"  {param}: {config[param]}")
    else:
        print("\n⚠ WARNING: No 'config' key found in checkpoint!")
        print("  The script may not be able to recreate the model architecture correctly.")
    
    # Check training state
    print("\n" + "="*80)
    print("TRAINING STATE")
    print("="*80)
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'best_val_loss' in checkpoint:
        print(f"  Best validation loss: {checkpoint['best_val_loss']:.6e}")
    if 'val_loss' in checkpoint:
        print(f"  Last validation loss: {checkpoint['val_loss']:.6e}")
    if 'optimizer_state_dict' in checkpoint:
        print(f"  ✓ Optimizer state: Present")
    else:
        print(f"  ✗ Optimizer state: Missing")
    if 'scheduler_state_dict' in checkpoint:
        print(f"  ✓ Scheduler state: Present")
    else:
        print(f"  ✗ Scheduler state: Missing")
    if 'train_losses' in checkpoint:
        print(f"  ✓ Training losses history: Present ({len(checkpoint['train_losses'])} epochs)")
    if 'val_losses' in checkpoint:
        print(f"  ✓ Validation losses history: Present ({len(checkpoint['val_losses'])} epochs)")
    
    print("\n" + "="*80)
    print("CHECKPOINT STATUS")
    print("="*80)
    has_config = 'config' in checkpoint
    has_optimizer = 'optimizer_state_dict' in checkpoint
    has_scheduler = 'scheduler_state_dict' in checkpoint
    has_model_state = 'model_state_dict' in checkpoint
    
    if has_config and has_optimizer and has_scheduler and has_model_state:
        print("✓ Checkpoint is complete and ready for resuming!")
    else:
        print("⚠ Checkpoint may be incomplete:")
        if not has_config:
            print("  - Missing config (needed to recreate model architecture)")
        if not has_optimizer:
            print("  - Missing optimizer state")
        if not has_scheduler:
            print("  - Missing scheduler state")
        if not has_model_state:
            print("  - Missing model state")
    
except Exception as e:
    print(f"Error loading checkpoint: {e}")
    import traceback
    traceback.print_exc()

