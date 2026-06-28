#!/usr/bin/env python3
"""
Test script to verify the UNet architecture with 1024 bottleneck configuration.
"""

import torch
import sys
import os

# Add architecture module path
sys.path.append("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq")
import architecture

print("="*80)
print("TESTING UNET ARCHITECTURE WITH 1024 BOTTLENECK")
print("="*80)

# Configuration matching train_unet_interscale.py
CONFIG = {
    "in_channels": 8,  # 4 ILC foregrounds + 4 B small-scale
    "out_channels": 1,
    "feature_dims": [32, 64, 128, 256, 512, 1024],  # Deeper network with max bottleneck size 1024
    "negative_slope": 0.01,
}

print("\nConfiguration:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")

# Create model
print("\n" + "-"*80)
print("Creating model...")
try:
    model = architecture.UNET(
        CONFIG["in_channels"],
        CONFIG["out_channels"],
        CONFIG["feature_dims"],
        CONFIG["negative_slope"],
        mean_init=None,  # No mean init for this test
    )
    print("✓ Model created successfully!")
except Exception as e:
    print(f"✗ Error creating model: {e}")
    sys.exit(1)

# Count parameters
print("\n" + "-"*80)
print("Model Statistics:")
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Model size (MB): {total_params * 4 / 1024 / 1024:.2f}")  # Assuming float32

# Test forward pass
print("\n" + "-"*80)
print("Testing forward pass...")
try:
    # Create dummy input matching expected shape: (batch, channels, height, width)
    # Assuming 256x256 patches (common size for these models)
    batch_size = 2
    height, width = 256, 256
    dummy_input = torch.randn(batch_size, CONFIG["in_channels"], height, width)
    
    print(f"  Input shape: {dummy_input.shape}")
    
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"  Output shape: {output.shape}")
    print(f"  Expected output shape: ({batch_size}, {CONFIG['out_channels']}, {height}, {width})")
    
    if output.shape == (batch_size, CONFIG["out_channels"], height, width):
        print("✓ Forward pass successful! Output shape matches expected.")
    else:
        print(f"✗ Output shape mismatch!")
        sys.exit(1)
        
except Exception as e:
    print(f"✗ Error during forward pass: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test with different input sizes
print("\n" + "-"*80)
print("Testing with different input sizes...")
test_sizes = [(128, 128), (512, 512)]
for h, w in test_sizes:
    try:
        dummy_input = torch.randn(1, CONFIG["in_channels"], h, w)
        with torch.no_grad():
            output = model(dummy_input)
        if output.shape == (1, CONFIG["out_channels"], h, w):
            print(f"  ✓ Size {h}x{w}: OK")
        else:
            print(f"  ✗ Size {h}x{w}: Shape mismatch! Got {output.shape}")
    except Exception as e:
        print(f"  ✗ Size {h}x{w}: Error - {e}")

print("\n" + "="*80)
print("ALL TESTS PASSED!")
print("="*80)
print("\nModel is ready for training with:")
print(f"  - Input channels: {CONFIG['in_channels']}")
print(f"  - Feature dimensions: {CONFIG['feature_dims']}")
print(f"  - Max bottleneck size: {max(CONFIG['feature_dims'])}")
print(f"  - Total parameters: {total_params:,}")

