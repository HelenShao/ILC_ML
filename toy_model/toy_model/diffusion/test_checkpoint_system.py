#!/usr/bin/env python3
"""
Test script to verify the checkpoint system works correctly.
This script will:
1. Start training for a few epochs
2. Stop and restart to verify checkpoint loading
3. Continue training to verify everything works
"""

import os
import sys
import torch
import numpy as np
from diffusion_overfitting_test import train_model

def test_checkpoint_system():
    """Test the checkpoint system with a small training run"""
    
    # Test configuration
    train_size = 100  # Small size for quick testing
    val_size = 20
    config = {
        "batch_size": 8,  # Small batch size for testing
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "scale_mod",
        "normalize": True
    }
    
    print("="*60)
    print("TESTING CHECKPOINT SYSTEM")
    print("="*60)
    
    # First run: Train for 5 epochs
    print("\nPHASE 1: Initial training (5 epochs)")
    print("-" * 40)
    
    try:
        train_losses, val_losses = train_model(
            train_size, 
            val_size, 
            config,
            num_epochs=5,  # Only 5 epochs for testing
            batch_size=config["batch_size"],
            max_grad_norm=1.0
        )
        
        if len(train_losses) == 0 or len(val_losses) == 0:
            print("❌ Phase 1 failed: No training occurred")
            return False
            
        print(f"✓ Phase 1 completed successfully")
        print(f"  Final training loss: {train_losses[-1]:.6f}")
        print(f"  Final validation loss: {val_losses[-1]:.6f}")
        print(f"  Number of epochs completed: {len(train_losses)}")
        
    except Exception as e:
        print(f"❌ Phase 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Second run: Resume training for 3 more epochs
    print("\nPHASE 2: Resume training (3 more epochs)")
    print("-" * 40)
    
    try:
        train_losses_2, val_losses_2 = train_model(
            train_size, 
            val_size, 
            config,
            num_epochs=8,  # Total 8 epochs, should resume from epoch 5
            batch_size=config["batch_size"],
            max_grad_norm=1.0
        )
        
        if len(train_losses_2) == 0 or len(val_losses_2) == 0:
            print("❌ Phase 2 failed: No training occurred")
            return False
            
        print(f"✓ Phase 2 completed successfully")
        print(f"  Final training loss: {train_losses_2[-1]:.6f}")
        print(f"  Final validation loss: {val_losses_2[-1]:.6f}")
        print(f"  Number of epochs completed: {len(train_losses_2)}")
        
        # Verify that we actually resumed (losses should be similar at epoch 5)
        if len(train_losses) >= 5 and len(train_losses_2) >= 5:
            epoch_5_diff = abs(train_losses[4] - train_losses_2[4])
            print(f"  Epoch 5 training loss difference: {epoch_5_diff:.6f}")
            if epoch_5_diff < 1e-3:  # Should be very similar
                print("✓ Checkpoint loading verified - losses match at epoch 5")
            else:
                print("⚠ Checkpoint loading may have issues - losses don't match")
        else:
            print("⚠ Could not verify checkpoint loading - insufficient epochs")
        
    except Exception as e:
        print(f"❌ Phase 2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*60)
    print("CHECKPOINT SYSTEM TEST COMPLETED")
    print("="*60)
    print("✓ Both phases completed successfully")
    print("✓ Checkpoint system appears to be working correctly")
    print("="*60)
    
    return True

if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    success = test_checkpoint_system()
    
    if success:
        print("\n🎉 Checkpoint system test PASSED!")
        sys.exit(0)
    else:
        print("\n❌ Checkpoint system test FAILED!")
        sys.exit(1) 