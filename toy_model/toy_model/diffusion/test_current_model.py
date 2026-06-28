#!/usr/bin/env python3
"""
Test script to immediately evaluate the current checkpoint model.
This script will load the latest checkpoint and generate a sample to check correlation.
"""

import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from diffusers import DDPMScheduler
from diffusion_overfitting_test import (
    ClassConditionedUnet, 
    SimpleDataset, 
    get_global_statistics,
    generate_sample_image
)

def test_current_checkpoint():
    """Load the current checkpoint and test its performance"""
    
    # Configuration (should match your training config)
    train_size = 10000
    val_size = 2000
    config = {
        "batch_size": 32, 
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "scale_mod",
        "normalize": False
    }
    
    print("="*60)
    print("TESTING CURRENT CHECKPOINT MODEL")
    print("="*60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = f"experiment_{train_size}/results_{config['toy_model']}_diffusion"
    checkpoint_path = os.path.join(output_dir, f'checkpoint_{train_size}.pt')
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    print(f"✓ Found checkpoint: {checkpoint_path}")
    
    # Load checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        print(f"✓ Checkpoint loaded successfully")
        print(f"  - Epoch: {checkpoint.get('epoch', 'Unknown')}")
        print(f"  - Best validation loss: {checkpoint.get('best_val_loss', 'Unknown')}")
        print(f"  - Training losses: {len(checkpoint.get('train_losses', []))} epochs")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return False
    
    # Create noise scheduler (same as training)
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        clip_sample=False,
    )
    
    # Get normalization statistics if needed
    input_mean = None
    input_std = None
    target_mean = None
    target_std = None
    if config.get("normalize", True):
        print("Loading normalization statistics...")
        input_mean, input_std, target_mean, target_std = get_global_statistics(config)
    
    # Load validation seeds
    seeds_file = f'seeds_{train_size}.npz'
    if os.path.exists(seeds_file):
        print(f"Loading validation seeds from {seeds_file}")
        seeds_data = np.load(seeds_file)
        val_seeds = seeds_data['val_seeds']
    else:
        print("⚠️ Seeds file not found, generating new validation seeds")
        val_seeds = [np.random.randint(0, 1000000) for _ in range(val_size)]
    
    # Create validation dataset
    val_dataset = SimpleDataset(
        num_samples=val_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        seeds=val_seeds
    )
    
    # Create validation loader
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    print(f"✓ Validation dataset created: {len(val_dataset)} samples")
    
    # Initialize model with same architecture
    model = ClassConditionedUnet(target_mean=0.0)
    model.to(device)
    
    # Load model state
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ Model state loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model state: {e}")
        return False
    
    # Set model to eval mode
    model.eval()
    
    print("\n" + "="*60)
    print("GENERATING SAMPLE TO TEST CORRELATION")
    print("="*60)
    
    # Generate sample and calculate correlation
    current_epoch = checkpoint.get('epoch', 999)
    try:
        mse, correlation = generate_sample_image(
            model, 
            noise_scheduler, 
            val_loader, 
            device, 
            output_dir, 
            current_epoch, 
            train_size
        )
        
        if correlation is not None:
            print(f"\n🎉 SUCCESS!")
            print(f"Model at epoch {current_epoch}:")
            print(f"  MSE: {mse:.6f}")
            print(f"  Correlation: {correlation:.6f}")
            
            if correlation >= 0.9:
                print(f"🎊 EXCELLENT! Correlation >= 0.9 achieved!")
            elif correlation >= 0.7:
                print(f"👍 Good progress! Correlation >= 0.7")
            elif correlation >= 0.5:
                print(f"📈 Making progress! Correlation >= 0.5")
            else:
                print(f"🔄 Still training needed")
                
        else:
            print(f"⚠️ Correlation could not be calculated, but sample was generated")
            print(f"  MSE: {mse:.6f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error generating sample: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    success = test_current_checkpoint()
    
    if success:
        print(f"\n✅ Model testing completed successfully!")
    else:
        print(f"\n❌ Model testing failed!")
    
    print("="*60)
