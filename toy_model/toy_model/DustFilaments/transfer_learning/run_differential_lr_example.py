#!/usr/bin/env python3
"""
Example script demonstrating different fine-tuning strategies with differential learning rates

This script shows how to use the domain adaptation fine-tuning with different options:
1. Frozen encoder (default)
2. Fine-tuned encoder with differential learning rates
3. Fine-tuned encoder with same learning rate
"""

import subprocess
import os

def run_differential_lr_example():
    """Run example with differential learning rates"""
    
    # Example paths (modify these for your setup)
    pretrained_model = "experiment_1000/pretrain_normalized/best_model_800_100.pt"
    dataset_path = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl"
    
    print("=== Domain Adaptation Fine-tuning Examples ===\n")
    
    # Example 1: Frozen encoder (default behavior)
    print("1. Frozen Encoder (Default)")
    print("   - Encoder layers frozen")
    print("   - Only decoder layers fine-tuned")
    print("   - Single learning rate for all trainable parameters")
    print()
    
    cmd1 = [
        "python", "domain_adaptation_finetune.py",
        "--pretrained-model", pretrained_model,
        "--dataset-path", dataset_path,
        "--output-dir", "./results_frozen_encoder",
        "--learning-rate", "1e-4",
        "--normalize",
        "--freeze-encoder"
    ]
    
    print("Command:", " ".join(cmd1))
    print()
    
    # Example 2: Fine-tuned encoder with differential learning rates
    print("2. Fine-tuned Encoder with Differential Learning Rates")
    print("   - Encoder layers fine-tuned with smaller learning rate")
    print("   - Decoder layers fine-tuned with moderate learning rate")
    print("   - Final conv layers fine-tuned with larger learning rate")
    print()
    
    cmd2 = [
        "python", "domain_adaptation_finetune.py",
        "--pretrained-model", pretrained_model,
        "--dataset-path", dataset_path,
        "--output-dir", "./results_differential_lr",
        "--learning-rate", "1e-4",
        "--normalize",
        "--no-freeze-encoder",
        "--use-differential-lr",
        "--encoder-lr-factor", "0.1",
        "--final-conv-lr-factor", "10.0"
    ]
    
    print("Command:", " ".join(cmd2))
    print()
    
    # Example 3: Fine-tuned encoder with same learning rate
    print("3. Fine-tuned Encoder with Same Learning Rate")
    print("   - All layers fine-tuned with same learning rate")
    print("   - No differential learning rates")
    print()
    
    cmd3 = [
        "python", "domain_adaptation_finetune.py",
        "--pretrained-model", pretrained_model,
        "--dataset-path", dataset_path,
        "--output-dir", "./results_same_lr",
        "--learning-rate", "1e-4",
        "--normalize",
        "--no-freeze-encoder"
    ]
    
    print("Command:", " ".join(cmd3))
    print()
    
    # Example 4: Conservative fine-tuning
    print("4. Conservative Fine-tuning")
    print("   - Encoder layers fine-tuned with very small learning rate")
    print("   - Decoder layers fine-tuned with moderate learning rate")
    print()
    
    cmd4 = [
        "python", "domain_adaptation_finetune.py",
        "--pretrained-model", pretrained_model,
        "--dataset-path", dataset_path,
        "--output-dir", "./results_conservative",
        "--learning-rate", "1e-4",
        "--normalize",
        "--no-freeze-encoder",
        "--use-differential-lr",
        "--encoder-lr-factor", "0.01",
        "--final-conv-lr-factor", "5.0"
    ]
    
    print("Command:", " ".join(cmd4))
    print()
    
    print("=== Learning Rate Summary ===")
    print("Base learning rate: 1e-4")
    print()
    print("Example 1 (Frozen):")
    print("  - Encoder: Frozen (lr = 0)")
    print("  - Decoder: 1e-4")
    print("  - Final conv: 1e-4")
    print()
    print("Example 2 (Differential):")
    print("  - Encoder: 1e-5 (0.1 × base)")
    print("  - Decoder: 1e-4 (base)")
    print("  - Final conv: 1e-3 (10.0 × base)")
    print()
    print("Example 3 (Same LR):")
    print("  - Encoder: 1e-4 (base)")
    print("  - Decoder: 1e-4 (base)")
    print("  - Final conv: 1e-4 (base)")
    print()
    print("Example 4 (Conservative):")
    print("  - Encoder: 1e-6 (0.01 × base)")
    print("  - Decoder: 1e-4 (base)")
    print("  - Final conv: 5e-4 (5.0 × base)")
    print()
    
    print("To run any of these examples, uncomment the corresponding subprocess.run() call below:")
    print()
    
    # Uncomment the example you want to run:
    
    # Example 1: Frozen encoder
    # subprocess.run(cmd1)
    
    # Example 2: Differential learning rates
    # subprocess.run(cmd2)
    
    # Example 3: Same learning rate
    # subprocess.run(cmd3)
    
    # Example 4: Conservative fine-tuning
    # subprocess.run(cmd4)

if __name__ == "__main__":
    run_differential_lr_example()
