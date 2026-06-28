#!/usr/bin/env python3
"""
Example script for running domain adaptation fine-tuning

This script demonstrates how to use the domain_adaptation_finetune.py script
to perform domain adaptation with frozen encoder and fine-tuned decoder.
"""

import os
import subprocess
import sys

def run_domain_adaptation():
    """Run domain adaptation fine-tuning"""
    
    # Configuration
    pretrained_model_path = "experiment_full_dataset/results_DustFilaments/best_model_800_100.pt"
    dataset_path = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl"
    output_dir = "./domain_adaptation_results"
    
    # Check if pre-trained model exists
    if not os.path.exists(pretrained_model_path):
        print(f"Error: Pre-trained model not found at {pretrained_model_path}")
        print("Please train a model first using the main unet.py script")
        return False
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        print("Please check the dataset path")
        return False
    
    # Build command
    cmd = [
        "python", "domain_adaptation_finetune.py",
        "--pretrained-model", pretrained_model_path,
        "--dataset-path", dataset_path,
        "--output-dir", output_dir,
        "--learning-rate", "1e-4",  # Conservative learning rate for fine-tuning
        "--batch-size", "32",
        "--num-epochs", "100",
        "--normalize",  # Enable normalization
        "--seed", "42"
    ]
    
    print("Running domain adaptation fine-tuning...")
    print(f"Command: {' '.join(cmd)}")
    print()
    
    # Run the command
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\nDomain adaptation completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nError running domain adaptation: {e}")
        return False

def run_domain_adaptation_variants():
    """Run multiple domain adaptation experiments with different settings"""
    
    base_model = "experiment_full_dataset/results_DustFilaments/best_model_800_100.pt"
    dataset_path = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl"
    
    # Experiment configurations
    experiments = [
        {
            "name": "conservative_finetune",
            "lr": "1e-4",
            "epochs": "100",
            "normalize": True,
            "remove_mean": False
        },
        {
            "name": "aggressive_finetune", 
            "lr": "5e-4",
            "epochs": "50",
            "normalize": True,
            "remove_mean": False
        },
        {
            "name": "mean_only_normalization",
            "lr": "1e-4", 
            "epochs": "100",
            "normalize": True,
            "remove_mean": True
        },
        {
            "name": "no_normalization",
            "lr": "1e-4",
            "epochs": "100", 
            "normalize": False,
            "remove_mean": False
        }
    ]
    
    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"Running experiment: {exp['name']}")
        print(f"{'='*60}")
        
        output_dir = f"./domain_adaptation_results_{exp['name']}"
        
        cmd = [
            "python", "domain_adaptation_finetune.py",
            "--pretrained-model", base_model,
            "--dataset-path", dataset_path,
            "--output-dir", output_dir,
            "--learning-rate", exp["lr"],
            "--batch-size", "32",
            "--num-epochs", exp["epochs"],
            "--seed", "42"
        ]
        
        if exp["normalize"]:
            cmd.append("--normalize")
        
        if exp["remove_mean"]:
            cmd.append("--remove-mean")
        
        print(f"Command: {' '.join(cmd)}")
        print()
        
        try:
            subprocess.run(cmd, check=True, capture_output=False)
            print(f"Experiment {exp['name']} completed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error in experiment {exp['name']}: {e}")

def main():
    """Main function"""
    print("Domain Adaptation Fine-tuning Examples")
    print("="*50)
    
    if len(sys.argv) > 1 and sys.argv[1] == "--variants":
        print("Running multiple domain adaptation variants...")
        run_domain_adaptation_variants()
    else:
        print("Running single domain adaptation experiment...")
        run_domain_adaptation()
    
    print("\nAll experiments completed!")

if __name__ == "__main__":
    main()
