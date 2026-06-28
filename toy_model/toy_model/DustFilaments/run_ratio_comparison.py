#!/usr/bin/env python3
"""
Script to run UNet-ILC comparison for different foreground-to-CMB ratio values.
This will create separate output directories for each ratio.
"""

import subprocess
import sys
import os

def run_ratio_analysis(ratio_values, dataset="test", quality_threshold=0.8):
    """
    Run the UNet-ILC comparison for different ratio values.
    
    Args:
        ratio_values (list): List of ratio values to test
        dataset (str): Dataset to use ('train', 'valid', 'test')
        quality_threshold (float): Quality threshold for UNet foreground correlation
    """
    
    script_path = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/create_multi_freq_datasets_and_apply_ilc.py"
    
    for ratio in ratio_values:
        print(f"\n{'='*80}")
        print(f"RUNNING ANALYSIS FOR RATIO {ratio}")
        print(f"{'='*80}")
        
        # Build command
        cmd = [
            "python", script_path,
            "--unet-ilc-comparison",
            "--comparison-dataset", dataset,
            "--quality-threshold", str(quality_threshold),
            "--ratio-fg-to-cmb", str(ratio)
        ]
        
        print(f"Command: {' '.join(cmd)}")
        
        try:
            # Run the command
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"✓ Successfully completed ratio {ratio}")
            
            # Print any important output
            if result.stdout:
                lines = result.stdout.split('\n')
                for line in lines:
                    if 'Saved' in line or 'Found' in line or 'Quality threshold' in line:
                        print(f"  {line}")
                        
        except subprocess.CalledProcessError as e:
            print(f"✗ Error running ratio {ratio}:")
            print(f"  Return code: {e.returncode}")
            print(f"  Error output: {e.stderr}")
            print(f"  Continuing with next ratio...")
            continue
    
    print(f"\n{'='*80}")
    print("ALL RATIO ANALYSES COMPLETED")
    print(f"{'='*80}")

if __name__ == "__main__":
    # Define ratio values to test
    ratio_values = [1, 2, 5, 10]
    
    # You can modify these parameters
    dataset = "test"  # or "train", "valid"
    quality_threshold = 0.8
    
    print(f"Running UNet-ILC comparison for ratios: {ratio_values}")
    print(f"Dataset: {dataset}")
    print(f"Quality threshold: {quality_threshold}")
    
    run_ratio_analysis(ratio_values, dataset, quality_threshold)

