#!/usr/bin/env python3
"""
Script to convert calibrated_global_pixel_statistics.npz to the format expected by the architecture.
"""

import numpy as np
import os

def convert_statistics():
    """Convert calibrated_global_pixel_statistics.npz to the expected format."""
    
    # Load the original statistics file
    data = np.load('calibrated_global_pixel_statistics.npz', allow_pickle=True)
    
    # Extract the statistics
    small_scale_stats = data['small_scale_stats'].item()
    large_scale_stats = data['large_scale_stats'].item()
    
    # Create the new format
    # train_x_mean corresponds to the mean of small-scales
    train_x_mean = small_scale_stats['mean']
    train_x_std = small_scale_stats['std']
    
    # train_y_mean and train_y_std correspond to mean and std of large-scales
    train_y_mean = large_scale_stats['mean']
    train_y_std = large_scale_stats['std']
    
    # Save in the new format
    np.savez('dust_filaments_statistics.npz',
             train_x_mean=train_x_mean,
             train_x_std=train_x_std,
             train_y_mean=train_y_mean,
             train_y_std=train_y_std)
    
    print("Converted statistics:")
    print(f"train_x_mean (small-scale mean): {train_x_mean:.2e}")
    print(f"train_x_std (small-scale std): {train_x_std:.2e}")
    print(f"train_y_mean (large-scale mean): {train_y_mean:.2e}")
    print(f"train_y_std (large-scale std): {train_y_std:.2e}")
    print("\nSaved as 'dust_filaments_statistics.npz'")

if __name__ == "__main__":
    convert_statistics() 