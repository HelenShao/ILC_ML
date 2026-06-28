#!/usr/bin/env python3
"""
Script to load calibrated DustFilaments patch files and compute global pixel statistics.
Loads calibrated_all_patches_large.npy and calibrated_all_patches_small.npy files
and computes global pixel statistics, saving them to a .npz file.
"""

import os
import numpy as np

def compute_global_statistics(patches_array, scale_type):
    """Compute global pixel statistics across all patches."""
    print(f"\nComputing global statistics for {scale_type} scale patches...")
    
    # Flatten all patches to get all pixels
    all_pixels = patches_array.flatten()
    
    # Compute global statistics
    global_mean = np.mean(all_pixels)
    global_std = np.std(all_pixels)
    global_min = np.min(all_pixels)
    global_max = np.max(all_pixels)
    
    print(f"Global {scale_type} scale statistics:")
    print(f"Mean: {global_mean:.2e}")
    print(f"Std: {global_std:.2e}")
    print(f"Min: {global_min:.2e}")
    print(f"Max: {global_max:.2e}")
    print(f"Total number of pixels: {len(all_pixels):,}")
    
    return {
        'mean': global_mean,
        'std': global_std,
        'min': global_min,
        'max': global_max,
        'total_pixels': len(all_pixels)
    }

def main():
    """Main function to load calibrated patch files and compute statistics."""
    print(f"{'='*80}")
    print("Loading calibrated DustFilaments patch files and computing statistics")
    print(f"{'='*80}")
    
    # Directory containing the patch files
    data_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    
    # File paths for the calibrated patch files
    small_file_path = os.path.join(data_dir, "calibrated_all_patches_small.npy")
    large_file_path = os.path.join(data_dir, "calibrated_all_patches_large.npy")
    
    # Check if files exist
    if not os.path.exists(small_file_path):
        print(f"Error: Small scale patch file not found at {small_file_path}")
        return
    
    if not os.path.exists(large_file_path):
        print(f"Error: Large scale patch file not found at {large_file_path}")
        return
    
    print("Loading calibrated patch files...")
    
    # Load the patch files
    try:
        small_patches = np.load(small_file_path)
        large_patches = np.load(large_file_path)
        
        print(f"Successfully loaded patch files:")
        print(f"Small scale patches shape: {small_patches.shape}")
        print(f"Large scale patches shape: {large_patches.shape}")
        
    except Exception as e:
        print(f"Error loading patch files: {e}")
        return
    
    # Compute global pixel statistics
    print(f"\n{'='*80}")
    print("Computing global pixel statistics")
    print(f"{'='*80}")
    
    small_stats = compute_global_statistics(small_patches, "small")
    large_stats = compute_global_statistics(large_patches, "large")
    
    # Save statistics to .npz file
    output_file = os.path.join(data_dir, "calibrated_global_pixel_statistics.npz")
    
    np.savez(output_file, 
             small_scale_stats=small_stats,
             large_scale_stats=large_stats)
    
    print(f"\nSaved calibrated_global_pixel_statistics.npz in {data_dir}")
    
    print(f"\n{'='*80}")
    print("STATISTICS COMPUTATION COMPLETED!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main() 