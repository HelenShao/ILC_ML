#!/usr/bin/env python3
"""
Script to concatenate three sets of patch files and compute global statistics.
Loads patches from simulations 1-50, 51-100, and 101-150, concatenates them,
and computes global pixel statistics across all patches.
"""

import os
import numpy as np
import argparse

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
    """Main function to concatenate patches and compute statistics."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Concatenate three patch files and compute statistics")
    parser.add_argument('file1', help='First patch file (e.g., calibrated_1_50_all_patches_small.npy)')
    parser.add_argument('file2', help='Second patch file (e.g., calibrated_51_100_all_patches_small.npy)')
    parser.add_argument('file3', help='Third patch file (e.g., calibrated_101_150_all_patches_small.npy)')
    args = parser.parse_args()
    
    # Directory containing the patch files
    data_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    
    # Output directory for concatenated arrays
    output_dir = "/tigress/hshao/DustFilaments_data/concatenated_patches_test"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # File paths for the three sets of patches (command line version)
    large_patch_files = [
        args.file1,
        args.file2,
        args.file3
    ]

    # Old hardcoded version:
    # small_patch_files = [
    #     os.path.join(data_dir, "calibrated_1_50_all_patches_small.npy"),
    #     os.path.join(data_dir, "calibrated_51_100_all_patches_small.npy"),
    #     os.path.join(data_dir, "calibrated_101_150_all_patches_small.npy")
    # ]
    
    # large_patch_files = [
    #     os.path.join(data_dir, "calibrated_1_50_all_patches_large.npy"),
    #     os.path.join(data_dir, "calibrated_51_100_all_patches_large.npy"),
    #     os.path.join(data_dir, "calibrated_101_150_all_patches_large.npy")
    # ]
    
    # print("Loading small scale patch files...")
    # small_patches_list = []
    # for i, file_path in enumerate(small_patch_files):
    #     if os.path.exists(file_path):
    #         patches = np.load(file_path)
    #         print(f"  Loaded {file_path}: shape {patches.shape}")
    #         small_patches_list.append(patches)
    #     else:
    #         print(f"  Warning: File not found: {file_path}")
    
    print("\nLoading large scale patch files...")
    large_patches_list = []
    for i, file_path in enumerate(large_patch_files):
        if os.path.exists(file_path):
            patches = np.load(file_path)
            print(f"  Loaded {file_path}: shape {patches.shape}")
            large_patches_list.append(patches)
        else:
            print(f"  Warning: File not found: {file_path}")
    
    # # Concatenate small scale patches
    # if small_patches_list:
    #     print(f"\nConcatenating {len(small_patches_list)} small scale patch arrays...")
    #     concatenated_small = np.concatenate(small_patches_list, axis=0)
    #     print(f"Concatenated small scale patches shape: {concatenated_small.shape}")
    # else:
    #     print("No small scale patch files found!")
    #     return
    
    # Concatenate large scale patches
    if large_patches_list:
        print(f"\nConcatenating {len(large_patches_list)} large scale patch arrays...")
        concatenated_large = np.concatenate(large_patches_list, axis=0)
        print(f"Concatenated large scale patches shape: {concatenated_large.shape}")
    else:
        print("No large scale patch files found!")
        return

    #concatenated_small = np.load("/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy")
    concatenated_large = np.load("/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy")
    
    # # Compute global statistics
    # print(f"\n{'='*80}")
    # print("Computing global pixel statistics")
    # print(f"{'='*80}")
    
    # small_stats = compute_global_statistics(concatenated_small, "small")
    # large_stats = compute_global_statistics(concatenated_large, "large")
    
    # Save concatenated arrays
    print(f"\n{'='*80}")
    print("Saving concatenated arrays")
    print(f"{'='*80}")
    
    #concatenated_small_path = os.path.join(output_dir, "concatenated_all_patches_small.npy")
    concatenated_large_path = os.path.join(output_dir, "concatenated_all_patches_large.npy")
    
    #np.save(concatenated_small_path, concatenated_small)
    np.save(concatenated_large_path, concatenated_large)
    
    #print(f"Saved concatenated small scale patches: {concatenated_small_path}")
    print(f"Saved concatenated large scale patches: {concatenated_large_path}")
    
    # # Save statistics in the format expected by the UNet
    # stats_path = os.path.join(data_dir, "concatenated_global_pixel_statistics.npz")
    # np.savez(stats_path, 
    #          train_x_mean=small_stats['mean'],
    #          train_x_std=small_stats['std'],
    #          train_y_mean=large_stats['mean'],
    #          train_y_std=large_stats['std'])
    
    # print(f"Saved global statistics: {stats_path}")
    
    print(f"\n{'='*80}")
    print("CONCATENATION AND STATISTICS COMPLETED!")
    print(f"{'='*80}")

def concatenate_multi_freq_patches():
    """Concatenate the three simulation ranges for each frequency (95, 145, 220, 270 GHz)."""
    print(f"\n{'='*80}")
    print("MULTI-FREQUENCY PATCH CONCATENATION")
    print(f"{'='*80}")
    
    # Define frequencies and their storage locations
    frequencies = [95, 145, 220, 270]
    
    # Define base directories where individual files are actually stored
    freq_dirs = {
        95: "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments",  # Actual files
        145: "/tigress/hshao/DustFilaments_data",                  # Actual files
        220: "/tigress/hshao/DustFilaments_data",                  # Actual files
        270: "/tigress/hshao/DustFilaments_data"                   # Actual files
    }
    
    # Define output directories for each frequency
    output_dirs = {
        95: "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments",  # Save 95 GHz locally
        145: "/tigress/hshao/DustFilaments_data/concatenated_patches",
        220: "/tigress/hshao/DustFilaments_data/concatenated_patches",
        270: "/tigress/hshao/DustFilaments_data/concatenated_patches"
    }
    
    # Create output directories if they don't exist
    for output_dir in set(output_dirs.values()):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    for freq in frequencies:
        print(f"\n{'-'*60}")
        print(f"Processing {freq} GHz frequency")
        print(f"{'-'*60}")
        
        # Define the three file paths for this frequency
        base_dir = freq_dirs[freq]
        patch_files = [
            os.path.join(base_dir, f"sim1-50_freq{freq}_all_patches.npy"),
            os.path.join(base_dir, f"sim51-100_freq{freq}_all_patches.npy"),
            os.path.join(base_dir, f"sim101-150_freq{freq}_all_patches.npy")
        ]
        
        # Load the three files
        print(f"Loading {freq} GHz patch files...")
        patches_list = []
        for i, file_path in enumerate(patch_files):
            if os.path.exists(file_path):
                patches = np.load(file_path)
                print(f"  Loaded {os.path.basename(file_path)}: shape {patches.shape}")
                patches_list.append(patches)
            else:
                print(f"  Warning: File not found: {file_path}")
        
        # Concatenate if all files were loaded
        if len(patches_list) == 3:
            print(f"\nConcatenating {len(patches_list)} patch arrays for {freq} GHz...")
            concatenated_patches = np.concatenate(patches_list, axis=0)
            print(f"Concatenated {freq} GHz patches shape: {concatenated_patches.shape}")
            
            # Delete individual files IMMEDIATELY after concatenation to save storage space
            print(f"Deleting individual files to save storage space...")
            for file_path in patch_files:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"  Deleted: {os.path.basename(file_path)}")
            
            # Save concatenated array to appropriate output directory
            output_dir = output_dirs[freq]
            output_path = os.path.join(output_dir, f"concatenated_all_patches_freq{freq}.npy")
            print(f"Saving concatenated array to: {output_path}")
            np.save(output_path, concatenated_patches)
            print(f"Saved: {output_path}")
            
            # Create symbolic link for 95 GHz in the consolidated directory
            if freq == 95:
                symlink_dir = "/tigress/hshao/DustFilaments_data/concatenated_patches"
                if not os.path.exists(symlink_dir):
                    os.makedirs(symlink_dir)
                symlink_path = os.path.join(symlink_dir, f"concatenated_all_patches_freq{freq}.npy")
                # Remove existing symlink if it exists
                if os.path.exists(symlink_path) or os.path.islink(symlink_path):
                    os.remove(symlink_path)
                os.symlink(output_path, symlink_path)
                print(f"Created symbolic link: {symlink_path} -> {output_path}")
            
            # Print summary statistics
            print(f"Total patches: {concatenated_patches.shape[0]:,}")
            print(f"Patch dimensions: {concatenated_patches.shape[1]}x{concatenated_patches.shape[2]}")
            print(f"Data range: [{np.min(concatenated_patches):.2e}, {np.max(concatenated_patches):.2e}]")
        else:
            print(f"Error: Could not load all 3 files for {freq} GHz (found {len(patches_list)}/3)")
    
    print(f"\n{'='*80}")
    print("MULTI-FREQUENCY CONCATENATION COMPLETED!")
    print("Generated files:")
    for freq in frequencies:
        actual_location = output_dirs[freq]
        if freq == 95:
            print(f"  - concatenated_all_patches_freq{freq}.npy (saved to: {actual_location})")
            print(f"    └── Symlink created: /tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq{freq}.npy")
        else:
            print(f"  - concatenated_all_patches_freq{freq}.npy (saved to: {actual_location})")
    print(f"{'='*80}")

def concatenate_single_freq(test_freq):
    """Concatenate patches for a single frequency (for testing)."""
    print(f"\n{'='*80}")
    print(f"SINGLE FREQUENCY TEST: {test_freq} GHz")
    print(f"{'='*80}")
    
    # Define frequency directories (same as multi-freq function)
    freq_dirs = {
        95: "/scratch/gpfs/hshao/ILC_ML/toy_model/concatenated_patches",
        145: "/tigress/hshao/DustFilaments_data/concatenated_patches",
        220: "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments", 
        270: "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    }
    
    # Define output directories for each frequency
    output_dirs = {
        95: "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments",  # Save 95 GHz locally
        145: "/tigress/hshao/DustFilaments_data/concatenated_patches",
        220: "/tigress/hshao/DustFilaments_data/concatenated_patches",
        270: "/tigress/hshao/DustFilaments_data/concatenated_patches"
    }
    
    # Use the same directory mapping as the multi-freq function
    freq_dirs_test = {
        95: "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments",  # Actual files
        145: "/tigress/hshao/DustFilaments_data",                  # Actual files
        220: "/tigress/hshao/DustFilaments_data",                  # Actual files
        270: "/tigress/hshao/DustFilaments_data"                   # Actual files
    }
    base_dir = freq_dirs_test[test_freq]
    
    patch_files = [
        os.path.join(base_dir, f"sim1-50_freq{test_freq}_all_patches.npy"),
        os.path.join(base_dir, f"sim51-100_freq{test_freq}_all_patches.npy"),
        os.path.join(base_dir, f"sim101-150_freq{test_freq}_all_patches.npy")
    ]
    
    print(f"Testing concatenation for {test_freq} GHz...")
    print(f"Looking for files in: {base_dir}")
    
    # Load the three files
    print(f"Loading {test_freq} GHz patch files...")
    patches_list = []
    for i, file_path in enumerate(patch_files):
        if os.path.exists(file_path):
            patches = np.load(file_path)
            print(f"  Loaded {os.path.basename(file_path)}: shape {patches.shape}")
            patches_list.append(patches)
        else:
            print(f"  ERROR: File not found: {file_path}")
    
    # Concatenate if all files were loaded
    if len(patches_list) == 3:
        print(f"\nConcatenating {len(patches_list)} patch arrays for {test_freq} GHz...")
        concatenated_patches = np.concatenate(patches_list, axis=0)
        print(f"Concatenated {test_freq} GHz patches shape: {concatenated_patches.shape}")
        
        # Delete individual files IMMEDIATELY after concatenation to save storage space
        print(f"Deleting individual files to save storage space...")
        for file_path in patch_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"  Deleted: {os.path.basename(file_path)}")
        
        # Save concatenated array to appropriate output directory
        output_dir = output_dirs[test_freq]
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_path = os.path.join(output_dir, f"concatenated_all_patches_freq{test_freq}.npy")
        print(f"Saving concatenated array to: {output_path}")
        np.save(output_path, concatenated_patches)
        print(f"Saved: {output_path}")
        
        # Create symbolic link for 95 GHz in the consolidated directory
        if test_freq == 95:
            symlink_dir = "/tigress/hshao/DustFilaments_data/concatenated_patches"
            if not os.path.exists(symlink_dir):
                os.makedirs(symlink_dir)
            symlink_path = os.path.join(symlink_dir, f"concatenated_all_patches_freq{test_freq}.npy")
            # Remove existing symlink if it exists
            if os.path.exists(symlink_path) or os.path.islink(symlink_path):
                os.remove(symlink_path)
            os.symlink(output_path, symlink_path)
            print(f"Created symbolic link: {symlink_path} -> {output_path}")
        
        # Print summary statistics/tigress/hshao/DustFilaments_data/
        print(f"Total patches: {concatenated_patches.shape[0]:,}")
        print(f"Patch dimensions: {concatenated_patches.shape[1]}x{concatenated_patches.shape[2]}")
        print(f"Data range: [{np.min(concatenated_patches):.2e}, {np.max(concatenated_patches):.2e}]")
        
        print(f"\n{'='*80}")
        print(f"SUCCESS: {test_freq} GHz concatenation completed!")
        print(f"Generated: {output_path}")
        print(f"{'='*80}")
    else:
        print(f"ERROR: Could not load all 3 files for {test_freq} GHz (found {len(patches_list)}/3)")

if __name__ == "__main__":
    # Check command line arguments to determine which function to run
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--multi-freq":
        concatenate_multi_freq_patches()
    elif len(sys.argv) > 2 and sys.argv[1] == "--test-freq":
        test_freq = int(sys.argv[2])
        if test_freq in [95, 145, 220, 270]:
            concatenate_single_freq(test_freq)
        else:
            print("Error: Frequency must be one of: 95, 145, 220, 270")
    else:
        main() 