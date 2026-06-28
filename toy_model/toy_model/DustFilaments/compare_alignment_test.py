#!/usr/bin/env python3
"""
Script to compare newly generated test patches with existing concatenated patches
to verify alignment using the non-sequential ordering pattern.
"""

import numpy as np
import os

def get_simulation_start_index(sim_num):
    """Get the starting index for a simulation based on the non-sequential pattern."""
    if sim_num == 1:
        return 12800
    elif sim_num == 2:
        return 26880
    elif sim_num == 3:
        return 40960
    elif sim_num == 4:
        return 55040
    elif sim_num == 5:
        return 69120
    else:
        # For simulations beyond 5, we need to determine the pattern
        base_offset = 12800
        PATCHES_BETWEEN_TARGET_SIMS = 14080
        return base_offset + (sim_num - 1) * PATCHES_BETWEEN_TARGET_SIMS

def main():
    print("="*80)
    print("ALIGNMENT TEST COMPARISON")
    print("="*80)
    
    # Load the newly generated test patches
    test_small_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/test_sim1_freq220_small_patches.npy"
    test_large_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/test_sim1_freq220_large_patches.npy"
    
    print("Loading test patches...")
    test_small = np.load(test_small_file)
    test_large = np.load(test_large_file)
    
    print(f"Test small patches shape: {test_small.shape}")
    print(f"Test large patches shape: {test_large.shape}")
    
    # Load the existing concatenated patches
    existing_small_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_patches/concatenated_all_patches_small.npy"
    existing_large_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_patches/concatenated_all_patches_large.npy"
    
    print("Loading existing concatenated patches...")
    existing_small = np.load(existing_small_file)
    existing_large = np.load(existing_large_file)
    
    print(f"Existing small patches shape: {existing_small.shape}")
    print(f"Existing large patches shape: {existing_large.shape}")
    
    # Get the starting index for simulation 1
    start_idx = get_simulation_start_index(1)
    print(f"Simulation 1 should start at index: {start_idx}")
    
    # Extract the subset from existing patches
    num_patches = test_small.shape[0]
    print(f"Number of patches to compare: {num_patches}")
    
    existing_small_subset = existing_small[start_idx:start_idx+num_patches]
    existing_large_subset = existing_large[start_idx:start_idx+num_patches]
    
    print(f"Existing small subset shape: {existing_small_subset.shape}")
    print(f"Existing large subset shape: {existing_large_subset.shape}")
    
    # Compare the patches
    print("\n" + "="*80)
    print("COMPARISON RESULTS")
    print("="*80)
    
    # Check if identical
    small_identical = np.array_equal(test_small, existing_small_subset)
    large_identical = np.array_equal(test_large, existing_large_subset)
    
    print(f"Small scale patches identical: {small_identical}")
    print(f"Large scale patches identical: {large_identical}")
    
    if small_identical and large_identical:
        print("✅ PERFECT ALIGNMENT! Your new script is working correctly!")
        print("The patches are in the exact same order as the existing concatenated files.")
    else:
        print("❌ ALIGNMENT MISMATCH! There's a problem with the ordering.")
        
        # Provide some diagnostic information
        if not small_identical:
            print("\nSmall scale patch differences:")
            diff_indices = np.where(~np.isclose(test_small, existing_small_subset, rtol=1e-10, atol=1e-10))
            if len(diff_indices[0]) > 0:
                print(f"  First difference at patch {diff_indices[0][0]}, pixel ({diff_indices[1][0]}, {diff_indices[2][0]})")
                print(f"  Test value: {test_small[diff_indices[0][0], diff_indices[1][0], diff_indices[2][0]]}")
                print(f"  Existing value: {existing_small_subset[diff_indices[0][0], diff_indices[1][0], diff_indices[2][0]]}")
        
        if not large_identical:
            print("\nLarge scale patch differences:")
            diff_indices = np.where(~np.isclose(test_large, existing_large_subset, rtol=1e-10, atol=1e-10))
            if len(diff_indices[0]) > 0:
                print(f"  First difference at patch {diff_indices[0][0]}, pixel ({diff_indices[1][0]}, {diff_indices[2][0]})")
                print(f"  Test value: {test_large[diff_indices[0][0], diff_indices[1][0], diff_indices[2][0]]}")
                print(f"  Existing value: {existing_large_subset[diff_indices[0][0], diff_indices[1][0], diff_indices[2][0]]}")
    
    # Additional statistics
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    
    print("Test patches (first few):")
    print(f"  Small patch 0 mean: {test_small[0].mean():.2e}")
    print(f"  Small patch 0 std: {test_small[0].std():.2e}")
    print(f"  Large patch 0 mean: {test_large[0].mean():.2e}")
    print(f"  Large patch 0 std: {test_large[0].std():.2e}")
    
    print("Existing patches (first few):")
    print(f"  Small patch 0 mean: {existing_small_subset[0].mean():.2e}")
    print(f"  Small patch 0 std: {existing_small_subset[0].std():.2e}")
    print(f"  Large patch 0 mean: {existing_large_subset[0].mean():.2e}")
    print(f"  Large patch 0 std: {existing_large_subset[0].std():.2e}")
    
    print("="*80)

if __name__ == "__main__":
    main()
