#!/usr/bin/env python3
"""
Script to compare test patches with existing concatenated patches for alignment verification.
"""

import numpy as np
import argparse

def compare_patches():
    """Compare test patches with existing patches."""
    
    parser = argparse.ArgumentParser(description="Compare test patches with existing patches")
    parser.add_argument('--test_small', type=str, required=True, 
                       help='Path to test small scale patches file')
    parser.add_argument('--test_large', type=str, required=True,
                       help='Path to test large scale patches file')
    parser.add_argument('--existing_small', type=str, required=True,
                       help='Path to existing small scale patches file')
    parser.add_argument('--existing_large', type=str, required=True,
                       help='Path to existing large scale patches file')
    
    args = parser.parse_args()
    
    print(f"{'='*80}")
    print("PATCH ALIGNMENT COMPARISON")
    print(f"{'='*80}")
    
    # Load test patches
    print("Loading test patches...")
    test_small = np.load(args.test_small)
    test_large = np.load(args.test_large)
    
    print(f"Test small patches shape: {test_small.shape}")
    print(f"Test large patches shape: {test_large.shape}")
    
    # Load existing patches
    print("Loading existing patches...")
    existing_small = np.load(args.existing_small)
    existing_large = np.load(args.existing_large)
    
    print(f"Existing small patches shape: {existing_small.shape}")
    print(f"Existing large patches shape: {existing_large.shape}")
    
    # Compare small scale patches
    print(f"\n{'='*60}")
    print("SMALL SCALE PATCHES COMPARISON")
    print(f"{'='*60}")
    
    num_test_patches = test_small.shape[0]
    print(f"Comparing {num_test_patches} patches...")
    
    # Extract patches from existing data starting at the correct offset
    # Based on previous findings: sim 1 starts at index 12,800
    # So sim 2 starts at 12,800 + 1,280 = 14,080, sim 3 at 15,360, etc.
    patches_per_sim = 1280  # From previous analysis
    sim_1_start_idx = 12800  # From previous findings
    
    # Calculate starting index for the current simulation
    # Based on confirmed pattern: 14,080 patches between each target simulation
    # Sim 1: 12,800, Sim 2: 26,880, Sim 3: 40,960
    test_filename = args.test_small
    if 'sim1' in test_filename:
        start_idx = 12800
    elif 'sim2' in test_filename:
        start_idx = 26880
    elif 'sim3' in test_filename:
        start_idx = 40960
    elif 'sim4' in test_filename:
        start_idx = 40960 + 14 * patches_per_sim  # 54,400
    elif 'sim5' in test_filename:
        start_idx = 40960 + 28 * patches_per_sim  # 67,840
    else:
        print("Warning: Could not determine simulation number from filename, using sim 1 offset")
        start_idx = sim_1_start_idx
    
    print(f"Using starting index: {start_idx} (sim 1 starts at {sim_1_start_idx})")
    
    # Extract the N patches from existing data starting at the correct offset
    existing_small_subset = existing_small[start_idx:start_idx+num_test_patches]
    
    # Check if arrays are identical
    small_identical = np.array_equal(test_small, existing_small_subset)
    small_close = np.allclose(test_small, existing_small_subset, rtol=1e-10, atol=1e-10)
    
    print(f"Small scale patches identical: {small_identical}")
    print(f"Small scale patches close (within tolerance): {small_close}")
    
    if not small_identical:
        # Find differences
        diff_mask = test_small != existing_small_subset
        num_diffs = np.sum(diff_mask)
        total_elements = test_small.size
        print(f"Number of different elements: {num_diffs}/{total_elements} ({100*num_diffs/total_elements:.2f}%)")
        
        if num_diffs < 100:  # Show first few differences
            diff_indices = np.where(diff_mask)
            print("First few differences:")
            for i in range(min(5, len(diff_indices[0]))):
                idx = tuple(diff_indices[j][i] for j in range(len(diff_indices)))
                print(f"  Index {idx}: test={test_small[idx]:.2e}, existing={existing_small_subset[idx]:.2e}")
    
    # Compare large scale patches
    print(f"\n{'='*60}")
    print("LARGE SCALE PATCHES COMPARISON")
    print(f"{'='*60}")
    
    num_test_patches = test_large.shape[0]
    print(f"Comparing {num_test_patches} patches...")
    print(f"Using starting index: {start_idx} (same as small scale)")
    
    # Extract the N patches from existing data starting at the correct offset
    existing_large_subset = existing_large[start_idx:start_idx+num_test_patches]
    
    # Check if arrays are identical
    large_identical = np.array_equal(test_large, existing_large_subset)
    large_close = np.allclose(test_large, existing_large_subset, rtol=1e-10, atol=1e-10)
    
    print(f"Large scale patches identical: {large_identical}")
    print(f"Large scale patches close (within tolerance): {large_close}")
    
    if not large_identical:
        # Find differences
        diff_mask = test_large != existing_large_subset
        num_diffs = np.sum(diff_mask)
        total_elements = test_large.size
        print(f"Number of different elements: {num_diffs}/{total_elements} ({100*num_diffs/total_elements:.2f}%)")
        
        if num_diffs < 100:  # Show first few differences
            diff_indices = np.where(diff_mask)
            print("First few differences:")
            for i in range(min(5, len(diff_indices[0]))):
                idx = tuple(diff_indices[j][i] for j in range(len(diff_indices)))
                print(f"  Index {idx}: test={test_large[idx]:.2e}, existing={existing_large_subset[idx]:.2e}")
    
    # Summary
    print(f"\n{'='*80}")
    print("ALIGNMENT VERIFICATION SUMMARY")
    print(f"{'='*80}")
    
    if small_identical and large_identical:
        print("✅ PERFECT ALIGNMENT: All patches are identical!")
        print("   Your processing pipeline is working correctly.")
    elif small_close and large_close:
        print("✅ EXCELLENT ALIGNMENT: Patches are nearly identical!")
        print("   Minor differences are likely due to numerical precision.")
    else:
        print("❌ ALIGNMENT ISSUES DETECTED!")
        print("   Check your processing parameters and file ordering.")
    
    return small_identical, large_identical

if __name__ == "__main__":
    compare_patches()
