#!/usr/bin/env python3
"""
Script to find where simulation 2's patches are located in the concatenated file.
"""

import numpy as np

# Load the test patches for simulation 2
test_small = np.load('/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/test_sim2_freq220_small_patches.npy')
test_large = np.load('/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/test_sim2_freq220_large_patches.npy')

# Load the existing concatenated patches
existing_small = np.load('/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy')
existing_large = np.load('/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy')

print(f"Test patches shape: {test_small.shape}")
print(f"Existing patches shape: {existing_small.shape}")

# Get statistics for the first patch of simulation 2
test_small_mean = test_small[0].mean()
test_large_mean = test_large[0].mean()

print(f"Simulation 2 test patches - first patch stats:")
print(f"  Small scale mean: {test_small_mean:.2e}")
print(f"  Large scale mean: {test_large_mean:.2e}")

# Search through the concatenated array to find matching patches
print(f"\nSearching for simulation 2 patches in concatenated array...")
print("This may take a few minutes...")

# Search in chunks to be more efficient
chunk_size = 1000
total_patches = existing_small.shape[0]
found_match = False

for start_idx in range(0, total_patches, chunk_size):
    end_idx = min(start_idx + chunk_size, total_patches)
    
    # Check if we have enough patches for a full simulation
    if end_idx - start_idx < test_small.shape[0]:
        continue
    
    # Extract a chunk and check the first patch
    chunk_small = existing_small[start_idx:end_idx]
    chunk_large = existing_large[start_idx:end_idx]
    
    # Check if the first patch in this chunk matches
    chunk_small_mean = chunk_small[0].mean()
    chunk_large_mean = chunk_large[0].mean()
    
    # Check if means are close (within 1% tolerance)
    if (abs(chunk_small_mean - test_small_mean) / abs(test_small_mean) < 0.01 and
        abs(chunk_large_mean - test_large_mean) / abs(test_large_mean) < 0.01):
        
        print(f"Potential match found at index {start_idx}!")
        print(f"  Existing small mean: {chunk_small_mean:.2e}")
        print(f"  Existing large mean: {chunk_large_mean:.2e}")
        
        # Check if we have enough patches to compare the full simulation
        if end_idx - start_idx >= test_small.shape[0]:
            # Compare the full simulation
            existing_small_subset = existing_small[start_idx:start_idx+test_small.shape[0]]
            existing_large_subset = existing_large[start_idx:start_idx+test_large.shape[0]]
            
            # Check if arrays are identical
            small_identical = np.array_equal(test_small, existing_small_subset)
            large_identical = np.array_equal(test_large, existing_large_subset)
            
            if small_identical and large_identical:
                print(f"  ✅ EXACT MATCH FOUND!")
                print(f"  Simulation 2 starts at index: {start_idx}")
                found_match = True
                break
            else:
                print(f"  ❌ Similar but not identical")
    
    # Progress indicator
    if start_idx % 10000 == 0:
        print(f"  Searched {start_idx}/{total_patches} patches...")

if not found_match:
    print("❌ No exact match found for simulation 2")
    print("This suggests the patches were generated differently or the ordering is different")
else:
    print(f"\n🎯 Simulation 2 starts at index {start_idx} in the concatenated file")
