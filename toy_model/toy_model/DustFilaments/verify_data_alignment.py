#!/usr/bin/env python3
"""
Verify that multi-frequency ILC data and UNet training data are aligned.

This script checks if the 220 GHz foreground data from both sources are identical
after accounting for filtering and dataset splitting.
"""

import numpy as np
import sys
import os

# Add paths for utilities
sys.path.append('/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet')
from dustfilaments_utils import organize_numpy_arrays

# Add path for filtering function
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/PartIII-Project"))
from cmb_tools_main import calculate_2d_spectrum

def filter_patch(image, ell_cutoff=200, filter_dir="large_scale", pix_size=3):
    """
    Filter spherical harmonic modes in a patch.
    
    Parameters:
        image (2D array): Input patch (e.g., 128x128)
        ell_cutoff (int): ell cutoff (default: 200)
        filter_dir (str): "large_scale" (keep ell < cutoff) or "small_scale" (keep ell > cutoff)
        pix_size (float): Pixel size in arcminutes (default: 3)
        
    Returns:
        filtered_image (2D array): Filtered image
    """
    N = image.shape[0]  # Assume square patch
    ell_scale_factor = 2.0 * np.pi
    
    # 2D Fourier Transform of the image
    image_fft = np.fft.fft2(image)  # Forward FFT
    image_fft_shifted = np.fft.fftshift(image_fft)  # Shift zero frequency to center
    
    # Create a 2D ell coordinate system
    ones = np.ones(N)
    inds = (np.arange(N) + 0.5 - N / 2.0) / (N - 1.0)
    kX = np.outer(ones, inds) / (pix_size / 60.0 * np.pi / 180.0)
    kY = np.transpose(kX)

    K = np.sqrt(kX**2.0 + kY**2.0)
    ell_grid = K * ell_scale_factor

    # Create filter mask
    if filter_dir in ["high_ell", "small_scale"]:
        filter_mask = (ell_grid > ell_cutoff)  # Keep small scales
    elif filter_dir in ["low_ell", "large_scale"]:
        filter_mask = (ell_grid < ell_cutoff)  # Keep large scales
    else:
        raise ValueError("filter_dir must be 'large_scale' or 'small_scale'")

    # Apply filter
    filtered_fft = image_fft_shifted * filter_mask

    # Inverse Fourier Transform
    filtered_fft = np.fft.ifftshift(filtered_fft)  # Shift back
    filtered_image = np.fft.ifft2(filtered_fft).real  # Convert back to real space

    return np.real(filtered_image)

def organize_multi_freq_arrays_lazy(freq_info_dict, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, 
                                   random_state=42, shuffle=True, n_samples_per_split=1000):
    """
    Create train/valid/test splits with lazy loading - only load the patches we actually need.
    """
    # Ensure ratios sum to 1
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Get frequencies and verify all have same number of patches
    frequencies = sorted(freq_info_dict.keys())
    n_total_samples = None
    patch_shape = None
    
    print(f"Processing frequencies: {frequencies}")
    
    for freq in frequencies:
        shape = freq_info_dict[freq]['shape']
        if n_total_samples is None:
            n_total_samples = shape[0]
            patch_shape = shape[1:]  # (H, W)
        else:
            if shape[0] != n_total_samples:
                raise ValueError(f"Frequency {freq} has {shape[0]} patches, expected {n_total_samples}")
    
    print(f"Total patches per frequency: {n_total_samples}")
    print(f"Patch shape: {patch_shape}")
    
    # Calculate split sizes
    n_train = int(n_total_samples * train_ratio)
    n_val = int(n_total_samples * val_ratio)
    n_test = n_total_samples - n_train - n_val
    
    print(f"Data split: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Create indices for splitting
    indices = np.arange(n_total_samples)
    if shuffle:
        np.random.seed(random_state)
        np.random.shuffle(indices)
    
    # Split indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    # Only load the first n_samples_per_split from each split
    train_indices_subset = train_indices[:n_samples_per_split]
    val_indices_subset = val_indices[:n_samples_per_split]
    test_indices_subset = test_indices[:n_samples_per_split]
    
    print(f"Loading only first {n_samples_per_split} samples from each split")
    
    # Create multi-frequency arrays for each split
    train_data = np.zeros((n_samples_per_split, len(frequencies), *patch_shape), dtype=np.float32)
    val_data = np.zeros((n_samples_per_split, len(frequencies), *patch_shape), dtype=np.float32)
    test_data = np.zeros((n_samples_per_split, len(frequencies), *patch_shape), dtype=np.float32)
    
    # Load and fill the arrays one frequency at a time
    for i, freq in enumerate(frequencies):
        print(f"Loading {freq} GHz data for splits...")
        
        # Load the full frequency data
        freq_patches = np.load(freq_info_dict[freq]['path'])
        
        # Extract needed patches for each split
        train_data[:, i, :, :] = freq_patches[train_indices_subset]
        val_data[:, i, :, :] = freq_patches[val_indices_subset]
        test_data[:, i, :, :] = freq_patches[test_indices_subset]
        
        # Free memory immediately
        del freq_patches
        print(f"  Completed {freq} GHz and freed memory")
    
    # Create the dictionary structure
    data_dict = {
        'train': train_data,
        'valid': val_data,
        'test': test_data
    }
    
    # Create split indices dictionary
    split_indices_dict = {
        'train': train_indices,
        'valid': val_indices,
        'test': test_indices
    }
    
    return data_dict, frequencies, split_indices_dict

def main():
    """Main verification function."""
    
    print("="*80)
    print("DATA ALIGNMENT VERIFICATION")
    print("="*80)
    
    # Parameters
    random_seed = 42
    filter_cutoff = 200
    pix_size = math.ceil(hp.nside2resol(nside,  arcmin=True))
    
    # === STEP 1: Load UNet training data ===
    print("\n" + "="*80)
    print("STEP 1: LOADING UNET TRAINING DATA")
    print("="*80)
    
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    
    print(f"Loading UNet input (small-scale): {input_file}")
    print(f"Loading UNet target (large-scale): {target_file}")
    
    input_patches = np.load(input_file)   # Small-scale 220 GHz foregrounds
    target_patches = np.load(target_file)  # Large-scale 220 GHz foregrounds
    
    print(f"UNet input shape: {input_patches.shape}")
    print(f"UNet target shape: {target_patches.shape}")
    
    # Organize UNet data
    print("\nOrganizing UNet data into train/valid/test splits...")
    unet_image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=random_seed
    )
    
    # === STEP 2: Load multi-frequency ILC data ===
    print("\n" + "="*80)
    print("STEP 2: LOADING MULTI-FREQUENCY ILC DATA")
    print("="*80)
    
    freq_files = {
        95: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq95.npy',
        145: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq145.npy',
        220: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq220.npy',
        270: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy'
    }
    
    # Check files and get shapes
    freq_info = {}
    for freq, file_path in freq_files.items():
        print(f"Checking {freq} GHz: {file_path}")
        if os.path.exists(file_path):
            temp_data = np.load(file_path)
            shape = temp_data.shape
            freq_info[freq] = {'path': file_path, 'shape': shape}
            del temp_data
            print(f"  ✓ {freq} GHz: {shape}")
        else:
            print(f"  WARNING: File not found for {freq} GHz: {file_path}")
    
    # Load multi-frequency data
    print("\nOrganizing multi-frequency data into train/valid/test splits...")
    data_splits, frequencies, split_indices = organize_multi_freq_arrays_lazy(
        freq_info,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_state=random_seed,
        shuffle=True,
        n_samples_per_split=1000
    )
    
    # === STEP 3: Compare the datasets ===
    print("\n" + "="*80)
    print("STEP 3: COMPARING DATASETS")
    print("="*80)
    
    for dataset_name in ['train', 'valid', 'test']:
        print(f"\n{'='*60}")
        print(f"COMPARING {dataset_name.upper()} DATASET")
        print(f"{'='*60}")
        
        # Get UNet data
        unet_target_data = unet_image_dict[dataset_name]['target']
        
        # Convert to numpy if needed and remove channel dimension
        if hasattr(unet_target_data, 'numpy'):
            unet_target_data = unet_target_data.numpy()
        if unet_target_data.ndim == 4 and unet_target_data.shape[1] == 1:
            unet_target_data = unet_target_data.squeeze(1)
        
        print(f"UNet target data shape: {unet_target_data.shape}")
        
        # Get multi-frequency data (220 GHz is index 2)
        ilc_220ghz_data = data_splits[dataset_name][:, 2, :, :]
        print(f"ILC 220 GHz data shape: {ilc_220ghz_data.shape}")
        
        # Compare sample sizes
        n_samples = min(len(unet_target_data), len(ilc_220ghz_data))
        print(f"Comparing first {n_samples} patches...")
        
        # Test 1: Direct comparison (should fail if one is pre-filtered)
        print("\nTest 1: Direct comparison (raw data)")
        print("-" * 40)
        
        max_diff_raw = 0
        mean_diff_raw = 0
        
        for i in range(min(10, n_samples)):
            unet_patch = unet_target_data[i]
            ilc_patch = ilc_220ghz_data[i]
            
            diff = np.abs(unet_patch - ilc_patch)
            max_diff_raw = max(max_diff_raw, diff.max())
            mean_diff_raw += diff.mean()
        
        mean_diff_raw /= min(10, n_samples)
        
        print(f"Max absolute difference (raw): {max_diff_raw:.10f}")
        print(f"Mean absolute difference (raw): {mean_diff_raw:.10f}")
        
        if max_diff_raw < 1e-6:
            print("✓ Data sources are IDENTICAL (raw)")
        else:
            print("✗ Data sources are DIFFERENT (raw)")
        
        # Test 2: Compare after filtering both to large scales
        print("\nTest 2: After filtering both to large scales (ℓ < 200)")
        print("-" * 40)
        
        max_diff_filtered = 0
        mean_diff_filtered = 0
        
        for i in range(min(10, n_samples)):
            unet_patch = unet_target_data[i]
            ilc_patch = ilc_220ghz_data[i]
            
            # Filter both to large scales
            unet_filtered = filter_patch(unet_patch, ell_cutoff=filter_cutoff, 
                                        filter_dir="large_scale", pix_size=pix_size)
            ilc_filtered = filter_patch(ilc_patch, ell_cutoff=filter_cutoff, 
                                       filter_dir="large_scale", pix_size=pix_size)
            
            diff = np.abs(unet_filtered - ilc_filtered)
            max_diff_filtered = max(max_diff_filtered, diff.max())
            mean_diff_filtered += diff.mean()
        
        mean_diff_filtered /= min(10, n_samples)
        
        print(f"Max absolute difference (filtered): {max_diff_filtered:.10f}")
        print(f"Mean absolute difference (filtered): {mean_diff_filtered:.10f}")
        
        if max_diff_filtered < 1e-6:
            print("✓ Data sources are IDENTICAL after filtering")
        else:
            print("✗ Data sources are DIFFERENT after filtering")
        
        # Test 3: Check if UNet target is already filtered version of ILC data
        print("\nTest 3: Is UNet target pre-filtered large-scale version of ILC data?")
        print("-" * 40)
        
        max_diff_hypothesis = 0
        mean_diff_hypothesis = 0
        
        for i in range(min(10, n_samples)):
            unet_patch = unet_target_data[i]  # Already large-scale filtered?
            ilc_patch = ilc_220ghz_data[i]
            
            # Filter ILC to large scales
            ilc_filtered = filter_patch(ilc_patch, ell_cutoff=filter_cutoff, 
                                       filter_dir="large_scale", pix_size=pix_size)
            
            diff = np.abs(unet_patch - ilc_filtered)
            max_diff_hypothesis = max(max_diff_hypothesis, diff.max())
            mean_diff_hypothesis += diff.mean()
        
        mean_diff_hypothesis /= min(10, n_samples)
        
        print(f"Max absolute difference (hypothesis): {max_diff_hypothesis:.10f}")
        print(f"Mean absolute difference (hypothesis): {mean_diff_hypothesis:.10f}")
        
        if max_diff_hypothesis < 1e-6:
            print("✓ HYPOTHESIS CONFIRMED: UNet target is pre-filtered large-scale ILC data")
        else:
            print("✗ HYPOTHESIS REJECTED: UNet target is NOT simply filtered ILC data")
        
        # Summary
        print(f"\n{'='*60}")
        print(f"SUMMARY FOR {dataset_name.upper()} DATASET")
        print(f"{'='*60}")
        
        if max_diff_hypothesis < 1e-6:
            print("✓ UNet target patches are PRE-FILTERED (ℓ < 200) versions of ILC 220 GHz data")
            print("  → axes[1,0] shows pre-filtered data")
            print("  → axes[0,2] needs filtering to match")
        elif max_diff_filtered < 1e-6:
            print("✓ Both datasets are identical after filtering")
            print("  → Filtering should be applied consistently")
        elif max_diff_raw < 1e-6:
            print("✓ Both datasets are identical (raw)")
            print("  → No discrepancy exists")
        else:
            print("✗ DATA SOURCES ARE DIFFERENT!")
            print("  → Investigate data preprocessing pipeline")
            print(f"  → Max difference: {max_diff_hypothesis:.10f}")
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()

