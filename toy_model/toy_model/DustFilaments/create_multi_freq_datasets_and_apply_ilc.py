#!/usr/bin/env python3
"""
Create multi-frequency datasets using the same logic as unet.py, then apply ILC analysis.

This script:
1. Loads 4-frequency patch data (95, 145, 220, 270 GHz)
2. Creates train/valid/test splits using organize_numpy_arrays logic from unet.py
3. Applies ILC to patches from specified dataset split(s)
4. Computes comprehensive metrics and saves outputs

STORAGE OPTIMIZATION: CMB realizations are generated on-the-fly using consistent seeds
instead of being saved/loaded from disk, saving significant storage space while
maintaining reproducibility.

Usage Examples:
    # Process all datasets (default) - Full ILC analysis
    python create_multi_freq_datasets_and_apply_ilc.py
    
    # Process only training dataset
    python create_multi_freq_datasets_and_apply_ilc.py --dataset train
    
    # Process only validation dataset with 10 samples
    python create_multi_freq_datasets_and_apply_ilc.py --dataset valid --n-samples 10
    
    # Process test dataset with custom output directory
    python create_multi_freq_datasets_and_apply_ilc.py --dataset test --output-dir /path/to/output
    
    # Process all datasets with 50 samples each
    python create_multi_freq_datasets_and_apply_ilc.py --dataset all --n-samples 50
    
    # UNet-only evaluation (skip ILC analysis, uses UNet-specific input/target files)
    python create_multi_freq_datasets_and_apply_ilc.py --unet-only --dataset train --n-samples 1
    
    # UNet evaluation for all datasets (faster - only validates UNet data files)
    python create_multi_freq_datasets_and_apply_ilc.py --unet-only --dataset all
    
    # UNet evaluation with scaled CMB (make CMB smaller than foregrounds for harder test)
    python create_multi_freq_datasets_and_apply_ilc.py --unet-only --dataset train --n-samples 1 --cmb-scale 0.005
    
    # UNet vs ILC comparison plot (concise 3x4 visualization)
    python create_multi_freq_datasets_and_apply_ilc.py --unet-ilc-comparison --comparison-dataset train
    
    # UNet vs ILC comparison with custom parameters
    python create_multi_freq_datasets_and_apply_ilc.py --unet-ilc-comparison --comparison-dataset valid
"""

import numpy as np
import os
import sys
import time
import argparse

# Force disable LaTeX at environment level
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = '/tmp'

import matplotlib
matplotlib.use('Agg', force=True)  # Force non-interactive backend
import matplotlib.pyplot as plt

from tqdm import tqdm
import torch

# Add PartIII-project to the Python path for cmb_tools_main
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/PartIII-Project"))

# Additional LaTeX protection before importing cmb_tools_main
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

try:
    from cmb_tools_main import *
except Exception as e:
    print(f"Warning: Error importing cmb_tools_main: {e}")
    print("Continuing without cmb_tools_main - some functions may not work")

# Import enmap and curvedsky for proper CMB generation
sys.path.append('/scratch/gpfs/hshao/projectron/')
import reprojection.reprojector as reprojector
from pixell import enmap, utils, enplot
from pixell import reproject
from reprojection import reprojector
from pixell import utils, curvedsky,enplot

# Import the ILC functions from apply_ilc_to_patches.py
sys.path.append('/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments')
from apply_ilc_to_patches import (
    compute_power_spectrum, 
    load_theory_spectrum,
    apply_ilc_to_single_patch,
    apply_ilc_to_single_patch_with_unet,
    analyze_power_spectra
)

# Add UNet utilities path for model loading
sys.path.append('/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet')
try:
    from dustfilaments_utils import load_model_and_config, organize_numpy_arrays, SimpleDataset
    print("Successfully imported UNet utilities")
except ImportError as e:
    print(f"Warning: Could not import UNet utilities: {e}")
    print("UNet comparison plots will not be available")

# Add architecture path for UNet model
sys.path.append('/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq')
try:
    import architecture
    print("Successfully imported UNet architecture")
except ImportError as e:
    print(f"Warning: Could not import UNet architecture: {e}")

# Comprehensive LaTeX disabling
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'dejavusans',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'sans-serif'],
    'axes.unicode_minus': False,  # Disable unicode minus
    'pdf.fonttype': 42,  # TrueType fonts
    'ps.fonttype': 42    # TrueType fonts
})

# ============================================================================
# GLOBAL ANALYSIS PARAMETERS
# ============================================================================
# These parameters are used consistently across all analysis functions
import healpy as hp
import math

# Pixel resolution (consistent with UNet target patch generation)
NSIDE = 1024
PIX_SIZE = int(hp.nside2resol(NSIDE, arcmin=True))  # arcminutes

# Filtering and spectral analysis parameters
FILTER_CUTOFF = 200  # ell cutoff for large-scale filtering
DELTA_ELL = 50       # Bin width for power spectra
ELL_CUTOFF_LARGE = 200   # Max ell for large-scale analysis
ELL_CUTOFF_FULL = 2000   # Max ell for full power spectrum analysis
PATCH_SIZE = 128     # Patch size in pixels

print(f"Global analysis parameters initialized:")
print(f"  NSIDE: {NSIDE}")
print(f"  PIX_SIZE: {PIX_SIZE} arcminutes")
print(f"  FILTER_CUTOFF: {FILTER_CUTOFF}")
print(f"  DELTA_ELL: {DELTA_ELL}")
print(f"  PATCH_SIZE: {PATCH_SIZE}")
# ============================================================================

def filter_patch(image, ell_cutoff=None, filter_dir="large_scale", pix_size=None):
    """
    Filter spherical harmonic modes in a patch.
    
    Parameters:
        image (2D array): Input patch (e.g., 128x128)
        ell_cutoff (int): ell cutoff (default: uses FILTER_CUTOFF global)
        filter_dir (str): "large_scale" (keep ell < cutoff) or "small_scale" (keep ell > cutoff)
        pix_size (float): Pixel size in arcminutes (default: uses PIX_SIZE global)
        
    Returns:
        filtered_image (2D array): Filtered image
    """
    # Use global parameters if not specified
    if ell_cutoff is None:
        ell_cutoff = FILTER_CUTOFF
    if pix_size is None:
        pix_size = PIX_SIZE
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

def generate_cmb_realization_on_the_fly(patch_idx, patch_size=128, random_seed=42, power_spectrum_file=None):
    """
    Generate a single CMB realization on-the-fly for a specific patch index using proper CMB power spectrum.
    
    Args:
        patch_idx: Index of the patch (used to set unique seed)
        patch_size: Size of each patch (default: 128x128)
        random_seed: Base random seed for reproducibility (default: 42)
        power_spectrum_file: Path to CMB power spectrum file (optional)
        
    Returns:
        np.array: Single CMB realization of shape (patch_size, patch_size)
    """
    # Use patch index to create unique but reproducible seed for each patch
    unique_seed = random_seed + patch_idx
    
    # Define box parameters for the patch
    nside=1024
    res_arcmin = int(hp.nside2resol(nside, arcmin=True))
    width_degrees = res_arcmin/60 * patch_size/2
    box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
    shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')
    
    # Load theory power spectrum if provided, otherwise use default
    if power_spectrum_file and os.path.exists(power_spectrum_file):
        # Load from file
        ell, DlTT, DlEE, DlBB, DlTE = np.loadtxt(power_spectrum_file, usecols=(0,1,2,3,4), unpack=True)
        lmax = 2000  # Limit to reasonable ell range
        ell = ell[:lmax+1]
        DlBB = DlBB[:lmax+1]
        cl_scaling = ell * (ell + 1) / (2 * np.pi)
        cl_bb = DlBB / cl_scaling
        cl_bb[0] = 0.0  # Set monopole to 0
        theory_cl = cl_bb
    else:
        # Use simple power law as fallback
        lmax = 2000
        ell = np.arange(lmax + 1)
        theory_cl = 1.0 / (ell + 1)**2
        theory_cl[0] = 0.0
    
    # Generate CMB map using curvedsky.rand_map with proper seed
    np.random.seed(unique_seed)
    cmb_patch = curvedsky.rand_map(shape, wcs, theory_cl)
    
    # Scale by 0.0001 as requested
    #cmb_patch = cmb_patch * 0.0001
    
    return cmb_patch

def generate_cmb_realizations_batch(patch_indices, patch_size=128, random_seed=42, power_spectrum_file=None):
    """
    Generate CMB realizations for a batch of patch indices on-the-fly.
    
    Args:
        patch_indices: Array of patch indices to generate CMB for
        patch_size: Size of each patch (default: 128x128)
        random_seed: Base random seed for reproducibility (default: 42)
        power_spectrum_file: Path to CMB power spectrum file (optional)
        
    Returns:
        np.array: Array of shape (len(patch_indices), patch_size, patch_size) with CMB realizations
    """
    print(f"Generating {len(patch_indices)} CMB realizations on-the-fly...")
    
    cmb_realizations = []
    
    for i, patch_idx in enumerate(tqdm(patch_indices, desc="Generating CMB realizations")):
        cmb_patch = generate_cmb_realization_on_the_fly(patch_idx, patch_size, random_seed, power_spectrum_file)
        cmb_realizations.append(cmb_patch)
    
    cmb_realizations = np.array(cmb_realizations)
    print(f"Generated CMB realizations shape: {cmb_realizations.shape}")
    print(f"CMB temperature range: {cmb_realizations.min():.2f} to {cmb_realizations.max():.2f} μK")
    
    return cmb_realizations



def organize_multi_freq_arrays_lazy(freq_info_dict, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, 
                                   random_state=42, shuffle=True, n_samples_per_split=10000):
    """
    Create train/valid/test splits with lazy loading - only load the patches we actually need.
    
    Args:
        freq_info_dict (dict): Dictionary mapping frequency to {'path': file_path, 'shape': shape}
        train_ratio (float): Proportion of data for training (default: 0.8)
        val_ratio (float): Proportion of data for validation (default: 0.1)
        test_ratio (float): Proportion of data for testing (default: 0.1)
        random_state (int): Random seed for reproducibility (default: 42)
        shuffle (bool): Whether to shuffle the data before splitting (default: True)
        n_samples_per_split (int): Number of samples to actually load per split (default: 10000)
                                   Set to -1 to load all available patches for each split
    
    Returns:
        tuple: (data_dict, frequencies, split_indices_dict) where:
            data_dict: Dictionary with structure:
                {
                    'train': array of shape (n_samples_per_split, n_freq, H, W),
                    'valid': array of shape (n_samples_per_split, n_freq, H, W),
                    'test': array of shape (n_samples_per_split, n_freq, H, W)
                }
            frequencies: List of frequencies
            split_indices_dict: Dictionary with full split indices for statistics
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
    
    # Calculate split sizes (exact same logic as unet.py)
    n_train = int(n_total_samples * train_ratio)
    n_val = int(n_total_samples * val_ratio)
    n_test = n_total_samples - n_train - n_val  # Remaining samples go to test
    
    print(f"Data split: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Create indices for splitting (exact same logic as unet.py)
    indices = np.arange(n_total_samples)
    if shuffle:
        np.random.seed(random_state)
        np.random.shuffle(indices)
    
    # Split indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    # Determine how many samples to load from each split
    # If n_samples_per_split is -1, load all available patches for each split
    if n_samples_per_split == -1:
        train_indices_subset = train_indices
        val_indices_subset = val_indices
        test_indices_subset = test_indices
        print(f"Loading ALL patches from each split (Train={len(train_indices)}, Val={len(val_indices)}, Test={len(test_indices)})")
    else:
        train_indices_subset = train_indices[:n_samples_per_split]
        val_indices_subset = val_indices[:n_samples_per_split]
        test_indices_subset = test_indices[:n_samples_per_split]
        print(f"Loading only first {n_samples_per_split} samples from each split to save memory")
    
    # Create multi-frequency arrays for each split using actual subset sizes
    train_data = np.zeros((len(train_indices_subset), len(frequencies), *patch_shape), dtype=np.float32)
    val_data = np.zeros((len(val_indices_subset), len(frequencies), *patch_shape), dtype=np.float32)
    test_data = np.zeros((len(test_indices_subset), len(frequencies), *patch_shape), dtype=np.float32)
    
    # Load and fill the arrays one frequency at a time to manage memory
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
    
    # Create split indices dictionary for statistics
    split_indices_dict = {
        'train': train_indices,
        'valid': val_indices,
        'test': test_indices
    }
    
    print(f"Created multi-frequency datasets:")
    print(f"  Train: {train_data.shape} (n_samples, n_freq, H, W)")
    print(f"  Valid: {val_data.shape} (n_samples, n_freq, H, W)")
    print(f"  Test: {test_data.shape} (n_samples, n_freq, H, W)")
    
    return data_dict, frequencies, split_indices_dict

def organize_multi_freq_arrays(freq_data_dict, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, 
                              random_state=42, shuffle=True):
    """
    Organize multi-frequency data into train/valid/test splits using exact same logic as unet.py.
    
    Args:
        freq_data_dict (dict): Dictionary mapping frequency to patch arrays
        train_ratio (float): Proportion of data for training (default: 0.8)
        val_ratio (float): Proportion of data for validation (default: 0.1)
        test_ratio (float): Proportion of data for testing (default: 0.1)
        random_state (int): Random seed for reproducibility (default: 42)
        shuffle (bool): Whether to shuffle the data before splitting (default: True)
    
    Returns:
        dict: Dictionary with structure:
            {
                'train': array of shape (N_train, n_freq, H, W),
                'valid': array of shape (N_valid, n_freq, H, W),
                'test': array of shape (N_test, n_freq, H, W)
            }
    """
    # Ensure ratios sum to 1
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Get frequencies and verify all have same number of patches
    frequencies = sorted(freq_data_dict.keys())
    n_samples = None
    
    print(f"Processing frequencies: {frequencies}")
    
    for freq in frequencies:
        patches = freq_data_dict[freq]
        if n_samples is None:
            n_samples = len(patches)
            patch_shape = patches.shape[1:]  # (H, W)
        else:
            if len(patches) != n_samples:
                raise ValueError(f"Frequency {freq} has {len(patches)} patches, expected {n_samples}")
    
    print(f"Total patches per frequency: {n_samples}")
    print(f"Patch shape: {patch_shape}")
    
    # Calculate split sizes (exact same logic as unet.py)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val  # Remaining samples go to test
    
    print(f"Data split: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Create indices for splitting (exact same logic as unet.py)
    indices = np.arange(n_samples)
    if shuffle:
        np.random.seed(random_state)
        np.random.shuffle(indices)
    
    # Split indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    # Create multi-frequency arrays for each split
    # Shape: (n_samples_split, n_freq, H, W)
    train_data = np.zeros((n_train, len(frequencies), *patch_shape), dtype=np.float32)
    val_data = np.zeros((n_val, len(frequencies), *patch_shape), dtype=np.float32)
    test_data = np.zeros((n_test, len(frequencies), *patch_shape), dtype=np.float32)
    
    # Fill the arrays
    for i, freq in enumerate(frequencies):
        freq_patches = freq_data_dict[freq]
        
        train_data[:, i, :, :] = freq_patches[train_indices]
        val_data[:, i, :, :] = freq_patches[val_indices]
        test_data[:, i, :, :] = freq_patches[test_indices]
    
    # Create the dictionary structure
    data_dict = {
        'train': train_data,
        'valid': val_data,
        'test': test_data
    }
    
    print(f"Created multi-frequency datasets:")
    print(f"  Train: {train_data.shape} (n_samples, n_freq, H, W)")
    print(f"  Valid: {val_data.shape} (n_samples, n_freq, H, W)")
    print(f"  Test: {test_data.shape} (n_samples, n_freq, H, W)")
    
    return data_dict, frequencies

def apply_ilc_to_dataset_samples(dataset, cmb_realizations, frequencies, n_samples=20, dataset_name=""):
    """
    Apply ILC to first n_samples from a dataset split using different CMB realizations for each patch.
    
    Args:
        dataset (np.array): Shape (N, n_freq, H, W)
        cmb_realizations (np.array): Shape (N, H, W) - different CMB realization for each patch
        frequencies (list): List of frequencies
        n_samples (int): Number of samples to process
        dataset_name (str): Name for logging
    
    Returns:
        tuple: (ilc_cmb_patches, ilc_foreground_patches, ilc_weights)
    """
    print(f"\n{'='*60}")
    print(f"APPLYING ILC TO {dataset_name.upper()} DATASET")
    print(f"{'='*60}")
    
    n_samples = min(n_samples, len(dataset))
    n_freq = len(frequencies)
    h, w = cmb_realizations[0].shape
    
    print(f"Processing {n_samples} samples from {dataset_name} dataset")
    print(f"Using {len(cmb_realizations)} different CMB realizations")
    print(f"Frequencies: {frequencies}")
    
    # Initialize output arrays
    ilc_cmb_patches = np.zeros((n_samples, h, w), dtype=np.float32)
    ilc_foreground_patches = np.zeros((n_samples, n_freq, h, w), dtype=np.float32)
    ilc_weights = np.zeros((n_samples, n_freq), dtype=np.float32)
    
    # Process each sample
    start_time = time.time()
    for i in tqdm(range(n_samples), desc=f"Applying ILC to {dataset_name}"):
        # Get multi-frequency patch for this sample: shape (n_freq, H, W)
        freq_patch_data = dataset[i]  # Shape: (n_freq, H, W)
        
        # Get the corresponding CMB realization for this patch
        cmb_patch = cmb_realizations[i]  # Shape: (H, W)
        
        # Apply ILC to this patch
        ilc_cmb, ilc_fg, weights = apply_ilc_to_single_patch(freq_patch_data, cmb_patch)
        
        # Store results
        ilc_cmb_patches[i] = ilc_cmb
        ilc_foreground_patches[i] = ilc_fg
        ilc_weights[i] = weights
    
    total_time = time.time() - start_time
    print(f"ILC processing completed in {total_time:.2f} seconds")
    print(f"Average time per patch: {total_time/n_samples:.3f} seconds")
    
    # Print summary statistics
    print(f"\n{dataset_name.capitalize()} ILC Results Summary:")
    print(f"  CMB patches shape: {ilc_cmb_patches.shape}")
    print(f"  Foreground patches shape: {ilc_foreground_patches.shape}")
    print(f"  Weights shape: {ilc_weights.shape}")
    
    # Print weight statistics
    print(f"\nILC Weight Statistics for {dataset_name}:")
    for i, freq in enumerate(frequencies):
        weights_freq = ilc_weights[:, i]
        print(f"  {freq} GHz: mean={weights_freq.mean():.4f}, std={weights_freq.std():.4f}, range=[{weights_freq.min():.4f}, {weights_freq.max():.4f}]")
    
    return ilc_cmb_patches, ilc_foreground_patches, ilc_weights

def compute_comprehensive_metrics(ilc_cmb_patches, ilc_foreground_patches, freq_patches_dict, 
                                 cmb_realizations, frequencies, dataset_name, output_dir, 
                                 freq_info=None, split_indices=None, all_cmb_realizations=None):
    """
    Compute comprehensive ILC metrics for a dataset split.
    
    Args:
        ilc_cmb_patches (np.array): ILC reconstructed CMB patches
        ilc_foreground_patches (np.array): ILC reconstructed foreground patches  
        freq_patches_dict (dict): Original frequency patches for this dataset
        cmb_realizations (np.array): Array of different CMB realizations for each patch
        frequencies (list): List of frequencies
        dataset_name (str): Name of dataset split
        output_dir (str): Output directory
        freq_info (dict): Frequency file information for loading additional patches
        split_indices (array): Dataset split indices for loading additional patches
        all_cmb_realizations (np.array): Full set of CMB realizations for cross-patch correlations
    
    Returns:
        dict: Dictionary containing all computed metrics
    """
    print(f"\n{'='*60}")
    print(f"COMPUTING METRICS FOR {dataset_name.upper()} DATASET")
    print(f"{'='*60}")
    
    n_samples = len(ilc_cmb_patches)
    
    # Compute MSE, MAE, correlation, etc.
    mse_values = []
    mae_values = []
    relative_mse_values = []
    spatial_correlation_values = []
    cross_power_spectra = []
    
    # Parameters for power spectrum calculation (using globals)
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_FULL
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    
    print(f"Computing metrics for {n_samples} patches...")
    
    for patch_idx in tqdm(range(n_samples), desc=f"Computing metrics"):
        # Get ILC reconstructed CMB and corresponding primary CMB realization
        ilc_cmb_patch = ilc_cmb_patches[patch_idx]
        primary_cmb_patch = cmb_realizations[patch_idx]  # Use specific CMB realization for this patch
        
        # Compute MSE (Mean Square Error)
        mse = np.mean((ilc_cmb_patch - primary_cmb_patch)**2)
        mse_values.append(mse)
        
        # Compute MAE (Mean Absolute Error)
        mae = np.mean(np.abs(ilc_cmb_patch - primary_cmb_patch))
        mae_values.append(mae)
        
        # Compute relative MSE (normalized by primary CMB variance)
        primary_var = np.var(primary_cmb_patch)
        relative_mse = mse / primary_var if primary_var > 0 else np.inf
        relative_mse_values.append(relative_mse)
        
        # Compute spatial Pearson correlation coefficient
        ilc_flat = ilc_cmb_patch.flatten()
        primary_flat = primary_cmb_patch.flatten()
        
        correlation_matrix = np.corrcoef(ilc_flat, primary_flat)
        spatial_corr = correlation_matrix[0, 1]
        
        if np.isnan(spatial_corr):
            spatial_corr = 0.0
            print(f"Warning: NaN correlation for {dataset_name} patch {patch_idx}, setting to 0.0")
        
        spatial_correlation_values.append(spatial_corr)
        
        # Compute cross power spectrum between ILC reconstruction and primary CMB
        try:
            ell_array, cl_ilc_x_primary = calculate_2d_spectrum(
                ilc_cmb_patch, primary_cmb_patch,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            cross_power_spectra.append(cl_ilc_x_primary)
        except Exception as e:
            print(f"Warning: Error computing cross power spectrum for {dataset_name} patch {patch_idx}: {e}")
            ell_array = np.arange(0, ell_cutoff, delta_ell)
            cross_power_spectra.append(np.zeros_like(ell_array))
    
    # Convert to arrays and compute statistics
    mse_values = np.array(mse_values)
    mae_values = np.array(mae_values)
    relative_mse_values = np.array(relative_mse_values)
    spatial_correlation_values = np.array(spatial_correlation_values)
    cross_power_spectra = np.array(cross_power_spectra)
    
    # Compute cross power spectrum statistics
    mean_cross_spectrum = np.mean(cross_power_spectra, axis=0)
    std_cross_spectrum = np.std(cross_power_spectra, axis=0)
    mean_cross_spectrum_value = np.mean(mean_cross_spectrum)
    
    # Print results
    print(f"\n{dataset_name.capitalize()} Metrics Results:")
    print(f"  Number of patches analyzed: {n_samples}")
    print(f"  Mean MSE: {np.mean(mse_values):.2e} ± {np.std(mse_values):.2e}")
    print(f"  Mean MAE: {np.mean(mae_values):.2e} ± {np.std(mae_values):.2e}")
    print(f"  Mean relative MSE: {np.mean(relative_mse_values):.4f} ± {np.std(relative_mse_values):.4f}")
    print(f"  Mean spatial correlation: {np.mean(spatial_correlation_values):.4f} ± {np.std(spatial_correlation_values):.4f}")
    print(f"  Mean cross power spectrum: {mean_cross_spectrum_value:.4f}")
    print(f"  Patches with correlation > 0.9: {np.sum(spatial_correlation_values > 0.9)}/{n_samples} ({100*np.sum(spatial_correlation_values > 0.9)/n_samples:.1f}%)")
    print(f"  Patches with correlation > 0.95: {np.sum(spatial_correlation_values > 0.95)}/{n_samples} ({100*np.sum(spatial_correlation_values > 0.95)/n_samples:.1f}%)")
    
    # Save metrics to file
    metrics_file = os.path.join(output_dir, f'ilc_metrics_{dataset_name}.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"ILC Metrics for {dataset_name.capitalize()} Dataset\n")
        f.write("="*60 + "\n\n")
        f.write(f"Number of patches analyzed: {n_samples}\n")
        f.write(f"Mean MSE: {np.mean(mse_values):.2e} ± {np.std(mse_values):.2e}\n")
        f.write(f"Median MSE: {np.median(mse_values):.2e}\n")
        f.write(f"MSE range: [{np.min(mse_values):.2e}, {np.max(mse_values):.2e}]\n\n")
        f.write(f"Mean MAE: {np.mean(mae_values):.2e} ± {np.std(mae_values):.2e}\n")
        f.write(f"Median MAE: {np.median(mae_values):.2e}\n")
        f.write(f"MAE range: [{np.min(mae_values):.2e}, {np.max(mae_values):.2e}]\n\n")
        f.write(f"Mean relative MSE: {np.mean(relative_mse_values):.4f} ± {np.std(relative_mse_values):.4f}\n")
        f.write(f"Median relative MSE: {np.median(relative_mse_values):.4f}\n")
        f.write(f"Relative MSE range: [{np.min(relative_mse_values):.4f}, {np.max(relative_mse_values):.4f}]\n\n")
        f.write(f"Mean spatial correlation: {np.mean(spatial_correlation_values):.4f} ± {np.std(spatial_correlation_values):.4f}\n")
        f.write(f"Median spatial correlation: {np.median(spatial_correlation_values):.4f}\n")
        f.write(f"Spatial correlation range: [{np.min(spatial_correlation_values):.4f}, {np.max(spatial_correlation_values):.4f}]\n")
        f.write(f"Patches with correlation > 0.9: {np.sum(spatial_correlation_values > 0.9)}/{n_samples} ({100*np.sum(spatial_correlation_values > 0.9)/n_samples:.1f}%)\n")
        f.write(f"Patches with correlation > 0.95: {np.sum(spatial_correlation_values > 0.95)}/{n_samples} ({100*np.sum(spatial_correlation_values > 0.95)/n_samples:.1f}%)\n\n")
        f.write(f"Mean cross power spectrum: {mean_cross_spectrum_value:.4f}\n")
        f.write(f"Cross power spectrum range: [{np.min(mean_cross_spectrum):.4f}, {np.max(mean_cross_spectrum):.4f}]\n")
    
    print(f"Metrics saved to: {metrics_file}")
    
    # Create comprehensive plots
    create_metric_plots(mse_values, mae_values, relative_mse_values, spatial_correlation_values,
                       mean_cross_spectrum, std_cross_spectrum, ell_array, dataset_name, output_dir,
                       ilc_cmb_patches, cmb_realizations)
    
    # Create detailed per-patch analysis plots
    create_per_patch_analysis_plots(ilc_cmb_patches, ilc_foreground_patches, freq_patches_dict, 
                                   cmb_realizations, frequencies, spatial_correlation_values, mse_values,
                                   dataset_name, output_dir)
    
    # Create power spectrum comparison for first patch
    create_power_spectrum_comparison(freq_patches_dict, cmb_realizations[0], frequencies, dataset_name, output_dir)
    
    # Create focused CMB analysis plots for each patch
    create_focused_cmb_plots(ilc_cmb_patches, freq_patches_dict, cmb_realizations, frequencies, 
                            spatial_correlation_values, mse_values, dataset_name, output_dir,
                            freq_info=freq_info, split_indices=split_indices, all_cmb_realizations=all_cmb_realizations)
    
    # Create UNet evaluation plots
    create_unet_evaluation_plots(cmb_realizations, frequencies, dataset_name, output_dir, 
                                n_samples=n_samples, all_cmb_realizations=all_cmb_realizations)
    
    # Return all computed metrics
    metrics = {
        'mse_values': mse_values,
        'mae_values': mae_values,
        'relative_mse_values': relative_mse_values,
        'spatial_correlation_values': spatial_correlation_values,
        'cross_power_spectra': cross_power_spectra,
        'mean_cross_spectrum': mean_cross_spectrum,
        'std_cross_spectrum': std_cross_spectrum,
        'ell_array': ell_array
    }
    
    return metrics

def create_per_patch_analysis_plots(ilc_cmb_patches, ilc_foreground_patches, freq_patches_dict,
                                   cmb_realizations, frequencies, spatial_correlation_values, mse_values,
                                   dataset_name, output_dir):
    """
    Create detailed 2x4 analysis plots for each patch.
    
    Args:
        ilc_cmb_patches: ILC reconstructed CMB patches
        ilc_foreground_patches: ILC foreground patches  
        freq_patches_dict: Original frequency patches for this dataset
        cmb_patch: Primary CMB patch
        frequencies: List of frequencies
        spatial_correlation_values: Correlation values for each patch
        mse_values: MSE values for each patch
        dataset_name: Name of dataset split
        output_dir: Output directory
    """
    
    print(f"\nCreating per-patch analysis plots for {dataset_name} dataset...")
    
    # Create subfolder for this dataset
    patch_plots_dir = os.path.join(output_dir, f'per_patch_plots_{dataset_name}')
    os.makedirs(patch_plots_dir, exist_ok=True)
    
    n_patches = len(ilc_cmb_patches)
    
    # Power spectrum parameters (using globals)
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_FULL
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    
    for patch_idx in tqdm(range(n_patches), desc=f"Creating plots for {dataset_name}"):
        # Get data for this patch
        ilc_cmb_patch = ilc_cmb_patches[patch_idx]
        primary_cmb_patch = cmb_realizations[patch_idx]  # Use specific CMB realization for this patch
        spatial_corr = spatial_correlation_values[patch_idx]
        mse = mse_values[patch_idx]
        
        # Apply large-scale filtering (ell < 200) to both CMB maps
        filter_cutoff = 200
        ilc_cmb_large_scale = filter_patch(ilc_cmb_patch, ell_cutoff=filter_cutoff, 
                                          filter_dir="large_scale", pix_size=pix_size)
        primary_cmb_large_scale = filter_patch(primary_cmb_patch, ell_cutoff=filter_cutoff, 
                                              filter_dir="large_scale", pix_size=pix_size)
        
        # Recompute spatial correlation for large-scale filtered maps
        ilc_large_flat = ilc_cmb_large_scale.flatten()
        primary_large_flat = primary_cmb_large_scale.flatten()
        
        correlation_matrix = np.corrcoef(ilc_large_flat, primary_large_flat)
        spatial_corr_large_scale = correlation_matrix[0, 1]
        
        if np.isnan(spatial_corr_large_scale):
            spatial_corr_large_scale = 0.0
            print(f"Warning: NaN correlation for {dataset_name} patch {patch_idx} large-scale, setting to 0.0")
        
        # Recompute MSE for large-scale filtered maps
        mse_large_scale = np.mean((ilc_cmb_large_scale - primary_cmb_large_scale)**2)
        
        # Get pure foreground maps (without CMB) and frequency maps with CMB added
        pure_foreground_maps = []
        freq_maps_with_cmb = []
        for i, freq in enumerate(frequencies):
            pure_foreground = freq_patches_dict[freq][patch_idx]  # Pure foreground
            freq_map_with_cmb = pure_foreground + primary_cmb_patch  # Foreground + CMB
            pure_foreground_maps.append(pure_foreground)
            freq_maps_with_cmb.append(freq_map_with_cmb)
        
        # Calculate residuals (ILC foreground)
        ilc_residuals = ilc_cmb_patch - primary_cmb_patch
        
        # Create 2x4 plot
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle(f'{dataset_name.capitalize()} Patch {patch_idx}: Large-Scale Corr={spatial_corr_large_scale:.4f}, MSE={mse_large_scale:.2e}', 
                     fontsize=16)
        
        # Row 1: 4 pure foreground maps (without CMB)
        for i, (freq, pure_fg) in enumerate(zip(frequencies, pure_foreground_maps)):
            ax = axes[0, i]
            im = ax.imshow(pure_fg, cmap='RdYlBu_r', aspect='auto')
            ax.set_title(f'{freq} GHz Foreground')
            ax.set_xlabel('X pixels')
            ax.set_ylabel('Y pixels')
            plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Row 2, Col 1: Primary CMB (Large Scale, ell < 200)
        ax = axes[1, 0]
        im = ax.imshow(primary_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
        ax.set_title(f'Primary CMB\n(Large Scale, ℓ < {filter_cutoff})')
        ax.set_xlabel('X pixels')
        ax.set_ylabel('Y pixels')
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Row 2, Col 2: ILC Reconstruction (Large Scale, ℓ < 200)
        ax = axes[1, 1]
        im = ax.imshow(ilc_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
        ax.set_title(f'ILC Reconstruction\n(Large Scale, ℓ < {filter_cutoff})\nCorr={spatial_corr_large_scale:.4f}')
        ax.set_xlabel('X pixels')
        ax.set_ylabel('Y pixels')
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Row 2, Col 3: ILC Residuals (Foregrounds)
        ax = axes[1, 2]
        im = ax.imshow(ilc_residuals, cmap='RdYlBu_r', aspect='auto')
        ax.set_title('ILC Residuals\n(ILC - Primary)')
        ax.set_xlabel('X pixels')
        ax.set_ylabel('Y pixels')
        plt.colorbar(im, ax=ax, label='Residual (μK)', shrink=0.8)
        
        # Row 2, Col 4: Power Spectra
        ax = axes[1, 3]
        
        try:
            # Large-scale power spectrum cutoff for display
            power_ell_max = 200  # Only show ell < 200
            
            # Primary CMB large-scale power spectrum
            ell_array, cl_primary = calculate_2d_spectrum(
                primary_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=power_ell_max,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            # Apply ell*(ell+1)/(2pi) normalization
            dl_primary = cl_primary * ell_array * (ell_array + 1) / (2 * np.pi)
            ax.loglog(ell_array, dl_primary, 'k-', linewidth=2, label='Primary CMB (Large Scale)', alpha=0.8)
            
            # ILC large-scale power spectrum
            ell_array, cl_ilc = calculate_2d_spectrum(
                ilc_cmb_large_scale, ilc_cmb_large_scale,
                delta_ell=delta_ell, ell_max=power_ell_max,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            # Apply ell*(ell+1)/(2pi) normalization
            dl_ilc = cl_ilc * ell_array * (ell_array + 1) / (2 * np.pi)
            ax.loglog(ell_array, dl_ilc, 'b-', linewidth=2, label='ILC Reconstruction (Large Scale)', alpha=0.8)
            
            # Cross spectrum (ILC × Primary, large scale)
            ell_array, cl_cross = calculate_2d_spectrum(
                ilc_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=power_ell_max,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            # Apply ell*(ell+1)/(2pi) normalization
            dl_cross = cl_cross * ell_array * (ell_array + 1) / (2 * np.pi)
            ax.loglog(ell_array, dl_cross, 'r--', linewidth=2, label='ILC × Primary (Large Scale)', alpha=0.8)
            
            ax.set_xlabel('ℓ (Multipole)')
            ax.set_ylabel('Dℓ = ℓ(ℓ+1)Cℓ/(2π) [μK²]')
            ax.set_title(f'Large-Scale Power Spectra\n(ℓ < {power_ell_max})')
            ax.legend(fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(10, power_ell_max)  # Focus on large scales
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Power spectrum\ncalculation failed:\n{str(e)}', 
                   transform=ax.transAxes, ha='center', va='center')
            ax.set_title('Power Spectra (Error)')
        
        plt.tight_layout()
        
        # Save with large-scale correlation in filename
        plot_filename = f'{dataset_name}_patch_{patch_idx:03d}_large_scale_corr_{spatial_corr_large_scale:.4f}.png'
        plot_path = os.path.join(patch_plots_dir, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Created {n_patches} per-patch plots in: {patch_plots_dir}")

def load_additional_patches_for_statistics(freq_info, split_indices, cmb_patch, frequencies, max_patches=5000):
    """
    Load additional patches from the full dataset for computing cross-patch correlation statistics.
    Following visualize_dustfilaments_filtered.py approach: correlate reconstruction with OTHER target patches.
    
    Args:
        freq_info: Dictionary with frequency file information
        split_indices: Indices for this dataset split 
        cmb_patch: Primary CMB patch (this is the SAME CMB patch for all samples)
        frequencies: List of frequencies
        max_patches: Maximum number of patches to load for statistics
        
    Returns:
        dict: Additional patch data for statistics
    """
    n_total_stats = min(max_patches, len(split_indices))
    stats_indices = split_indices[:n_total_stats]
    
    print(f"Loading {n_total_stats} patches for cross-patch correlation statistics...")
    
    # Load frequency data for statistics
    stats_freq_data = {}
    for freq in frequencies:
        freq_data = np.load(freq_info[freq]['path'])
        stats_freq_data[freq] = freq_data[stats_indices]
        del freq_data  # Free memory
    
    # Apply ILC to statistics patches to get all reconstructions
    stats_ilc_cmb = []
    
    # Use global parameters
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_LARGE
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    filter_cutoff = FILTER_CUTOFF
    
    print("Computing ILC reconstructions for statistics patches...")
    for i in tqdm(range(n_total_stats), desc="ILC reconstructions"):
        # Get multi-frequency data for this patch
        patch_data = np.array([stats_freq_data[freq][i] for freq in frequencies])
        
        # Apply ILC
        ilc_cmb_patch, _, _ = apply_ilc_to_single_patch(patch_data, cmb_patch)
        
        # Apply large-scale filtering
        ilc_cmb_large_scale = filter_patch(ilc_cmb_patch, ell_cutoff=filter_cutoff, 
                                          filter_dir="large_scale", pix_size=pix_size)
        
        stats_ilc_cmb.append(ilc_cmb_large_scale)
    
    # Pre-compute filtered primary CMB (same for all)
    primary_cmb_large_scale = filter_patch(cmb_patch, ell_cutoff=filter_cutoff, 
                                          filter_dir="large_scale", pix_size=pix_size)
    
    return {
        'ilc_cmb_patches': stats_ilc_cmb,
        'primary_cmb_large_scale': primary_cmb_large_scale,
        'n_patches': n_total_stats
    }

def create_focused_cmb_plots(ilc_cmb_patches, freq_patches_dict, cmb_realizations, frequencies, 
                            spatial_correlation_values, mse_values, dataset_name, output_dir,
                            freq_info=None, split_indices=None, all_cmb_realizations=None):
    """
    Create focused 4-column plots for each patch showing:
    Col 1: Primary CMB (Large Scale)
    Col 2: ILC Reconstruction (Large Scale) 
    Col 3: Harmonic Space Cross-Correlation
    Col 4: Spatial Correlation Histogram
    
    Args:
        ilc_cmb_patches: ILC reconstructed CMB patches
        freq_patches_dict: Original frequency patches for this dataset
        cmb_patch: Primary CMB patch
        frequencies: List of frequencies
        spatial_correlation_values: Correlation values for each patch
        mse_values: MSE values for each patch
        dataset_name: Name of dataset split
        output_dir: Output directory
        freq_info: Frequency file information for loading additional patches
        split_indices: Dataset split indices for loading additional patches
    """
    
    print(f"\nCreating focused CMB analysis plots for {dataset_name} dataset...")
    
    # Create subfolder for focused plots
    focused_plots_dir = os.path.join(output_dir, f'focused_cmb_plots_{dataset_name}')
    os.makedirs(focused_plots_dir, exist_ok=True)
    
    n_patches = len(ilc_cmb_patches)
    
    # Power spectrum parameters (using globals)
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_LARGE
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    
    # Load additional patches for statistics computation if freq_info and split_indices are provided
    statistics_data = None
    if freq_info is not None and split_indices is not None:
        statistics_data = load_additional_patches_for_statistics(
            freq_info, split_indices, cmb_realizations[0], frequencies, max_patches=5000
        )
    
    # Pre-compute all large-scale filtered maps and correlations
    print("Pre-computing filtered maps and correlations...")
    all_spatial_correlations_large = []
    all_harmonic_correlations = []
    all_primary_large = []
    all_ilc_large = []
    
    for patch_idx in tqdm(range(n_patches), desc="Pre-computing"):
        # Get data for this patch
        ilc_cmb_patch = ilc_cmb_patches[patch_idx]
        primary_cmb_patch = cmb_realizations[patch_idx]  # Use specific CMB realization for this patch
        
        # Apply large-scale filtering (ell < 200) to both CMB maps
        filter_cutoff = 200
        ilc_cmb_large_scale = filter_patch(ilc_cmb_patch, ell_cutoff=filter_cutoff, 
                                          filter_dir="large_scale", pix_size=pix_size)
        primary_cmb_large_scale = filter_patch(primary_cmb_patch, ell_cutoff=filter_cutoff, 
                                              filter_dir="large_scale", pix_size=pix_size)
        
        # Store filtered maps
        all_primary_large.append(primary_cmb_large_scale)
        all_ilc_large.append(ilc_cmb_large_scale)
        
        # Compute spatial correlation for large-scale filtered maps
        ilc_large_flat = ilc_cmb_large_scale.flatten()
        primary_large_flat = primary_cmb_large_scale.flatten()
        
        correlation_matrix = np.corrcoef(ilc_large_flat, primary_large_flat)
        spatial_corr_large_scale = correlation_matrix[0, 1]
        
        if np.isnan(spatial_corr_large_scale):
            spatial_corr_large_scale = 0.0
        
        all_spatial_correlations_large.append(spatial_corr_large_scale)
        
        # Compute harmonic space normalized correlation (from visualize_dustfilaments_filtered.py)
        try:
            # Calculate cross power spectrum
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(
                ilc_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            # Calculate auto power spectra
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(
                ilc_cmb_large_scale, ilc_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(
                primary_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            # Normalized cross power spectrum
            normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true * cl_pred_pred)
            harmonic_corr = np.mean(normalized_cross_ps)  # Mean across ell
            
        except Exception as e:
            print(f"Warning: Error computing harmonic correlation for patch {patch_idx}: {e}")
            harmonic_corr = 0.0
        
        all_harmonic_correlations.append(harmonic_corr)
    
    # Convert to arrays
    all_spatial_correlations_large = np.array(all_spatial_correlations_large)
    all_harmonic_correlations = np.array(all_harmonic_correlations)
    
    # Create individual plots for each patch
    for patch_idx in tqdm(range(n_patches), desc=f"Creating focused plots"):
        # Get pre-computed data
        primary_cmb_large_scale = all_primary_large[patch_idx]
        ilc_cmb_large_scale = all_ilc_large[patch_idx]
        spatial_corr_large_scale = all_spatial_correlations_large[patch_idx]
        harmonic_corr = all_harmonic_correlations[patch_idx]
        mse_large_scale = np.mean((ilc_cmb_large_scale - primary_cmb_large_scale)**2)
        
        # Create 1x4 plot
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f'{dataset_name.capitalize()} Patch {patch_idx}: Spatial Corr={spatial_corr_large_scale:.4f}, Harmonic Corr={harmonic_corr:.4f}', 
                     fontsize=14)
        
        # Column 1: Primary CMB (Large Scale)
        ax = axes[0]
        im = ax.imshow(primary_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
        ax.set_title(f'Primary CMB\n(Large Scale, ℓ < {filter_cutoff})')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 2: ILC Reconstruction (Large Scale)
        ax = axes[1]
        im = ax.imshow(ilc_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
        ax.set_title(f'ILC Reconstruction\n(Large Scale, ℓ < {filter_cutoff})\nSpatial Corr={spatial_corr_large_scale:.4f}')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 3: Harmonic Space Cross-Correlation
        ax = axes[2]
        try:
            # Recompute for this specific patch to get ell_array
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(
                ilc_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(
                ilc_cmb_large_scale, ilc_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(
                primary_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true * cl_pred_pred)
            
            # Calculate mean and std across all patches for ±σ bands
            # Use statistics data if available for larger sample size
            if statistics_data is not None:
                # Use the larger statistical sample for error bands
                print(f"Using {statistics_data['n_patches']} patches for harmonic correlation error bands...")
                
                # Compute normalized cross power spectrum for statistics patches
                normalized_cross_ps_stats_list = []
                primary_cmb_large_scale_ref = filter_patch(cmb_realizations[0], ell_cutoff=filter_cutoff, 
                                                         filter_dir="large_scale", pix_size=pix_size)
                
                for stats_idx in range(min(1000, len(statistics_data['ilc_cmb_patches']))):  # Limit for computational efficiency
                    try:
                        stats_ilc_large = statistics_data['ilc_cmb_patches'][stats_idx]
                        
                        _, cl_stats_pred_X_true = calculate_2d_spectrum(
                            stats_ilc_large, primary_cmb_large_scale_ref,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        _, cl_stats_pred_pred = calculate_2d_spectrum(
                            stats_ilc_large, stats_ilc_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        _, cl_stats_true_true = calculate_2d_spectrum(
                            primary_cmb_large_scale_ref, primary_cmb_large_scale_ref,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        normalized_cross_ps_stats = cl_stats_pred_X_true / np.sqrt(cl_stats_true_true * cl_stats_pred_pred)
                        normalized_cross_ps_stats_list.append(normalized_cross_ps_stats)
                    except:
                        continue
                
                if normalized_cross_ps_stats_list:
                    normalized_cross_ps_all_array = np.array(normalized_cross_ps_stats_list)
                    mean_cross_ps = np.nanmean(normalized_cross_ps_all_array, axis=0)
                    std_cross_ps = np.nanstd(normalized_cross_ps_all_array, axis=0)
                else:
                    mean_cross_ps = None
                    std_cross_ps = None
                
                # ADDITIONAL: Compute cross-patch correlations (current reconstruction vs OTHER primary CMB patches)
                print(f"Computing cross-patch harmonic correlations (current reconstruction vs other primary CMB)...")
                cross_patch_harmonic_list = []
                current_ilc_large = ilc_cmb_large_scale
                
                # Load additional primary CMB patches for cross-patch correlation
                for other_cmb_idx in range(min(500, len(all_cmb_realizations))):  # Use subset for efficiency
                    if other_cmb_idx in [0, 20, 40]:  # Skip current patch indices
                        continue
                    try:
                        other_primary_cmb = all_cmb_realizations[other_cmb_idx]
                        other_primary_large = filter_patch(other_primary_cmb, ell_cutoff=filter_cutoff, 
                                                         filter_dir="large_scale", pix_size=pix_size)
                        
                        _, cl_current_X_other = calculate_2d_spectrum(
                            current_ilc_large, other_primary_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        _, cl_current_current = calculate_2d_spectrum(
                            current_ilc_large, current_ilc_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        _, cl_other_other = calculate_2d_spectrum(
                            other_primary_large, other_primary_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        cross_patch_normalized = cl_current_X_other / np.sqrt(cl_other_other * cl_current_current)
                        cross_patch_harmonic_list.append(cross_patch_normalized)
                    except:
                        continue
                
                if cross_patch_harmonic_list:
                    cross_patch_harmonic_array = np.array(cross_patch_harmonic_list)
                    mean_cross_patch = np.nanmean(cross_patch_harmonic_array, axis=0)
                    std_cross_patch = np.nanstd(cross_patch_harmonic_array, axis=0)
                else:
                    mean_cross_patch = None
                    std_cross_patch = None
            else:
                # Fallback to original approach with smaller sample
                normalized_cross_ps_all_list = []
                for other_idx in range(n_patches):
                    if other_idx == patch_idx:
                        continue
                    try:
                        other_ilc_large = all_ilc_large[other_idx]
                        other_primary_large = all_primary_large[other_idx]
                        
                        _, cl_other_pred_X_true = calculate_2d_spectrum(
                            other_ilc_large, other_primary_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        _, cl_other_pred_pred = calculate_2d_spectrum(
                            other_ilc_large, other_ilc_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        _, cl_other_true_true = calculate_2d_spectrum(
                            other_primary_large, other_primary_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        normalized_cross_ps_other = cl_other_pred_X_true / np.sqrt(cl_other_true_true * cl_other_pred_pred)
                        normalized_cross_ps_all_list.append(normalized_cross_ps_other)
                    except:
                        continue
                
                # Calculate mean and std across all patches
                if normalized_cross_ps_all_list:
                    normalized_cross_ps_all_array = np.array(normalized_cross_ps_all_list)
                    mean_cross_ps = np.nanmean(normalized_cross_ps_all_array, axis=0)
                    std_cross_ps = np.nanstd(normalized_cross_ps_all_array, axis=0)
                else:
                    mean_cross_ps = None
                    std_cross_ps = None
                
            # Plot ±σ bands and mean if available
            if mean_cross_ps is not None and std_cross_ps is not None:
                # Plot gray ±σ bands for same reconstruction-target pairs
                ax.fill_between(ell_array_cmb, 
                              mean_cross_ps - std_cross_ps, 
                              mean_cross_ps + std_cross_ps, 
                              color='gray', alpha=0.3, label='±1σ bands (same target)')
                # Plot mean
                ax.plot(ell_array_cmb, mean_cross_ps, color='gray', linewidth=2, alpha=0.8, label='Mean (All Patches)')
            
            # Plot sky blue ±σ bands for cross-patch correlations
            if 'mean_cross_patch' in locals() and mean_cross_patch is not None and std_cross_patch is not None:
                ax.fill_between(ell_array_cmb,
                              mean_cross_patch - std_cross_patch,
                              mean_cross_patch + std_cross_patch,
                              color='skyblue', alpha=0.4, label='±1σ bands (cross-patch)')
                ax.plot(ell_array_cmb, mean_cross_patch, color='deepskyblue', linewidth=1.5, alpha=0.8, label='Mean (Cross-patch)')
            
            # Plot this patch's cross spectrum
            ax.plot(ell_array_cmb, normalized_cross_ps, 'b-', linewidth=2, label='This Patch')
            
            ax.set_xlabel('ℓ (Multipole)')
            ax.set_ylabel('Normalized Cross Power')
            ax.set_title(f'Harmonic Space Correlation\nMean={harmonic_corr:.4f}')
            ax.legend(fontsize=12)  # Increased legend font size
            ax.grid(True, alpha=0.3)
            ax.set_xlim(10, ell_cutoff)
            ax.set_ylim(0.0, 1.0)  # Truncate y-axis
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Harmonic correlation\ncalculation failed:\n{str(e)}', 
                   transform=ax.transAxes, ha='center', va='center')
            ax.set_title('Harmonic Space Correlation (Error)')
        
        # Column 4: Spatial Correlation Distribution Histogram
        ax = axes[3]
        
        # Compute cross-patch correlations: current ILC reconstruction vs OTHER primary CMB patches
        # This shows how well the current reconstruction correlates with different CMB realizations
        cross_patch_correlations = []
        current_reconstruction = ilc_cmb_large_scale
        
        if all_cmb_realizations is not None:
            # Use all available CMB realizations for cross-patch correlations
            print(f"Computing cross-patch correlations for patch {patch_idx} using {len(all_cmb_realizations)} CMB realizations...")
            
            # Sample subset for computational efficiency (use up to 1000 other CMB patches)
            n_cross_patches = min(1000, len(all_cmb_realizations))
            np.random.seed(42 + patch_idx)  # Reproducible but different for each patch
            cross_indices = np.random.choice(len(all_cmb_realizations), n_cross_patches, replace=False)
            
            for cross_idx in cross_indices:
                # Map to the actual CMB realization index based on dataset split
                if dataset_name == 'train':
                    actual_cmb_idx = cross_idx  # Train uses 0-19 from all_cmb_realizations
                    current_patch_cmb_idx = patch_idx
                elif dataset_name == 'valid':
                    actual_cmb_idx = cross_idx
                    current_patch_cmb_idx = patch_idx + 20  # Valid uses 20-39
                else:  # test
                    actual_cmb_idx = cross_idx
                    current_patch_cmb_idx = patch_idx + 40  # Test uses 40-59
                
                # Skip the current patch's own CMB realization
                if actual_cmb_idx == current_patch_cmb_idx:
                    continue
                    
                try:
                    # Get OTHER primary CMB realization
                    other_primary_cmb = all_cmb_realizations[cross_idx]
                    
                    # Apply same large-scale filtering
                    other_primary_large = filter_patch(other_primary_cmb, ell_cutoff=filter_cutoff, 
                                                     filter_dir="large_scale", pix_size=pix_size)
                    
                    # Correlate current ILC reconstruction with OTHER primary CMB patch
                    corr_cross = np.corrcoef(current_reconstruction.flatten(), 
                                           other_primary_large.flatten())[0, 1]
                    
                    if not np.isnan(corr_cross):
                        cross_patch_correlations.append(corr_cross)
                except:
                    continue
            
            if cross_patch_correlations:
                hist_correlations = np.array(cross_patch_correlations)
                hist_label = f'Cross-patch correlations (N={len(cross_patch_correlations)})'
                # Apply statistical significance test like UNet version
                mean_cross_corr = np.mean(hist_correlations)
                is_above_mean = spatial_corr_large_scale > mean_cross_corr
            else:
                # Fallback to current patches only
                hist_correlations = all_spatial_correlations_large
                hist_label = f'Current patches only (N={len(hist_correlations)})'
                mean_cross_corr = np.mean(hist_correlations)
                is_above_mean = spatial_corr_large_scale > mean_cross_corr
        else:
            # Fallback to current patches only
            hist_correlations = all_spatial_correlations_large
            hist_label = f'Current patches only (N={len(hist_correlations)})'
            mean_cross_corr = np.mean(hist_correlations)
            is_above_mean = spatial_corr_large_scale > mean_cross_corr
            
        # Plot histogram
        bins = np.linspace(-0.2, 1.0, 15)
        ax.hist(hist_correlations, bins=bins, alpha=0.7, color='lightblue', 
               edgecolor='black', label=hist_label)
        
        # Mark mean with gray dashed line
        ax.axvline(mean_cross_corr, color='gray', linestyle='--', linewidth=2, 
                  label=f'Mean: {mean_cross_corr:.4f}')
        
        # Mark current patch correlation - green if above mean, red otherwise
        current_color = 'green' if is_above_mean else 'red'
        ax.axvline(spatial_corr_large_scale, color=current_color, linestyle='-', linewidth=3, 
                  label=f'This patch: {spatial_corr_large_scale:.4f}')
        ax.set_xlabel('Spatial Correlation')
        ax.set_ylabel('Frequency')
        if 'cross-patch' in hist_label.lower():
            ax.set_title(f'Cross-Patch Correlation Test\n(ILC vs Other CMB realizations)')
        else:
            ax.set_title(f'Spatial Correlation Distribution\n({dataset_name.capitalize()})')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save with both correlations in filename
        plot_filename = f'{dataset_name}_focused_patch_{patch_idx:03d}_spatial_{spatial_corr_large_scale:.4f}_harmonic_{harmonic_corr:.4f}.png'
        plot_path = os.path.join(focused_plots_dir, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Created {n_patches} focused CMB plots in: {focused_plots_dir}")

def create_power_spectrum_comparison(freq_patches_dict, cmb_patch, frequencies, dataset_name, output_dir):
    """
    Create power spectrum comparison plot for first patch: CMB vs 4 foreground maps.
    
    Args:
        freq_patches_dict: Original frequency patches for this dataset
        cmb_patch: Primary CMB patch
        frequencies: List of frequencies
        dataset_name: Name of dataset split
        output_dir: Output directory
    """
    print(f"\nCreating power spectrum comparison for first {dataset_name} patch...")
    
    # Power spectrum parameters (using globals)
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_FULL
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    
    # Use first patch (index 0)
    patch_idx = 0
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    fig.suptitle(f'Power Spectrum Comparison: {dataset_name.capitalize()} Patch {patch_idx}', fontsize=16)
    
    try:
        # Primary CMB power spectrum
        ell_array, cl_primary = calculate_2d_spectrum(
            cmb_patch, cmb_patch,
            delta_ell=delta_ell, ell_max=ell_cutoff,
            pix_size=pix_size, N=N, lib_mode='NumPy'
        )
        # Apply ell*(ell+1)/(2pi) normalization
        dl_primary = cl_primary * ell_array * (ell_array + 1) / (2 * np.pi)
        ax.loglog(ell_array, dl_primary, 'k-', linewidth=3, label='Primary CMB', alpha=0.9)
        
        # 4 foreground power spectra (pure foregrounds, no CMB)
        colors = ['blue', 'green', 'orange', 'purple']
        for i, (freq, color) in enumerate(zip(frequencies, colors)):
            pure_foreground = freq_patches_dict[freq][patch_idx]  # Pure foreground
            
            ell_array, cl_fg = calculate_2d_spectrum(
                pure_foreground, pure_foreground,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            # Apply ell*(ell+1)/(2pi) normalization
            dl_fg = cl_fg * ell_array * (ell_array + 1) / (2 * np.pi)
            ax.loglog(ell_array, dl_fg, color=color, linewidth=2, 
                     label=f'{freq} GHz Foreground', alpha=0.8)
        
        ax.set_xlabel('ℓ (Multipole)')
        ax.set_ylabel('Dℓ = ℓ(ℓ+1)Cℓ/(2π) [μK²]')
        ax.set_title(f'CMB vs Foreground Power Spectra\n{dataset_name.capitalize()} Dataset, Patch {patch_idx}')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
    except Exception as e:
        ax.text(0.5, 0.5, f'Power spectrum\ncalculation failed:\n{str(e)}', 
               transform=ax.transAxes, ha='center', va='center')
        ax.set_title('Power Spectrum Comparison (Error)')
    
    plt.tight_layout()
    
    # Save the comparison plot
    comparison_filename = f'power_spectrum_comparison_{dataset_name}_patch_{patch_idx:03d}.png'
    comparison_path = os.path.join(output_dir, comparison_filename)
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Power spectrum comparison saved: {comparison_path}")

def create_metric_plots(mse_values, mae_values, relative_mse_values, spatial_correlation_values,
                       mean_cross_spectrum, std_cross_spectrum, ell_array, dataset_name, output_dir,
                       ilc_cmb_patches, cmb_realizations):
    """Create comprehensive metric visualization plots."""
    
    # Create 8-panel analysis plot
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle(f'ILC Analysis for {dataset_name.capitalize()} Dataset (20 patches)', fontsize=16)
    
    # Plot 1: MSE distribution
    ax1 = axes[0, 0]
    ax1.hist(mse_values, bins=10, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(np.mean(mse_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(mse_values):.2e}')
    ax1.set_xlabel('MSE')
    ax1.set_ylabel('Frequency')
    ax1.set_title('MSE Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: MAE distribution
    ax2 = axes[0, 1]
    ax2.hist(mae_values, bins=10, alpha=0.7, color='green', edgecolor='black')
    ax2.axvline(np.mean(mae_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(mae_values):.2e}')
    ax2.set_xlabel('MAE')
    ax2.set_ylabel('Frequency')
    ax2.set_title('MAE Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Spatial correlation distribution
    ax3 = axes[0, 2]
    ax3.hist(spatial_correlation_values, bins=10, alpha=0.7, color='purple', edgecolor='black')
    ax3.axvline(np.mean(spatial_correlation_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(spatial_correlation_values):.4f}')
    ax3.axvline(0.9, color='orange', linestyle=':', linewidth=2, label='Threshold: 0.9')
    ax3.axvline(0.95, color='green', linestyle=':', linewidth=2, label='Threshold: 0.95')
    ax3.set_xlabel('Spatial Correlation')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Spatial Correlation Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Relative MSE distribution
    ax4 = axes[0, 3]
    ax4.hist(relative_mse_values, bins=10, alpha=0.7, color='orange', edgecolor='black')
    ax4.axvline(np.mean(relative_mse_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(relative_mse_values):.4f}')
    ax4.set_xlabel('Relative MSE')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Relative MSE Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Cross Power Spectrum
    ax5 = axes[1, 0]
    ax5.plot(ell_array, mean_cross_spectrum, 'b-', linewidth=2, label='Mean Cross Spectrum')
    ax5.fill_between(ell_array, mean_cross_spectrum - std_cross_spectrum, 
                     mean_cross_spectrum + std_cross_spectrum, alpha=0.3, color='blue', label='±1σ')
    ax5.axhline(0, color='red', linestyle='--', alpha=0.7, label='Zero line')
    ax5.set_xlabel('ℓ (Multipole)')
    ax5.set_ylabel('Cℓ (ILC × Primary)')
    ax5.set_title('Cross Power Spectrum\n(ILC × Primary CMB)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')
    
    # Plot 6: MSE vs Spatial Correlation scatter
    ax6 = axes[1, 1]
    ax6.scatter(spatial_correlation_values, mse_values, alpha=0.6, color='blue')
    ax6.set_xlabel('Spatial Correlation')
    ax6.set_ylabel('MSE')
    ax6.set_title('MSE vs Spatial Correlation')
    ax6.grid(True, alpha=0.3)
    
    # Add correlation coefficient to the plot
    mse_corr = np.corrcoef(spatial_correlation_values, mse_values)[0, 1]
    ax6.text(0.05, 0.95, f'Correlation: {mse_corr:.3f}', transform=ax6.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Plot 7: Sample patch comparison (ILC vs Primary)
    ax7 = axes[1, 2]
    sample_idx = 0  # Use first sample for visualization
    ilc_sample = ilc_cmb_patches[sample_idx]
    primary_sample = cmb_realizations[sample_idx]  # Use corresponding CMB realization
    
    # Create side-by-side comparison
    combined_patch = np.hstack([ilc_sample, primary_sample])
    im = ax7.imshow(combined_patch, cmap='RdYlBu_r', aspect='auto')
    ax7.set_title(f'ILC vs Primary CMB\n{dataset_name.capitalize()} Patch {sample_idx}')
    ax7.set_xlabel('X pixels (ILC | Primary)')
    ax7.set_ylabel('Y pixels')
    ax7.axvline(x=ilc_sample.shape[1]-0.5, color='black', linewidth=2)
    ax7.text(ilc_sample.shape[1]/2, -5, 'ILC', ha='center', va='top')
    ax7.text(ilc_sample.shape[1] + ilc_sample.shape[1]/2, -5, 'Primary', ha='center', va='top')
    plt.colorbar(im, ax=ax7, label='Temperature (μK)', shrink=0.8)
    
    # Plot 8: Sample patch difference
    ax8 = axes[1, 3]
    diff_sample = ilc_sample - primary_sample
    im = ax8.imshow(diff_sample, cmap='RdYlBu_r', aspect='auto')
    ax8.set_title(f'Pixel-wise Difference\n(ILC - Primary)')
    ax8.set_xlabel('X pixels')
    ax8.set_ylabel('Y pixels')
    plt.colorbar(im, ax=ax8, label='Difference (μK)', shrink=0.8)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, f'ilc_analysis_{dataset_name}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Analysis plot saved: {plot_file}")
    
    plt.show()
    plt.close()

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create multi-frequency datasets and apply ILC analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["train", "valid", "test", "all"],
        default="all",
        help="Which dataset split to process. Use 'all' to process all splits."
    )
    
    parser.add_argument(
        "--n-samples",
        type=int,
        default=20,
        help="Number of samples to process per dataset split"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/multi_freq_ilc_analysis",
        help="Output directory for results and plots"
    )
    
    parser.add_argument(
        "--unet-only",
        action="store_true",
        help="Only run UNet evaluation, skip ILC analysis"
    )
    
    parser.add_argument(
        "--cmb-scale",
        type=float,
        default=1.0,
        help="Scale factor for CMB realizations (e.g., 0.005 to make CMB smaller than foregrounds)"
    )
    
    parser.add_argument(
        "--unet-ilc-comparison",
        action="store_true",
        help="Create UNet vs ILC comparison plot instead of full analysis"
    )
    
    parser.add_argument(
        "--comparison-dataset",
        type=str,
        choices=["train", "valid", "test"],
        default="train",
        help="Dataset split to use for UNet-ILC comparison (default: train)"
    )
    
    parser.add_argument(
        "--comparison-n-patches",
        type=int,
        default=5,
        help="Number of patches to process for UNet-ILC comparison (default: 5)"
    )
    
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=0.8,
        help="Quality threshold for UNet foreground correlation (default: 0.8)"
    )
    
    parser.add_argument(
        "--ratio-fg-to-cmb",
        type=float,
        default=10.0,
        help="Ratio of foreground to CMB magnitude (default: 10.0)"
    )
    
    return parser.parse_args()

def main():
    """Main function to create multi-freq datasets and apply ILC analysis."""
    
    # Parse command-line arguments
    args = parse_arguments()
    
    print("="*80)
    print("MULTI-FREQUENCY DATASET CREATION AND ILC ANALYSIS")
    print("="*80)
    print(f"Dataset filter: {args.dataset}")
    print(f"Samples per split: {args.n_samples}")
    print(f"Output directory: {args.output_dir}")
    
    # File paths (updated to match actual file locations)
    freq_files = {
        95: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq95.npy',
        145: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq145.npy',
        220: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq220.npy',
        270: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq270.npy.npy'
    }
    
    cmb_patch_file = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/primary_cmb_bmode_patch.npy'
    
    # Output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Modify output directory name if processing single dataset
    if args.dataset != "all":
        output_dir = os.path.join(output_dir, f"{args.dataset}_only")
        os.makedirs(output_dir, exist_ok=True)
        print(f"Processing only {args.dataset} dataset")
    
    print(f"Output directory: {output_dir}")
    
    # Check if user wants UNet-ILC comparison
    if args.unet_ilc_comparison:
        print("\n" + "="*80)
        print("RUNNING UNET-ILC COMPARISON ANALYSIS")
        print("="*80)
        
        # File paths for multi-frequency data
        freq_files = {
            95: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq95.npy',
            145: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq145.npy',
            220: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq220.npy',
            270: '/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq270.npy'
        }
        
        # Check all files exist and get shapes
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
        
        if len(freq_info) < 2:
            print("Error: Need at least 2 frequency channels for ILC")
            sys.exit(1)
        
        # UNet model path
        unet_model_path = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset/results_DustFilaments/best_model_153600_19200.pt"
        
        # Check if UNet model exists
        if not os.path.exists(unet_model_path):
            print(f"Warning: UNet model not found at {unet_model_path}")
            print("You may need to update the model path or train a new model")
            print("Continuing with comparison analysis...")
        
        # Create comparison plot
        try:
            # Set power spectrum file path
            power_spectrum_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"
            
            summary_stats = create_unet_ilc_comparison_plot(
                dataset_name=args.comparison_dataset,
                output_dir=output_dir,
                freq_info=freq_info,
                unet_model_path=unet_model_path,
                random_seed=42,
                quality_threshold=args.quality_threshold,
                power_spectrum_file=power_spectrum_file,
                ratio_fg_to_cmb=args.ratio_fg_to_cmb
            )
        except Exception as e:
            print(f"Error in UNet-ILC comparison: {e}")
            print("Please check that all required data files and the UNet model are available")
            sys.exit(1)
        
        print(f"\n{'='*80}")
        print("UNET-ILC COMPARISON COMPLETED!")
        print(f"All results saved in: {output_dir}")
        print(f"{'='*80}")
        return
    
    if args.unet_only:
        print("\nSkipping multi-frequency data loading (UNet-only mode)")
        # For UNet-only mode, validate UNet-specific data files instead
        unet_input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
        unet_target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
        
        print("Checking UNet data files...")
        if os.path.exists(unet_input_file) and os.path.exists(unet_target_file):
            # Get shape info from input file for total patches count
            temp_data = np.load(unet_input_file)
            total_patches = temp_data.shape[0]
            del temp_data
            print(f"✓ UNet input file: {unet_input_file} ({total_patches} patches)")
            print(f"✓ UNet target file: {unet_target_file}")
            
            # Create minimal freq_info for compatibility
            freq_info = {220: {'path': unet_input_file, 'shape': (total_patches, 128, 128)}}
        else:
            print("Error: UNet data files required for UNet evaluation")
            print(f"Missing: {unet_input_file} or {unet_target_file}")
            sys.exit(1)
        frequencies = [220]  # Only need 220 GHz for UNet
    else:
        # Load frequency data with memory management
        print("\nLoading multi-frequency patch data with memory optimization...")
        
        # First, check all files exist and get shapes without loading full data
        print("Checking file availability and shapes...")
        freq_info = {}
        for freq, file_path in freq_files.items():
            print(f"Checking {freq} GHz: {file_path}")
            if os.path.exists(file_path):
                # Load just to check shape, then immediately delete
                temp_data = np.load(file_path)
                shape = temp_data.shape
                freq_info[freq] = {'path': file_path, 'shape': shape}
                del temp_data  # Free memory immediately
                print(f"  ✓ {freq} GHz: {shape}")
            else:
                print(f"  WARNING: File not found for {freq} GHz: {file_path}")
        
        if len(freq_info) < 2:
            print("Error: Need at least 2 frequency channels for ILC")
            sys.exit(1)
        
        print(f"Will process {len(freq_info)} frequencies: {list(freq_info.keys())}")
        frequencies = list(freq_info.keys())
    
    # Load data only when needed, not all at once
    freq_data_dict = freq_info  # Store file info instead of data
    
    # Generate multiple random CMB realizations instead of using a single patch
    print(f"\nGenerating random CMB realizations for each patch...")
    
    # First get the total number of patches and split information
    total_patches = None
    for freq, info in freq_info.items():
        total_patches = info['shape'][0]
        break
    
    print(f"Total patches available: {total_patches}")
    
    # Generate CMB realizations on-the-fly instead of saving/loading them
    print("Generating CMB realizations on-the-fly for each dataset split...")
    
    if not args.unet_only:
        # Create train/valid/test splits using memory-efficient lazy loading
        print("\nCreating train/valid/test splits with memory optimization...")
        data_splits, frequencies, split_indices = organize_multi_freq_arrays_lazy(
            freq_info,  # Use freq_info instead of freq_data_dict
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_state=42,
            shuffle=True,
            n_samples_per_split=1000
        )
    else:
        # For UNet-only mode, we don't need the multi-frequency data splits
        print("\nSkipping multi-frequency data splits (UNet-only mode)")
        data_splits = None
        split_indices = None
    
    # Generate CMB realizations for each split on-the-fly
    # We'll generate them as needed, but pre-generate the indices for consistency
    cmb_realizations = {}
    for split_name in ['train', 'valid', 'test']:
        if split_name == 'train':
            split_indices_range = list(range(20))  # 0-19
        elif split_name == 'valid':
            split_indices_range = list(range(20, 40))  # 20-39
        else:  # test
            split_indices_range = list(range(40, 60))  # 40-59
        
        # Generate CMB realizations for this split on-the-fly
        cmb_realizations[split_name] = generate_cmb_realizations_batch(
            split_indices_range, 
            patch_size=128, 
            random_seed=42
        )
    
    # For cross-patch correlation analysis, we need a larger set of CMB realizations
    # Generate them on-the-fly as well (up to 5000 for statistics)
    n_cmb_realizations = 5000
    print(f"Generating {n_cmb_realizations} CMB realizations on-the-fly for cross-patch correlation statistics...")
    all_cmb_realizations = generate_cmb_realizations_batch(
        list(range(n_cmb_realizations)), 
        patch_size=128, 
        random_seed=42
    )
    
    # Apply CMB scaling if specified
    if args.cmb_scale != 1.0:
        print(f"\nApplying CMB scaling factor: {args.cmb_scale}")
        all_cmb_realizations *= args.cmb_scale
        for split_name in cmb_realizations:
            cmb_realizations[split_name] *= args.cmb_scale
        print(f"CMB amplitude after scaling: {np.std(all_cmb_realizations):.6f}")
    
    print(f"CMB realizations per split:")
    for split_name, cmb_split in cmb_realizations.items():
        print(f"  {split_name}: {cmb_split.shape}")
    
    # Skip saving the large organized datasets file to save storage space
    # datasets_file = os.path.join(output_dir, 'multi_freq_datasets.npz')
    # np.savez(datasets_file,
    #          train_data=data_splits['train'],
    #          valid_data=data_splits['valid'],
    #          test_data=data_splits['test'],
    #          frequencies=frequencies)
    # print(f"Saved organized datasets to: {datasets_file}")
    print("Skipping large dataset file to save storage space")
    
    # Apply ILC to patches from specified dataset(s)
    n_samples = args.n_samples
    all_results = {}
    
    # Determine which datasets to process based on command-line argument
    if args.dataset == "all":
        datasets_to_process = ['train', 'valid', 'test']
    else:
        datasets_to_process = [args.dataset]
    
    print(f"Will process datasets: {datasets_to_process}")
    print(f"Processing {n_samples} samples per dataset")
    
    if args.unet_only:
        print("\n" + "="*80)
        print("RUNNING UNET-ONLY EVALUATION")
        print("="*80)
        
        # Only run UNet evaluation for each dataset
        for split_name in datasets_to_process:
            # Get CMB realizations for this split
            split_cmb_realizations = cmb_realizations[split_name]
            
            print(f"\nRunning UNet evaluation for {split_name} dataset...")
            create_unet_evaluation_plots(split_cmb_realizations, frequencies, split_name, output_dir, 
                                       n_samples=n_samples, all_cmb_realizations=all_cmb_realizations)
            print(f"Completed UNet evaluation for {split_name}")
    else:
        print("\n" + "="*80)
        print("RUNNING FULL ILC ANALYSIS")
        print("="*80)
        
        # Run full ILC analysis for each dataset
        for split_name in datasets_to_process:
            dataset = data_splits[split_name]
            
            # Get CMB realizations for this split
            split_cmb_realizations = cmb_realizations[split_name]
            
            # Apply ILC using different CMB realizations for each patch
            ilc_cmb, ilc_fg, ilc_weights = apply_ilc_to_dataset_samples(
                dataset, split_cmb_realizations, frequencies, n_samples, split_name
            )
            
            # Create frequency patches dict for this split (for analysis)
            freq_patches_dict = {}
            for i, freq in enumerate(frequencies):
                freq_patches_dict[freq] = dataset[:n_samples, i, :, :]
            
            # Compute comprehensive metrics
            metrics = compute_comprehensive_metrics(
                ilc_cmb, ilc_fg, freq_patches_dict, split_cmb_realizations, 
                frequencies, split_name, output_dir, 
                freq_info=freq_info, split_indices=split_indices[split_name],
                all_cmb_realizations=all_cmb_realizations
            )
            
            # Save ILC results for this split
            split_results = {
                'ilc_cmb_patches': ilc_cmb,
                'ilc_foreground_patches': ilc_fg,
                'ilc_weights': ilc_weights,
                'metrics': metrics
            }
            
            all_results[split_name] = split_results
            
            # Save individual split results
            split_file = os.path.join(output_dir, f'ilc_results_{split_name}.npz')
            np.savez(split_file, **split_results)
            print(f"Saved {split_name} ILC results to: {split_file}")
        
        # Create summary comparison across datasets (only if multiple datasets processed)
        if len(datasets_to_process) > 1:
            create_summary_comparison(all_results, frequencies, output_dir)
        else:
            print(f"Skipping summary comparison (only {datasets_to_process[0]} dataset processed)")
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETED!")
    print(f"All results saved in: {output_dir}")
    print(f"{'='*80}")

def create_summary_comparison(all_results, frequencies, output_dir):
    """Create summary comparison across available datasets."""
    
    print(f"\n{'='*60}")
    print("CREATING SUMMARY COMPARISON")
    print(f"{'='*60}")
    
    # Extract metrics for comparison - only use available splits
    splits = list(all_results.keys())
    print(f"Creating comparison for datasets: {splits}")
    
    metrics_comparison = {}
    
    for metric_name in ['mse_values', 'mae_values', 'relative_mse_values', 'spatial_correlation_values']:
        metrics_comparison[metric_name] = {}
        for split in splits:
            metrics_comparison[metric_name][split] = all_results[split]['metrics'][metric_name]
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    splits_str = "/".join([s.capitalize() for s in splits])
    fig.suptitle(f'ILC Performance Comparison Across {splits_str} Split{"s" if len(splits) > 1 else ""}', fontsize=16)
    
    # Generate colors dynamically based on number of splits
    color_map = {'train': 'blue', 'valid': 'green', 'test': 'red'}
    colors = [color_map.get(split, 'orange') for split in splits]
    
    # Plot 1: MSE comparison
    ax1 = axes[0, 0]
    for i, split in enumerate(splits):
        values = metrics_comparison['mse_values'][split]
        ax1.hist(values, bins=8, alpha=0.6, color=colors[i], label=f'{split.capitalize()}: {np.mean(values):.2e}', edgecolor='black')
    ax1.set_xlabel('MSE')
    ax1.set_ylabel('Frequency')
    ax1.set_title('MSE Distribution Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Spatial correlation comparison
    ax2 = axes[0, 1]
    for i, split in enumerate(splits):
        values = metrics_comparison['spatial_correlation_values'][split]
        ax2.hist(values, bins=8, alpha=0.6, color=colors[i], label=f'{split.capitalize()}: {np.mean(values):.4f}', edgecolor='black')
    ax2.set_xlabel('Spatial Correlation')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Spatial Correlation Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Box plot comparison
    ax3 = axes[1, 0]
    mse_data = [metrics_comparison['mse_values'][split] for split in splits]
    bp = ax3.boxplot(mse_data, labels=[s.capitalize() for s in splits], patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax3.set_ylabel('MSE')
    ax3.set_title('MSE Box Plot Comparison')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Correlation box plot
    ax4 = axes[1, 1]
    corr_data = [metrics_comparison['spatial_correlation_values'][split] for split in splits]
    bp = ax4.boxplot(corr_data, labels=[s.capitalize() for s in splits], patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax4.set_ylabel('Spatial Correlation')
    ax4.set_title('Correlation Box Plot Comparison')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save comparison plot
    comparison_file = os.path.join(output_dir, 'ilc_comparison_across_splits.png')
    plt.savefig(comparison_file, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved: {comparison_file}")
    
    plt.show()
    plt.close()
    
    # Save summary statistics
    summary_file = os.path.join(output_dir, 'summary_comparison.txt')
    with open(summary_file, 'w') as f:
        splits_str = "/".join([s.capitalize() for s in splits])
        f.write(f"ILC Performance Summary Across {splits_str} Split{'s' if len(splits) > 1 else ''}\n")
        f.write("="*60 + "\n\n")
        
        for split in splits:
            f.write(f"{split.upper()} DATASET SUMMARY:\n")
            f.write("-" * 30 + "\n")
            
            mse_vals = metrics_comparison['mse_values'][split]
            mae_vals = metrics_comparison['mae_values'][split]
            rel_mse_vals = metrics_comparison['relative_mse_values'][split]
            corr_vals = metrics_comparison['spatial_correlation_values'][split]
            
            f.write(f"MSE: {np.mean(mse_vals):.2e} ± {np.std(mse_vals):.2e}\n")
            f.write(f"MAE: {np.mean(mae_vals):.2e} ± {np.std(mae_vals):.2e}\n")
            f.write(f"Relative MSE: {np.mean(rel_mse_vals):.4f} ± {np.std(rel_mse_vals):.4f}\n")
            f.write(f"Spatial Correlation: {np.mean(corr_vals):.4f} ± {np.std(corr_vals):.4f}\n")
            n_samples_split = len(corr_vals)
            f.write(f"Correlation > 0.9: {np.sum(corr_vals > 0.9)}/{n_samples_split} ({100*np.sum(corr_vals > 0.9)/n_samples_split:.1f}%)\n")
            f.write(f"Correlation > 0.95: {np.sum(corr_vals > 0.95)}/{n_samples_split} ({100*np.sum(corr_vals > 0.95)/n_samples_split:.1f}%)\n\n")
    
    print(f"Summary statistics saved: {summary_file}")

def create_unet_evaluation_plots(cmb_realizations, frequencies, dataset_name, output_dir, 
                                 n_samples=20,
                                 all_cmb_realizations=None,
                                 unet_model_path="/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset/results_DustFilaments/best_model_153600_19200.pt"):
    """
    Create UNet evaluation plots for large-scale CMB reconstruction from 220 GHz data.
    
    This function evaluates a UNet trained to predict large-scale B-mode foregrounds 
    from small-scale B-mode inputs at 220 GHz, then reconstructs CMB by subtraction.
    
    Args:
        cmb_realizations: Array of different CMB realizations for each patch  
        frequencies: List of frequencies (for consistency, though UNet uses 220 GHz only)
        dataset_name: Name of dataset split ('train', 'valid', 'test')
        output_dir: Base output directory
        n_samples: Number of samples to process
        unet_model_path: Path to the trained UNet model
    """
    print(f"\n=== Creating UNet Evaluation Plots for {dataset_name} ===")
    
    # Create subfolder for UNet plots
    unet_plots_dir = os.path.join(output_dir, f'unet_evaluation_{dataset_name}')
    os.makedirs(unet_plots_dir, exist_ok=True)
    
    # Parameters (using globals)
    filter_cutoff = FILTER_CUTOFF
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_LARGE
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    
    # Try to load UNet model
    try:
        print(f"Loading UNet model from: {unet_model_path}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        unet_model, unet_config = load_model_and_config(unet_model_path)
        unet_model.to(device)
        unet_model.eval()
        print(f"UNet model loaded successfully on {device}")
        print(f"UNet config: {unet_config}")
    except Exception as e:
        print(f"Error loading UNet model: {e}")
        print("Skipping UNet evaluation plots")
        return
    
    # Load UNet training data (220 GHz B-mode foregrounds)
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"  # Small-scale 220 GHz
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"  # Large-scale 220 GHz
    
    print(f"Loading UNet training data...")
    print(f"Input file (small-scale): {input_file}")
    print(f"Target file (large-scale): {target_file}")
    
    if not os.path.exists(input_file) or not os.path.exists(target_file):
        print("Warning: UNet training data files not found. Skipping UNet evaluation plots")
        return
    
    try:
        input_patches = np.load(input_file)   # Small-scale 220 GHz foregrounds
        target_patches = np.load(target_file)  # Large-scale 220 GHz foregrounds
        print(f"Input patches shape: {input_patches.shape}")
        print(f"Target patches shape: {target_patches.shape}")
        
        # DEBUG: Add detailed data inspection
        print(f"\n=== DEBUG: UNet Data Inspection ===")
        print(f"Input data first 5x5 pixels of first patch:")
        print(input_patches[0, :5, :5])
        print(f"Target data first 5x5 pixels of first patch:")
        print(target_patches[0, :5, :5])
        print(f"Input data min/max: {input_patches.min():.6f}/{input_patches.max():.6f}")
        print(f"Target data min/max: {target_patches.min():.6f}/{target_patches.max():.6f}")
        print(f"Input data mean/std: {input_patches.mean():.6f}/{input_patches.std():.6f}")
        print(f"Target data mean/std: {target_patches.mean():.6f}/{target_patches.std():.6f}")
        print(f"=====================================\n")
    
    except Exception as e:
        print(f"Error loading UNet data: {e}")
        return
    
    # Organize the data using the same logic as ILC analysis to ensure alignment
    from dustfilaments_utils import organize_numpy_arrays
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42  # Same random state as ILC analysis
    )
    
    # Get the appropriate split data based on dataset_name
    if dataset_name == 'train':
        unet_input_data = image_dict['train']['input']
        unet_target_data = image_dict['train']['target']
    elif dataset_name == 'valid':
        unet_input_data = image_dict['valid']['input']
        unet_target_data = image_dict['valid']['target']
    else:  # test
        unet_input_data = image_dict['test']['input']
        unet_target_data = image_dict['test']['target']
    
    # Convert PyTorch tensors to NumPy arrays if needed
    if hasattr(unet_input_data, 'numpy'):
        unet_input_data = unet_input_data.numpy()
    if hasattr(unet_target_data, 'numpy'):
        unet_target_data = unet_target_data.numpy()
        
    # Remove channel dimension if present (from (N, 1, H, W) to (N, H, W))
    if unet_input_data.ndim == 4 and unet_input_data.shape[1] == 1:
        unet_input_data = unet_input_data.squeeze(1)
    if unet_target_data.ndim == 4 and unet_target_data.shape[1] == 1:
        unet_target_data = unet_target_data.squeeze(1)
        
    print(f"UNet {dataset_name} data shapes: input={unet_input_data.shape}, target={unet_target_data.shape}")
    
    # Limit to n_samples patches
    n_patches = min(n_samples, len(unet_input_data), len(cmb_realizations))
    print(f"Processing {n_patches} patches for UNet evaluation...")
    
    # Pre-compute all spatial correlations for histogram statistics
    all_spatial_correlations = []
    
    # Process each patch
    for patch_idx in tqdm(range(n_patches), desc=f"Processing UNet evaluation"):
        # Get corresponding CMB realization for this patch (ensuring alignment with ILC)
        cmb_patch = cmb_realizations[patch_idx]
        
        # Apply large-scale filtering to primary CMB (target)
        primary_cmb_large_scale = filter_patch(cmb_patch, ell_cutoff=filter_cutoff, 
                                              filter_dir="large_scale", pix_size=pix_size)
        
        # Get UNet data for this patch
        unet_input_patch = unet_input_data[patch_idx]   # Small-scale 220 GHz foregrounds
        unet_target_patch = unet_target_data[patch_idx]  # Large-scale 220 GHz foregrounds
        
        # Step 1: Create noisy observation by adding large-scale CMB to large-scale foreground
        noisy_observation = unet_target_patch + primary_cmb_large_scale
        
        # Debug: Check the values
        print(f"Patch {patch_idx}:")
        print(f"  unet_target_patch range: [{np.min(unet_target_patch):.6f}, {np.max(unet_target_patch):.6f}]")
        print(f"  primary_cmb_large_scale range: [{np.min(primary_cmb_large_scale):.6f}, {np.max(primary_cmb_large_scale):.6f}]")
        print(f"  noisy_observation range: [{np.min(noisy_observation):.6f}, {np.max(noisy_observation):.6f}]")
        
        # Step 2: Get UNet prediction and compute CMB reconstruction
        try:
            # UNet input: small-scale foregrounds only (no CMB added)
            unet_input_tensor = torch.tensor(unet_input_patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            # Get UNet prediction (predicted large-scale foregrounds)
            with torch.no_grad():
                unet_pred_foregrounds = unet_model(unet_input_tensor).cpu().numpy().squeeze()
            
            print(f"  unet_pred_foregrounds range: [{np.min(unet_pred_foregrounds):.6f}, {np.max(unet_pred_foregrounds):.6f}]")
            
            # Step 2: UNet CMB reconstruction = noisy observation - predicted foregrounds
            unet_cmb_reconstruction = noisy_observation - unet_pred_foregrounds
            
            print(f"  unet_cmb_reconstruction range: [{np.min(unet_cmb_reconstruction):.6f}, {np.max(unet_cmb_reconstruction):.6f}]")
            
        except Exception as e:
            print(f"Error getting UNet prediction for patch {patch_idx}: {e}")
            unet_cmb_reconstruction = np.zeros_like(primary_cmb_large_scale)
            unet_pred_foregrounds = np.zeros_like(primary_cmb_large_scale)
        
        # Step 3: Compute spatial correlation between UNet reconstruction and true primary CMB
        unet_spatial_corr = np.corrcoef(unet_cmb_reconstruction.flatten(), 
                                       primary_cmb_large_scale.flatten())[0, 1]
        print("unet_spatial_corr: ", unet_spatial_corr)
        if unet_spatial_corr == 1.0:
            print("unet_pred_foregrounds: ", unet_pred_foregrounds[0:10, 0:10])
            print("noisy_observation: ", noisy_observation[0:10, 0:10])
            print("unet_cmb_reconstruction: ", unet_cmb_reconstruction[0:10, 0:10])
            print("primary_cmb_large_scale: ", primary_cmb_large_scale[0:10, 0:10])
            breakpoint()

        if np.isnan(unet_spatial_corr):
            unet_spatial_corr = 0.0
        
        all_spatial_correlations.append(unet_spatial_corr)
        
        # Compute cross-patch correlations for histogram
        # Correlate current UNet reconstruction with OTHER primary CMB realizations
        spatial_corr_other = []
        for sample_i in tqdm(range(5000), desc="Computing cross-patch correlations"):
            if sample_i == patch_idx:
                continue  # Skip the current patch's own CMB realization
            
            # Get other CMB realization and filter to large scales
            other_cmb = all_cmb_realizations[sample_i]
            other_primary_cmb_large_scale = filter_patch(other_cmb, ell_cutoff=filter_cutoff,
                                                        filter_dir="large_scale", pix_size=pix_size)
            
            # Compute correlation between current UNet reconstruction and other primary CMB
            cross_corr = np.corrcoef(unet_cmb_reconstruction.flatten(),
                                   other_primary_cmb_large_scale.flatten())[0, 1]
            if not np.isnan(cross_corr):
                spatial_corr_other.append(cross_corr)
        
        spatial_corr_other = np.array(spatial_corr_other)
        
        # Compute cross-patch harmonic correlations for error bands
        cross_patch_harmonic_list = []
        for sample_i in tqdm(range(5000), desc="Computing cross-patch harmonic correlations"):
            if sample_i == patch_idx:
                continue  # Skip the current patch's own CMB realization
            
            # Get other CMB realization and filter to large scales
            other_cmb = all_cmb_realizations[sample_i]
            other_primary_cmb_large_scale = filter_patch(other_cmb, ell_cutoff=filter_cutoff,
                                                        filter_dir="large_scale", pix_size=pix_size)
            
            # Compute cross-power spectrum between current UNet reconstruction and other primary CMB
            try:
                _, cl_unet_X_other = calculate_2d_spectrum(
                    unet_cmb_reconstruction, other_primary_cmb_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                _, cl_unet_unet = calculate_2d_spectrum(
                    unet_cmb_reconstruction, unet_cmb_reconstruction,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                _, cl_other_other = calculate_2d_spectrum(
                    other_primary_cmb_large_scale, other_primary_cmb_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                
                cross_patch_normalized = cl_unet_X_other / np.sqrt(cl_other_other * cl_unet_unet)
                cross_patch_harmonic_list.append(cross_patch_normalized)
            except:
                continue
        
        # Calculate mean and std for error bands
        if cross_patch_harmonic_list:
            cross_patch_harmonic_array = np.array(cross_patch_harmonic_list)
            mean_cross_patch = np.nanmean(cross_patch_harmonic_array, axis=0)
            std_cross_patch = np.nanstd(cross_patch_harmonic_array, axis=0)
        else:
            mean_cross_patch = None
            std_cross_patch = None
        
        # Step 4: Compute normalized cross-power spectrum correlation
        try:
            # Calculate power spectra
            ell_array_cmb, cl_unet_X_true = calculate_2d_spectrum(
                unet_cmb_reconstruction, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            ell_array_cmb, cl_unet_unet = calculate_2d_spectrum(
                unet_cmb_reconstruction, unet_cmb_reconstruction,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(
                primary_cmb_large_scale, primary_cmb_large_scale,
                delta_ell=delta_ell, ell_max=ell_cutoff,
                pix_size=pix_size, N=N, lib_mode='NumPy'
            )
            
            # Normalized cross-power spectrum
            normalized_cross_ps = cl_unet_X_true / np.sqrt(cl_true_true * cl_unet_unet)
            unet_harmonic_corr = np.mean(normalized_cross_ps)
            
        except Exception as e:
            print(f"Error computing harmonic correlation for patch {patch_idx}: {e}")
            unet_harmonic_corr = 0.0
            normalized_cross_ps = np.zeros(4)  # Dummy
            ell_array_cmb = np.array([50, 100, 150, 200])  # Dummy
        
        # Create 1x7 plot: CMB | FG Target | Noisy Obs | UNet FG Pred | UNet Recon | Cross-PS | Histogram
        fig, axes = plt.subplots(1, 7, figsize=(35, 5))
        
        # Plot layout:
        # Column 1: Primary CMB (Large Scale) - True target
        # Column 2: Foreground Target (Large-scale 220 GHz) - What UNet should predict  
        # Column 3: Noisy Observation (Large-scale FG + CMB) - Unclean map
        # Column 4: UNet FG Prediction - Predicted large-scale foregrounds (with correlation)
        # Column 5: UNet Reconstruction - Predicted CMB (noisy_obs - predicted_FG)
        # Column 6: Cross-Power Spectrum with ±1σ error bands
        # Column 7: Spatial Correlation Distribution Histogram
        
        # Determine if correlation is above mean (for color coding)
        mean_other_corr = np.mean(spatial_corr_other) if len(spatial_corr_other) > 0 else 0.0
        is_above_mean = unet_spatial_corr > mean_other_corr
        
        fig.suptitle(f'{dataset_name.capitalize()} UNet Patch {patch_idx}: Spatial Corr={unet_spatial_corr:.4f}, Harmonic Corr={unet_harmonic_corr:.4f}', 
                     fontsize=14)
        
        # Column 1: Primary CMB (Large Scale) - True target
        ax = axes[0]
        im = ax.imshow(primary_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
        
        # Show amplitude info in title
        cmb_amp = np.std(primary_cmb_large_scale)
        fg_amp = np.std(unet_target_patch)
        ratio = cmb_amp / fg_amp if fg_amp > 0 else 0
        
        ax.set_title(f'Primary CMB\n(Large Scale, ℓ < {filter_cutoff})\nσ={cmb_amp:.4f}, CMB/FG={ratio:.1f}')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 2: Large-scale Foreground Target
        ax = axes[1]
        im = ax.imshow(unet_target_patch, cmap='RdYlBu_r', aspect='auto')
        
        # Show amplitude info in title
        fg_amp = np.std(unet_target_patch)
        ax.set_title(f'Foreground Target\n(Large-scale 220 GHz)\nσ={fg_amp:.4f}')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 3: Noisy Observation (Unclean map)
        ax = axes[2]
        im = ax.imshow(noisy_observation, cmap='RdYlBu_r', aspect='auto')
        ax.set_title(f'Noisy Observation\n(Large-scale FG + CMB)')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 4: UNet Predicted Foregrounds
        ax = axes[3]
        im = ax.imshow(unet_pred_foregrounds, cmap='RdYlBu_r', aspect='auto')
        
        # Calculate foreground prediction accuracy
        fg_corr = np.corrcoef(unet_pred_foregrounds.flatten(), unet_target_patch.flatten())[0, 1]
        if np.isnan(fg_corr):
            fg_corr = 0.0
        
        ax.set_title(f'UNet FG Prediction\nCorr={fg_corr:.4f}')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 5: UNet CMB Reconstruction
        ax = axes[4]
        im = ax.imshow(unet_cmb_reconstruction, cmap='RdYlBu_r', aspect='auto')
        ax.set_title(f'UNet Reconstruction\nSpatial Corr={unet_spatial_corr:.4f}')
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, label='Temperature (μK)', shrink=0.8)
        
        # Column 6: Harmonic Space Cross-Correlation with Error Bands
        ax = axes[5]
        try:
            # Plot ±σ bands for cross-patch correlations
            if mean_cross_patch is not None and std_cross_patch is not None:
                ax.fill_between(ell_array_cmb,
                              mean_cross_patch - std_cross_patch,
                              mean_cross_patch + std_cross_patch,
                              color='skyblue', alpha=0.4, label='±1σ bands (cross-patch)')
                ax.plot(ell_array_cmb, mean_cross_patch, color='deepskyblue', linewidth=1.5, alpha=0.8, label='Mean (Cross-patch)')
            
            # Plot this patch's cross spectrum
            ax.plot(ell_array_cmb, normalized_cross_ps, 'b-', linewidth=2, label='This Patch')
            
            ax.set_xlabel('ℓ (Multipole)')
            ax.set_ylabel('Normalized Cross Power')
            ax.set_title(f'Harmonic Space Correlation\nMean={unet_harmonic_corr:.4f}')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(10, ell_cutoff)
            #ax.set_ylim(0.0, 1.0)  # Same y-limits as ILC plots
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Harmonic correlation\ncalculation failed:\n{str(e)}', 
                   transform=ax.transAxes, ha='center', va='center')
            ax.set_title('Harmonic Space Correlation (Error)')
        
        # Column 7: Spatial Correlation Distribution Histogram
        ax = axes[6]
        
        if len(spatial_corr_other) > 0:
            # Plot histogram of cross-patch correlations
            bins = np.linspace(-0.2, 1.0, 15)
            ax.hist(spatial_corr_other, bins=bins, alpha=0.7, color='lightblue', 
                   edgecolor='black', label=f'Cross-patch correlations (N={len(spatial_corr_other)})')
            
            # Mark mean of other correlations with gray dashed line
            ax.axvline(mean_other_corr, color='gray', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_other_corr:.4f}')
            
            # Mark current patch correlation - green if above mean, red otherwise
            current_color = 'green' if is_above_mean else 'red'
            ax.axvline(unet_spatial_corr, color=current_color, linestyle='-', linewidth=3, 
                      label=f'This patch: {unet_spatial_corr:.4f}')
            
            ax.set_xlabel('Spatial Correlation')
            ax.set_ylabel('Frequency')
            ax.set_title(f'Cross-Patch Correlation Test\n(UNet vs Other CMB realizations)')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
        else:
            ax.text(0.5, 0.5, 'Not enough patches\nfor cross-correlation\nanalysis', 
                   transform=ax.transAxes, ha='center', va='center')
            ax.set_title('Cross-Patch Correlation Test')
        
        plt.tight_layout()
        
        # Save plot
        plot_filename = f'{dataset_name}_unet_patch_{patch_idx:03d}_spatial_{unet_spatial_corr:.4f}_harmonic_{unet_harmonic_corr:.4f}.png'
        plot_path = os.path.join(unet_plots_dir, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # Create summary plot with spatial correlation histogram
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    all_spatial_correlations = np.array(all_spatial_correlations)
    ax.hist(all_spatial_correlations, bins=15, alpha=0.7, color='lightblue', 
           edgecolor='black', label=f'UNet reconstructions (N={len(all_spatial_correlations)})')
    ax.axvline(np.mean(all_spatial_correlations), color='red', linestyle='--', linewidth=2, 
              label=f'Mean: {np.mean(all_spatial_correlations):.4f}')
    ax.set_xlabel('Spatial Correlation')
    ax.set_ylabel('Frequency')
    ax.set_title(f'UNet Spatial Correlation Distribution ({dataset_name.capitalize()})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Save summary histogram
    summary_filename = f'{dataset_name}_unet_spatial_correlation_summary.png'
    summary_path = os.path.join(unet_plots_dir, summary_filename)
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Created {n_patches} UNet evaluation plots in: {unet_plots_dir}")
    print(f"UNet spatial correlation statistics:")
    print(f"  Mean: {np.mean(all_spatial_correlations):.4f} ± {np.std(all_spatial_correlations):.4f}")
    print(f"  Range: [{np.min(all_spatial_correlations):.4f}, {np.max(all_spatial_correlations):.4f}]")
    print(f"  Patches with correlation > 0.9: {np.sum(all_spatial_correlations > 0.9)}/{len(all_spatial_correlations)} ({100*np.sum(all_spatial_correlations > 0.9)/len(all_spatial_correlations):.1f}%)")
    
    return all_spatial_correlations

def compute_dataset_error_bands(dataset, unet_input_data, unet_target_data, unet_model, device,
                               random_seed, filter_cutoff, pix_size, delta_ell, ell_cutoff, N):
    """Compute error bands for cross-power spectra using entire dataset"""
    print("  Computing foreground cross-power error bands...")
    
    # Initialize arrays to store cross-power spectra
    fg_ilc_error_data = []
    fg_nn_error_data = []
    cmb_ilc_error_data = []
    cmb_nn_error_data = []
    
    # Sample patches from entire dataset for error computation
    n_error_samples = min(100, len(dataset))  # Use up to 100 patches for error computation
    error_patch_indices = np.random.choice(len(dataset), n_error_samples, replace=False)
    
    for error_idx in tqdm(error_patch_indices, desc="Computing error bands"):
        try:
            # Get data for this error computation patch
            error_cmb_patch = generate_cmb_realization_on_the_fly(
                error_idx, patch_size=128, random_seed=random_seed
            ) * 0.0001  # Apply same scaling
            
            error_cmb_large_scale = filter_patch(error_cmb_patch, ell_cutoff=filter_cutoff, 
                                                filter_dir="large_scale", pix_size=pix_size)
            
            # Get multi-frequency data for this patch
            error_freq_patch_data = dataset[error_idx]
            
            # Apply ILC
            error_ilc_cmb, error_ilc_fg, _ = apply_ilc_to_single_patch(error_freq_patch_data, error_cmb_patch)
            error_ilc_fg_large_scale = filter_patch(error_ilc_fg[0], ell_cutoff=filter_cutoff, 
                                                   filter_dir="large_scale", pix_size=pix_size)
            
            # Get UNet data for this patch
            error_unet_input_patch = unet_input_data[error_idx]
            error_unet_target_patch = unet_target_data[error_idx]
            
            # Get UNet prediction
            error_unet_input_tensor = torch.tensor(error_unet_input_patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                error_unet_pred_foregrounds = unet_model(error_unet_input_tensor).cpu().numpy().squeeze()
            error_unet_pred_large_scale = filter_patch(error_unet_pred_foregrounds, ell_cutoff=filter_cutoff, 
                                                     filter_dir="large_scale", pix_size=pix_size)
            
            # Compute foreground cross-power spectra
            try:
                ell_array, cl_ilc_fg_x_true = calculate_2d_spectrum(
                    error_ilc_fg_large_scale, error_unet_target_patch,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                ell_array, cl_ilc_fg_ilc_fg = calculate_2d_spectrum(
                    error_ilc_fg_large_scale, error_ilc_fg_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                ell_array, cl_true_fg_true_fg = calculate_2d_spectrum(
                    error_unet_target_patch, error_unet_target_patch,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                
                normalized_ilc_fg = cl_ilc_fg_x_true / np.sqrt(cl_true_fg_true_fg * cl_ilc_fg_ilc_fg)
                
                ell_array, cl_nn_fg_x_true = calculate_2d_spectrum(
                    error_unet_pred_large_scale, error_unet_target_patch,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                ell_array, cl_nn_fg_nn_fg = calculate_2d_spectrum(
                    error_unet_pred_large_scale, error_unet_pred_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                
                normalized_nn_fg = cl_nn_fg_x_true / np.sqrt(cl_true_fg_true_fg * cl_nn_fg_nn_fg)
                
                fg_ilc_error_data.append(normalized_ilc_fg)
                fg_nn_error_data.append(normalized_nn_fg)
                
            except:
                continue
            
            # Compute CMB cross-power spectra
            try:
                # Create noisy observation and UNet CMB reconstruction
                error_noisy_observation = error_unet_target_patch + error_cmb_large_scale
                error_unet_cmb_reconstruction = error_noisy_observation - error_unet_pred_foregrounds
                error_unet_cmb_large_scale = filter_patch(error_unet_cmb_reconstruction, ell_cutoff=filter_cutoff, 
                                                        filter_dir="large_scale", pix_size=pix_size)
                
                ell_array, cl_ilc_x_cmb = calculate_2d_spectrum(
                    error_ilc_cmb, error_cmb_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                ell_array, cl_ilc_ilc = calculate_2d_spectrum(
                    error_ilc_cmb, error_ilc_cmb,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                ell_array, cl_cmb_cmb = calculate_2d_spectrum(
                    error_cmb_large_scale, error_cmb_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                
                normalized_ilc = cl_ilc_x_cmb / np.sqrt(cl_cmb_cmb * cl_ilc_ilc)
                
                ell_array, cl_nn_x_cmb = calculate_2d_spectrum(
                    error_unet_cmb_large_scale, error_cmb_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                ell_array, cl_nn_nn = calculate_2d_spectrum(
                    error_unet_cmb_large_scale, error_unet_cmb_large_scale,
                    delta_ell=delta_ell, ell_max=ell_cutoff,
                    pix_size=pix_size, N=N, lib_mode='NumPy'
                )
                
                normalized_nn = cl_nn_x_cmb / np.sqrt(cl_cmb_cmb * cl_nn_nn)
                
                cmb_ilc_error_data.append(normalized_ilc)
                cmb_nn_error_data.append(normalized_nn)
                
            except:
                continue
                
        except Exception as e:
            continue
    
    # Compute error bands (mean ± std)
    error_bands = {}
    if fg_ilc_error_data:
        fg_ilc_array = np.array(fg_ilc_error_data)
        error_bands['fg_ilc_mean'] = np.nanmean(fg_ilc_array, axis=0)
        error_bands['fg_ilc_std'] = np.nanstd(fg_ilc_array, axis=0)
        error_bands['fg_nn_mean'] = np.nanmean(np.array(fg_nn_error_data), axis=0)
        error_bands['fg_nn_std'] = np.nanstd(np.array(fg_nn_error_data), axis=0)
    
    if cmb_ilc_error_data:
        cmb_ilc_array = np.array(cmb_ilc_error_data)
        error_bands['cmb_ilc_mean'] = np.nanmean(cmb_ilc_array, axis=0)
        error_bands['cmb_ilc_std'] = np.nanstd(cmb_ilc_array, axis=0)
        error_bands['cmb_nn_mean'] = np.nanmean(np.array(cmb_nn_error_data), axis=0)
        error_bands['cmb_nn_std'] = np.nanstd(np.array(cmb_nn_error_data), axis=0)
    
    print(f"  Computed error bands from {len(error_patch_indices)} patches")
    return error_bands


def create_unet_ilc_comparison_plot(dataset_name, output_dir, 
                                   freq_info, unet_model_path, random_seed=42, quality_threshold=0.8,
                                   power_spectrum_file=None, ratio_fg_to_cmb=10.0):
    """
    Create a concise 3x4 plot comparing UNet and ILC results for foreground and CMB reconstruction.
    
    CRITICAL ALIGNMENT GUARANTEE:
    - Both ILC and UNet methods use EXACTLY the same CMB realizations for each spatial patch
    - Same random seed ensures reproducible CMB generation
    - Same dataset indices ensure both methods process identical spatial regions
    - This guarantees a fair comparison between the two methods
    
    Args:
        dataset_name (str): Dataset split to analyze ('train', 'valid', 'test')
        output_dir (str): Output directory for saving plots
        freq_info (dict): Frequency file information for multi-frequency data
        unet_model_path (str): Path to the trained UNet model
        random_seed (int): Random seed for reproducibility (default: 42)
        quality_threshold (float): Threshold for UNet foreground correlation (default: 0.8)
        power_spectrum_file (str): Path to power spectrum file for CMB generation
        ratio_fg_to_cmb (float): Ratio of foreground to CMB magnitude (default: 10.0)
    
    Returns:
        dict: Dictionary containing computed metrics for both methods
    """
    print(f"\n{'='*80}")
    print(f"CREATING UNET-ILC COMPARISON PLOT FOR {dataset_name.upper()} DATASET")
    print(f"{'='*80}")
    
    # Parameters (using globals)
    filter_cutoff = FILTER_CUTOFF
    delta_ell = DELTA_ELL
    ell_cutoff = ELL_CUTOFF_LARGE
    pix_size = PIX_SIZE
    N = PATCH_SIZE
    
    print(f"Using analysis parameters:")
    print(f"  filter_cutoff: {filter_cutoff}")
    print(f"  pix_size: {pix_size} arcminutes (from NSIDE={NSIDE})")
    print(f"  patch size: {N}")
    
    # Create output directory with ratio information
    comparison_dir = os.path.join(output_dir, f'unet_ilc_comparison_{dataset_name}_ratio_{ratio_fg_to_cmb}')
    os.makedirs(comparison_dir, exist_ok=True)
    
    # Initialize text files for cross-correlation arrays (COMMENTED OUT)
    # ilc_corr_file = os.path.join(comparison_dir, 'ilc_cross_correlation_arrays.txt')
    # unet_corr_file = os.path.join(comparison_dir, 'unet_cross_correlation_arrays.txt')
    # uncleaned_corr_file = os.path.join(comparison_dir, 'uncleaned_cross_correlation_arrays.txt')
    
    # Write headers to the files (COMMENTED OUT)
    # with open(ilc_corr_file, 'w') as f:
    #     f.write("# ILC Cross-Correlation Arrays\n")
    #     f.write("# Format: patch_idx ell_array normalized_ilc\n")
    #     f.write("# Columns: patch_idx, ell_1, ell_2, ..., ell_N, norm_corr_1, norm_corr_2, ..., norm_corr_N\n")
    # 
    # with open(unet_corr_file, 'w') as f:
    #     f.write("# UNet Cross-Correlation Arrays\n")
    #     f.write("# Format: patch_idx ell_array normalized_nn\n")
    #     f.write("# Columns: patch_idx, ell_1, ell_2, ..., ell_N, norm_corr_1, norm_corr_2, ..., norm_corr_N\n")
    # 
    # with open(uncleaned_corr_file, 'w') as f:
    #     f.write("# Uncleaned 220GHz Cross-Correlation Arrays\n")
    #     f.write("# Format: patch_idx ell_array normalized_uncleaned\n")
    #     f.write("# Columns: patch_idx, ell_1, ell_2, ..., ell_N, norm_corr_1, norm_corr_2, ..., norm_corr_N\n")
    
    # Step 1: Load UNet data first and create datasets (this will be our reference)
    print("Loading UNet training data and creating datasets...")
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    
    if not os.path.exists(input_file) or not os.path.exists(target_file):
        raise FileNotFoundError("UNet training data files not found")
    
    input_patches = np.load(input_file)   # Small-scale 220 GHz foregrounds
    target_patches = np.load(target_file)  # Large-scale 220 GHz foregrounds
    
    print(f"UNet data shapes: input={input_patches.shape}, target={target_patches.shape}")
    
    # Organize UNet data using same logic
    from dustfilaments_utils import organize_numpy_arrays
    unet_image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=random_seed
    )
    
    # Get UNet data for chosen dataset
    if dataset_name == 'train':
        unet_input_data = unet_image_dict['train']['input']
        unet_target_data = unet_image_dict['train']['target']
    elif dataset_name == 'valid':
        unet_input_data = unet_image_dict['valid']['input']
        unet_target_data = unet_image_dict['valid']['target']
    else:  # test
        unet_input_data = unet_image_dict['test']['input']
        unet_target_data = unet_image_dict['test']['target']
    
    # Convert to numpy if needed and remove channel dimension
    if hasattr(unet_input_data, 'numpy'):
        unet_input_data = unet_input_data.numpy()
    if hasattr(unet_target_data, 'numpy'):
        unet_target_data = unet_target_data.numpy()
    
    if unet_input_data.ndim == 4 and unet_input_data.shape[1] == 1:
        unet_input_data = unet_input_data.squeeze(1)
    if unet_target_data.ndim == 4 and unet_target_data.shape[1] == 1:
        unet_target_data = unet_target_data.squeeze(1)
    
    print(f"UNet {dataset_name} data shapes: input={unet_input_data.shape}, target={unet_target_data.shape}")
    
    # Step 2: Load multi-frequency data and create datasets using SAME indices as UNet
    print("Loading multi-frequency data and creating datasets with UNet-aligned indices...")
    
    # Get the total number of patches from UNet data
    total_unet_patches = len(input_patches)
    print(f"Total UNet patches: {total_unet_patches}")
    
    # Create the same split indices that UNet used
    indices = np.arange(total_unet_patches)
    np.random.seed(random_seed)
    np.random.shuffle(indices)
    
    n_train = int(total_unet_patches * 0.8)
    n_val = int(total_unet_patches * 0.1)
    
    if dataset_name == 'train':
        dataset_indices = indices[:n_train]
    elif dataset_name == 'valid':
        dataset_indices = indices[n_train:n_train + n_val]
    else:  # test
        dataset_indices = indices[n_train + n_val:]
    
    print(f"UNet {dataset_name} dataset indices: {dataset_indices[:5]}... (total: {len(dataset_indices)})")
    
    # Load multi-frequency data for these specific indices
    data_splits, frequencies, split_indices = organize_multi_freq_arrays_lazy(
        freq_info,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_state=random_seed,
        shuffle=True,
        n_samples_per_split=1000
    )
    
    # Get the chosen dataset from multi-frequency data
    dataset = data_splits[dataset_name]
    print(f"Multi-frequency dataset shape: {dataset.shape}")
    
    # ============================================================================
    # STEP 2: LOAD UNET MODEL
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 2: LOADING UNET MODEL")
    print("="*60)
    
    print("Loading UNet model...")
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        unet_model, unet_config = load_model_and_config(unet_model_path)
        unet_model.to(device)
        unet_model.eval()
        print(f"UNet model loaded successfully on {device}")
    except Exception as e:
        raise RuntimeError(f"Error loading UNet model: {e}")
    
    # ============================================================================
    # STEP 3: EVALUATE UNET AND PROCESS PATCHES IN SINGLE LOOP
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 3: EVALUATING UNET AND PROCESSING PATCHES IN SINGLE LOOP")
    print("="*60)
    print(f"Quality threshold: {quality_threshold}")
    
    # Initialize arrays to store results
    ilc_foreground_reconstructions = []
    ilc_cmb_reconstructions = []
    ilc_cmb_spatial_corrs = []
    ilc_cmb_harmonic_corrs = []
    
    nn_foreground_reconstructions = []
    nn_cmb_reconstructions = []
    nn_foreground_spatial_corrs = []
    nn_cmb_spatial_corrs = []
    nn_cmb_harmonic_corrs = []
    
    # Store patch indices that meet the quality threshold
    high_quality_patch_indices = []
    
    # Initialize containers for cross-power spectra that meet threshold
    ilc_cross_spectra_container = []
    unet_cross_spectra_container = []
    uncleaned_cross_spectra_container = []
    ell_arrays_container = []
    patch_indices_container = []
    
    # Set default power spectrum file if not provided
    if power_spectrum_file is None:
        power_spectrum_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"
        print(f"Using default power spectrum file: {power_spectrum_file}")
    
    print("Processing patches: evaluating UNet and proceeding with ILC if threshold met...")
    for patch_idx in tqdm(range(len(unet_input_data)), desc="Processing patches"):
        # Get UNet data for this patch
        unet_input_patch = unet_input_data[patch_idx]    # Small-scale 220 GHz foregrounds
        unet_target_patch = unet_target_data[patch_idx]  # Large-scale 220 GHz foregrounds
        
        # Get UNet prediction
        try:
            unet_input_tensor = torch.tensor(unet_input_patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            with torch.no_grad():
                unet_pred_foregrounds = unet_model(unet_input_tensor).cpu().numpy().squeeze()
            
            # Apply large-scale filtering to UNet prediction
            unet_pred_large_scale = filter_patch(unet_pred_foregrounds, ell_cutoff=filter_cutoff, 
                                                filter_dir="large_scale", pix_size=pix_size)
            
            # Compute UNet foreground spatial correlation with target
            nn_fg_corr = np.corrcoef(unet_pred_large_scale.flatten(), 
                                    unet_target_patch.flatten())[0, 1]
            if np.isnan(nn_fg_corr):
                nn_fg_corr = 0.0
            
            # Store UNet foreground results (always, for error bands later)
            nn_foreground_reconstructions.append(unet_pred_large_scale)
            nn_foreground_spatial_corrs.append(nn_fg_corr)
            
            # Check if this patch meets the quality threshold
            if nn_fg_corr > quality_threshold:
                print(f"\n🎯 Patch {patch_idx} meets quality threshold: UNet FG correlation = {nn_fg_corr:.4f}")
                print(f"  Proceeding with ILC analysis and plotting...")
                
                # Add to high-quality patches list
                high_quality_patch_indices.append(patch_idx)
                
                # Generate CMB realization for this specific patch
                cmb_patch = generate_cmb_realization_on_the_fly(
                    dataset_indices[patch_idx], 
                    patch_size=128, 
                    random_seed=random_seed,
                    power_spectrum_file=power_spectrum_file
                )
                
                # Scale CMB to be 10x smaller in magnitude than the 220 GHz foreground patch
                freq_220_patch = dataset[patch_idx][2]  # 220 GHz foreground patch
                cmb_magnitude = np.abs(cmb_patch).max()
                fg_magnitude = np.abs(freq_220_patch).max()
                
                # Calculate scaling factor to make CMB ratio_fg_to_cmb times smaller than foreground
                target_scale = fg_magnitude / (ratio_fg_to_cmb * cmb_magnitude)
                cmb_patch = cmb_patch * target_scale
                
                print(f"  CMB scaling: foreground max magnitude = {fg_magnitude:.6f}, CMB max magnitude = {cmb_magnitude:.6f}")
                print(f"  Applied scaling factor: {target_scale:.6f} to make CMB {ratio_fg_to_cmb}x smaller than foreground")
                
                # Apply large-scale filtering to CMB
                cmb_large_scale = filter_patch(cmb_patch, ell_cutoff=filter_cutoff, 
                                              filter_dir="large_scale", pix_size=pix_size)
                
                print(f"  CMB patch range: [{cmb_patch.min():.6f}, {cmb_patch.max():.6f}]")
                print(f"  CMB large-scale range: [{cmb_large_scale.min():.6f}, {cmb_large_scale.max():.6f}]")
                
                # === COMPUTE UNET CMB RECONSTRUCTION FIRST ===
                # This is needed for UNet-enhanced ILC
                print(f"  UNet target patch range: [{unet_target_patch.min():.6f}, {unet_target_patch.max():.6f}]")
                print(f"  UNet FG prediction range: [{unet_pred_large_scale.min():.6f}, {unet_pred_large_scale.max():.6f}]")
                
                # Create noisy observation (large-scale FG + CMB)
                noisy_observation = unet_target_patch + cmb_large_scale
                
                print(f"  Noisy observation range: [{noisy_observation.min():.6f}, {noisy_observation.max():.6f}]")
                
                # UNet CMB reconstruction = noisy observation - predicted foregrounds
                unet_cmb_reconstruction = noisy_observation - unet_pred_large_scale
                
                # Apply large-scale filtering to UNet CMB reconstruction
                unet_cmb_large_scale = filter_patch(unet_cmb_reconstruction, ell_cutoff=filter_cutoff, 
                                                   filter_dir="large_scale", pix_size=pix_size)
                
                print(f"  UNet CMB reconstruction range: [{unet_cmb_reconstruction.min():.6f}, {unet_cmb_reconstruction.max():.6f}]")
                print(f"  UNet CMB large-scale range: [{unet_cmb_large_scale.min():.6f}, {unet_cmb_large_scale.max():.6f}]")

                # === ILC ANALYSIS ===
                # Get multi-frequency data for this patch
                freq_patch_data = dataset[patch_idx]  # Shape: (n_freq, H, W)

                # Apply standard ILC
                try:
                    ilc_cmb, ilc_foregrounds, weights = apply_ilc_to_single_patch(freq_patch_data, cmb_patch)
                    
                    # Store ILC results
                    ilc_foreground_220 = ilc_foregrounds[2]  # reconstruction of 220 GHz foregrounds
                    ilc_foreground_reconstructions.append(ilc_foreground_220)
                    ilc_cmb_reconstructions.append(ilc_cmb)
                    
                    # === UNET-ENHANCED ILC ANALYSIS ===
                    # Apply UNet-enhanced ILC using UNet CMB prediction as additional frequency channel
                    # CRITICAL: Pass the UNet CMB reconstruction, not the foreground prediction!
                    try:
                        ilc_cmb_enhanced, ilc_foregrounds_enhanced, ilc_unet_enhanced, weights_enhanced = apply_ilc_to_single_patch_with_unet(
                            freq_patch_data, cmb_patch, unet_cmb_large_scale
                        )
                        
                        # Store UNet-enhanced ILC results
                        ilc_foreground_220_enhanced = ilc_foregrounds_enhanced[2]  # reconstruction of 220 GHz foregrounds
                        print(f"  ✓ UNet-enhanced ILC computed for patch {patch_idx}")
                        print(f"    Enhanced ILC weights: {weights_enhanced}")
                        print(f"    UNet weight in enhanced ILC: {weights_enhanced[-1]:.4f}")
                        
                    except Exception as e:
                        print(f"  ⚠️  UNet-enhanced ILC failed for patch {patch_idx}: {e}")
                        # Set enhanced results to None to handle gracefully in plotting
                        ilc_cmb_enhanced = None
                        ilc_foreground_220_enhanced = None
                        weights_enhanced = None

                    # Compute ILC FG spatial correlation
                    ilc_fg_corr = np.corrcoef(ilc_foreground_220.flatten(), unet_target_patch.flatten())[0, 1]
                    if np.isnan(ilc_fg_corr):
                        ilc_fg_corr = 0.0
                    
                    # Apply large-scale filtering to ILC CMB reconstruction for fair comparison
                    ilc_cmb_large_scale = filter_patch(ilc_cmb, ell_cutoff=filter_cutoff, 
                                                      filter_dir="large_scale", pix_size=pix_size)
                    
                    # Compute ILC CMB spatial correlation
                    ilc_cmb_corr = np.corrcoef(ilc_cmb_large_scale.flatten(), cmb_large_scale.flatten())[0, 1]
                    if np.isnan(ilc_cmb_corr):
                        ilc_cmb_corr = 0.0
                    ilc_cmb_spatial_corrs.append(ilc_cmb_corr)

                    # === UNET CMB ANALYSIS ===
                    # (UNet CMB reconstruction was already computed earlier for UNet-enhanced ILC)
                    
                    # Store UNet CMB results
                    nn_cmb_reconstructions.append(unet_cmb_reconstruction)
                    
                    # Compute UNet CMB spatial correlation
                    nn_cmb_corr = np.corrcoef(unet_cmb_large_scale.flatten(), 
                                             cmb_large_scale.flatten())[0, 1]
                    if np.isnan(nn_cmb_corr):
                        nn_cmb_corr = 0.0
                    nn_cmb_spatial_corrs.append(nn_cmb_corr)

                    # === CREATE AND SAVE PLOT FOR THIS PATCH ===
                    print(f"  Creating comparison plot for patch {patch_idx}...")
                    
                    # Create the 3x4 comparison plot
                    fig, axes = plt.subplots(3, 4, figsize=(24, 18))
                    fig.suptitle(f'ILC vs UNet Reconstructions: {dataset_name.capitalize()} Patch {patch_idx}', 
                                 fontsize=14)
                    
                    # === ROW 0: MULTI-FREQUENCY FOREGROUNDS ===
                    # Column 0: 95 GHz Large-Scale Foregrounds
                    ax = axes[0, 0]
                    freq_95ghz = filter_patch(freq_patch_data[0], ell_cutoff=filter_cutoff, 
                                              filter_dir="large_scale", pix_size=pix_size)
                    im = ax.imshow(freq_95ghz, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'95 GHz Large-Scale\nForegrounds (ℓ < {filter_cutoff})', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 1: 145 GHz Large-Scale Foregrounds
                    ax = axes[0, 1]
                    freq_145ghz = filter_patch(freq_patch_data[1], ell_cutoff=filter_cutoff, 
                                               filter_dir="large_scale", pix_size=pix_size)
                    im = ax.imshow(freq_145ghz, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'145 GHz Large-Scale\nForegrounds (ℓ < {filter_cutoff})', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 2: 220 GHz Large-Scale Foregrounds
                    ax = axes[0, 2]
                    # freq_220ghz = filter_patch(freq_patch_data[2], ell_cutoff=filter_cutoff, 
                                               # filter_dir="large_scale", pix_size=pix_size)
                    im = ax.imshow(unet_target_patch, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'220 GHz Large-Scale\nForegrounds (ℓ < {filter_cutoff})', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 3: 270 GHz Large-Scale Foregrounds
                    ax = axes[0, 3]
                    freq_270ghz = filter_patch(freq_patch_data[3], ell_cutoff=filter_cutoff, 
                                               filter_dir="large_scale", pix_size=pix_size)
                    im = ax.imshow(freq_270ghz, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'270 GHz Large-Scale\nForegrounds (ℓ < {filter_cutoff})', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # === ROW 1: FOREGROUND RECONSTRUCTION COMPARISON ===
                    # Column 0: True Target Large-Scale Foregrounds
                    ax = axes[1, 0]
                    im = ax.imshow(unet_target_patch, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'True Target Large-Scale\nForegrounds (ℓ < {filter_cutoff})', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 1: ILC Foreground Reconstruction
                    ax = axes[1, 1]
                    im = ax.imshow(filter_patch(ilc_foreground_220, ell_cutoff=filter_cutoff, 
                                                filter_dir="large_scale", pix_size=pix_size), cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'ILC Foreground Reconstruction\n(Large-scale, ℓ < {filter_cutoff})\nCorr={ilc_fg_corr:.4f}', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 2: UNet Foreground Reconstruction
                    ax = axes[1, 2]
                    im = ax.imshow(filter_patch(unet_pred_large_scale, ell_cutoff=filter_cutoff, 
                                                filter_dir="large_scale", pix_size=pix_size), cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'UNet Foreground Reconstruction\n(Large-scale, ℓ < {filter_cutoff})\nCorr={nn_fg_corr:.4f}', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 3: Foreground Cross-Power Spectra
                    ax = axes[1, 3]
                    
                    try:
                        # Compute cross-power spectra between reconstructed foregrounds and true foregrounds
                        # ILC foreground cross-power spectrum with true foregrounds
                        ell_array, cl_ilc_fg_x_true = calculate_2d_spectrum(
                            ilc_foreground_220, unet_target_patch,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_ilc_fg_ilc_fg = calculate_2d_spectrum(
                            ilc_foreground_220, ilc_foreground_220,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_true_fg_true_fg = calculate_2d_spectrum(
                            unet_target_patch, unet_target_patch,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        normalized_ilc_fg = cl_ilc_fg_x_true / np.sqrt(cl_true_fg_true_fg * cl_ilc_fg_ilc_fg)
                        
                        # UNet foreground cross-power spectrum with true foregrounds
                        ell_array, cl_nn_fg_x_true = calculate_2d_spectrum(
                            unet_pred_large_scale, unet_target_patch,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_nn_fg_nn_fg = calculate_2d_spectrum(
                            unet_pred_large_scale, unet_pred_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        normalized_nn_fg = cl_nn_fg_x_true / np.sqrt(cl_true_fg_true_fg * cl_nn_fg_nn_fg)
                        
                        # Plot normalized cross-power spectra with markers
                        ax.plot(ell_array, normalized_ilc_fg, 'b-', linewidth=2, label='ILC (this patch)', alpha=0.8, marker='o', markersize=4, markerfacecolor='blue', markeredgecolor='blue')
                        ax.plot(ell_array, normalized_nn_fg, 'r-', linewidth=2, label='UNet (this patch)', alpha=0.8, marker='o', markersize=4, markerfacecolor='red', markeredgecolor='red')
                        
                        ax.set_xlabel('ℓ (Multipole)')
                        ax.set_ylabel('Normalized Cross Power')
                        ax.set_title('Foreground Cross-Power Spectra\n(Large-scale, ℓ < 200)')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        ax.set_xlim(10, ell_cutoff)
                        
                        # Flexible y-axis range to showcase curves fully
                        y_min = min(normalized_ilc_fg.min(), normalized_nn_fg.min())
                        y_max = max(normalized_ilc_fg.max(), normalized_nn_fg.max())
                        y_range = y_max - y_min
                        ax.set_ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)
                        
                    except Exception as e:
                        ax.text(0.5, 0.5, f'Foreground cross-power\nspectrum calculation failed:\n{str(e)}', 
                            transform=ax.transAxes, ha='center', va='center')
                        ax.set_title('Foreground Cross-Power Spectra (Error)')
                    
                    # === ROW 2: CMB RECONSTRUCTION COMPARISON ===
                    # Column 0: True Large-Scale Primary CMB
                    ax = axes[2, 0]
                    im = ax.imshow(cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'True Large-Scale\nPrimary CMB (ℓ < {filter_cutoff})', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 1: ILC CMB Reconstruction
                    ax = axes[2, 1]
                    im = ax.imshow(ilc_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'ILC CMB Reconstruction\n(Large-scale, ℓ < {filter_cutoff})\nCorr={ilc_cmb_corr:.4f}', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 2: UNet CMB Reconstruction
                    ax = axes[2, 2]
                    im = ax.imshow(unet_cmb_large_scale, cmap='RdYlBu_r', aspect='auto')
                    ax.set_title(f'UNet CMB Reconstruction\n(Large-scale, ℓ < {filter_cutoff})\nCorr={nn_cmb_corr:.4f}', fontsize=12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    plt.colorbar(im, ax=ax, label='(μK)', shrink=0.8)
                    
                    # Column 3: CMB Cross-Power Spectra
                    ax = axes[2, 3]
                    
                    try:
                        # Compute cross-power spectra between reconstructed CMB and true CMB
                        ell_array, cl_ilc_x_cmb = calculate_2d_spectrum(
                            ilc_cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_ilc_ilc = calculate_2d_spectrum(
                            ilc_cmb_large_scale, ilc_cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_cmb_cmb = calculate_2d_spectrum(
                            cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        normalized_ilc = cl_ilc_x_cmb / np.sqrt(cl_cmb_cmb * cl_ilc_ilc)
                        
                        ell_array, cl_nn_x_cmb = calculate_2d_spectrum(
                            unet_cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_nn_nn = calculate_2d_spectrum(
                            unet_cmb_large_scale, unet_cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        normalized_nn = cl_nn_x_cmb / np.sqrt(cl_cmb_cmb * cl_nn_nn)
                        
                        # Compute cross-power spectrum for uncleaned 220 GHz large-scale map
                        uncleaned_220_large = unet_target_patch + freq_220ghz
                        ell_array, cl_uncleaned_x_cmb = calculate_2d_spectrum(
                            uncleaned_220_large, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_uncleaned_uncleaned = calculate_2d_spectrum(
                            uncleaned_220_large, uncleaned_220_large,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        normalized_uncleaned = cl_uncleaned_x_cmb / np.sqrt(cl_cmb_cmb * cl_uncleaned_uncleaned)
                        
                        # Compute cross-power spectrum for UNet-enhanced ILC
                        normalized_unet_enhanced_ilc = None
                        if ilc_cmb_enhanced is not None:
                            try:
                                # Apply large-scale filtering to UNet-enhanced ILC CMB
                                ilc_cmb_enhanced_large_scale = filter_patch(ilc_cmb_enhanced, ell_cutoff=filter_cutoff, 
                                                                           filter_dir="large_scale", pix_size=pix_size)
                                
                                ell_array, cl_unet_enhanced_x_cmb = calculate_2d_spectrum(
                                    ilc_cmb_enhanced_large_scale, cmb_large_scale,
                                    delta_ell=delta_ell, ell_max=ell_cutoff,
                                    pix_size=pix_size, N=N, lib_mode='NumPy'
                                )
                                ell_array, cl_unet_enhanced_unet_enhanced = calculate_2d_spectrum(
                                    ilc_cmb_enhanced_large_scale, ilc_cmb_enhanced_large_scale,
                                    delta_ell=delta_ell, ell_max=ell_cutoff,
                                    pix_size=pix_size, N=N, lib_mode='NumPy'
                                )
                                
                                normalized_unet_enhanced_ilc = cl_unet_enhanced_x_cmb / np.sqrt(cl_cmb_cmb * cl_unet_enhanced_unet_enhanced)
                                print(f"  ✓ UNet-enhanced ILC cross-power spectrum computed for patch {patch_idx}")
                                
                            except Exception as e:
                                print(f"  ⚠️  UNet-enhanced ILC cross-power spectrum failed for patch {patch_idx}: {e}")
                                normalized_unet_enhanced_ilc = None
                        
                        # Save cross-correlation arrays to numpy files (only if threshold criteria met)
                        # Commented out text file saving:
                        # with open(ilc_corr_file, 'a') as f:
                        #     f.write(f"{patch_idx}")
                        #     for ell in ell_array:
                        #         f.write(f" {ell}")
                        #     for corr in normalized_ilc:
                        #         f.write(f" {corr}")
                        #     f.write("\n")
                        # 
                        # with open(unet_corr_file, 'a') as f:
                        #     f.write(f"{patch_idx}")
                        #     for ell in ell_array:
                        #         f.write(f" {ell}")
                        #     for corr in normalized_nn:
                        #         f.write(f" {corr}")
                        #     f.write("\n")
                        # 
                        # with open(uncleaned_corr_file, 'a') as f:
                        #     f.write(f"{patch_idx}")
                        #     for ell in ell_array:
                        #         f.write(f" {ell}")
                        #     for corr in normalized_uncleaned:
                        #         f.write(f" {corr}")
                        #     f.write("\n")
                        
                        # Store cross-power spectra in containers only if UNet foreground correlation meets threshold
                        if nn_fg_corr >= quality_threshold:
                            # Store data in containers for batch saving later
                            ilc_cross_spectra_container.append(normalized_ilc)
                            unet_cross_spectra_container.append(normalized_nn)
                            uncleaned_cross_spectra_container.append(normalized_uncleaned)
                            ell_arrays_container.append(ell_array)
                            patch_indices_container.append(patch_idx)
                            print(f"  ✓ Stored cross-power spectra for patch {patch_idx} (UNet FG corr: {nn_fg_corr:.4f})")
                        
                        # Plot normalized cross-power spectra
                        ax.plot(ell_array, normalized_ilc, 'b-', linewidth=2, label='ILC', alpha=0.8, marker='o', markersize=4, markerfacecolor='blue', markeredgecolor='blue')
                        ax.plot(ell_array, normalized_nn, 'r-', linewidth=2, label='UNet', alpha=0.8, marker='o', markersize=4, markerfacecolor='red', markeredgecolor='red')
                        ax.plot(ell_array, normalized_uncleaned, 'k-', linewidth=2, label='Uncleaned 220GHz', alpha=0.8, marker='o', markersize=4, markerfacecolor='black', markeredgecolor='black')
                        
                        # Plot UNet-enhanced ILC if available
                        if normalized_unet_enhanced_ilc is not None:
                            ax.plot(ell_array, normalized_unet_enhanced_ilc, 'g-', linewidth=2, label='UNet-Enhanced ILC', alpha=0.8, marker='s', markersize=4, markerfacecolor='green', markeredgecolor='green')
                        
                        ax.set_xlabel('ℓ (Multipole)')
                        ax.set_ylabel('Normalized Cross Power')
                        ax.set_title('CMB Cross-Power Spectra\n(Large-scale, ℓ < 200)')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        ax.set_xlim(10, ell_cutoff)
                        
                        # Flexible y-axis range to showcase curves fully
                        y_values = [normalized_ilc.min(), normalized_ilc.max(), 
                                   normalized_nn.min(), normalized_nn.max(),
                                   normalized_uncleaned.min(), normalized_uncleaned.max()]
                        
                        # Include UNet-enhanced ILC values if available
                        if normalized_unet_enhanced_ilc is not None:
                            y_values.extend([normalized_unet_enhanced_ilc.min(), normalized_unet_enhanced_ilc.max()])
                        
                        y_min = min(y_values)
                        y_max = max(y_values)
                        y_range = y_max - y_min
                        ax.set_ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)
                        
                    except Exception as e:
                        ax.text(0.5, 0.5, f'Cross-power spectrum\ncalculation failed:\n{str(e)}', 
                            transform=ax.transAxes, ha='center', va='center')
                        ax.set_title('CMB Cross-Power Spectra (Error)')
                    
                    plt.tight_layout()
                    
                    # Save the comparison plot
                    plot_filename = f'unet_ilc_{dataset_name}_patch_{patch_idx}.png'
                    plot_path = os.path.join(comparison_dir, plot_filename)
                    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    print(f"  ✓ Patch {patch_idx} comparison plot saved: {plot_filename}")
                    print(f"  ✓ Patch {patch_idx}: ILC and UNet both used identical CMB realization (seed: {random_seed + dataset_indices[patch_idx]})")
                    
                    # Compute ILC CMB harmonic correlation
                    try:
                        ell_array, cl_ilc_x_cmb = calculate_2d_spectrum(
                            ilc_cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_ilc_ilc = calculate_2d_spectrum(
                            ilc_cmb_large_scale, ilc_cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_cmb_cmb = calculate_2d_spectrum(
                            cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        ilc_normalized_cross_ps = cl_ilc_x_cmb / np.sqrt(cl_cmb_cmb * cl_ilc_ilc)
                        ilc_harmonic_corr = np.mean(ilc_normalized_cross_ps)
                    except:
                        ilc_harmonic_corr = 0.0
                    ilc_cmb_harmonic_corrs.append(ilc_harmonic_corr)

                    # Compute UNet CMB harmonic correlation
                    try:
                        ell_array, cl_nn_x_cmb = calculate_2d_spectrum(
                            unet_cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_nn_nn = calculate_2d_spectrum(
                            unet_cmb_large_scale, unet_cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        ell_array, cl_cmb_cmb = calculate_2d_spectrum(
                            cmb_large_scale, cmb_large_scale,
                            delta_ell=delta_ell, ell_max=ell_cutoff,
                            pix_size=pix_size, N=N, lib_mode='NumPy'
                        )
                        
                        nn_normalized_cross_ps = cl_nn_x_cmb / np.sqrt(cl_cmb_cmb * cl_nn_nn)
                        nn_harmonic_corr = np.mean(nn_normalized_cross_ps)
                    except:
                        nn_harmonic_corr = 0.0
                    nn_cmb_harmonic_corrs.append(nn_harmonic_corr)

                except Exception as e:
                    print(f"Error in ILC analysis for patch {patch_idx}: {e}")
                    # Fill with zeros if ILC fails
                    ilc_foreground_reconstructions.append(np.zeros_like(unet_target_patch))
                    ilc_cmb_reconstructions.append(np.zeros_like(cmb_large_scale))
                    ilc_cmb_spatial_corrs.append(0.0)
                    ilc_cmb_harmonic_corrs.append(0.0)
                    
                    # Fill UNet CMB results with zeros for this patch
                    nn_cmb_reconstructions.append(np.zeros_like(unet_target_patch))
                    nn_cmb_spatial_corrs.append(0.0)
                    nn_cmb_harmonic_corrs.append(0.0)
                
            else:
                print(f"  ⏭️  Patch {patch_idx}: UNet FG correlation = {nn_fg_corr:.4f} < {quality_threshold}, skipping ILC and plotting")
                # Fill ILC results with zeros for this patch
                ilc_foreground_reconstructions.append(np.zeros_like(unet_target_patch))
                ilc_cmb_reconstructions.append(np.zeros_like(unet_target_patch))
                ilc_cmb_spatial_corrs.append(0.0)
                ilc_cmb_harmonic_corrs.append(0.0)
                
                # Fill UNet CMB results with zeros for this patch
                nn_cmb_reconstructions.append(np.zeros_like(unet_target_patch))
                nn_cmb_spatial_corrs.append(0.0)
                nn_cmb_harmonic_corrs.append(0.0)
            
        except Exception as e:
            print(f"Error processing UNet for patch {patch_idx}: {e}")
            # Fill with zeros if UNet fails
            nn_foreground_reconstructions.append(np.zeros_like(unet_target_patch))
            nn_foreground_spatial_corrs.append(0.0)
            
            # Fill ILC and UNet CMB results with zeros for this patch
            ilc_foreground_reconstructions.append(np.zeros_like(unet_target_patch))
            ilc_cmb_reconstructions.append(np.zeros_like(unet_target_patch))
            ilc_cmb_spatial_corrs.append(0.0)
            ilc_cmb_harmonic_corrs.append(0.0)
            
            nn_cmb_reconstructions.append(np.zeros_like(unet_target_patch))
            nn_cmb_spatial_corrs.append(0.0)
            nn_cmb_harmonic_corrs.append(0.0)
    
    # Report quality threshold results
    print(f"\nQuality threshold analysis complete!")
    print(f"Found {len(high_quality_patch_indices)} patches with UNet foreground correlation > {quality_threshold}")
    print(f"Total patches evaluated: {len(unet_input_data)}")
    
    # Convert lists to numpy arrays for analysis
    ilc_foreground_reconstructions = np.array(ilc_foreground_reconstructions)
    ilc_cmb_reconstructions = np.array(ilc_cmb_reconstructions)
    ilc_cmb_spatial_corrs = np.array(ilc_cmb_spatial_corrs)
    ilc_cmb_harmonic_corrs = np.array(ilc_cmb_harmonic_corrs)
    
    nn_foreground_reconstructions = np.array(nn_foreground_reconstructions)
    nn_cmb_reconstructions = np.array(nn_cmb_reconstructions)
    nn_foreground_spatial_corrs = np.array(nn_foreground_spatial_corrs)
    nn_cmb_spatial_corrs = np.array(nn_cmb_spatial_corrs)
    nn_cmb_harmonic_corrs = np.array(nn_cmb_harmonic_corrs)
    
    print(f"\nArray shapes after processing:")
    print(f"  ILC foreground reconstructions: {ilc_foreground_reconstructions.shape}")
    print(f"  ILC CMB reconstructions: {ilc_cmb_reconstructions.shape}")
    print(f"  UNet foreground reconstructions: {nn_foreground_reconstructions.shape}")
    print(f"  UNet CMB reconstructions: {nn_cmb_reconstructions.shape}")
    
    # Create summary statistics for high-quality patches only
    if len(high_quality_patch_indices) > 0:
        high_quality_ilc_cmb_spatial = [ilc_cmb_spatial_corrs[i] for i in high_quality_patch_indices]
        high_quality_ilc_cmb_harmonic = [ilc_cmb_harmonic_corrs[i] for i in high_quality_patch_indices]
        high_quality_nn_foreground_spatial = [nn_foreground_spatial_corrs[i] for i in high_quality_patch_indices]
        high_quality_nn_cmb_spatial = [nn_cmb_spatial_corrs[i] for i in high_quality_patch_indices]
        high_quality_nn_cmb_harmonic = [nn_cmb_harmonic_corrs[i] for i in high_quality_patch_indices]
        
        # Compute comprehensive statistics
        summary_stats = {
            'dataset': dataset_name,
            'n_patches_total': len(ilc_cmb_spatial_corrs),  # Total patches processed
            'n_patches_high_quality': len(high_quality_patch_indices),  # High-quality patches
            'quality_threshold': quality_threshold,
            'ilc_cmb_spatial_corrs': high_quality_ilc_cmb_spatial,
            'ilc_cmb_harmonic_corrs': high_quality_ilc_cmb_harmonic,
            'nn_foreground_spatial_corrs': high_quality_nn_foreground_spatial,
            'nn_cmb_spatial_corrs': high_quality_nn_cmb_spatial,
            'nn_cmb_harmonic_corrs': high_quality_nn_cmb_harmonic,
            'high_quality_patch_indices': high_quality_patch_indices,
            'all_patch_correlations': nn_foreground_spatial_corrs.tolist()  # All UNet correlations for reference
        }
        
        # Print comprehensive summary
        print(f"\n{'='*80}")
        print(f"COMPREHENSIVE SUMMARY STATISTICS FOR {dataset_name.upper()} DATASET")
        print(f"{'='*80}")
        print(f"Total patches processed: {len(ilc_cmb_spatial_corrs)}")
        print(f"High-quality patches (threshold > {quality_threshold}): {len(high_quality_patch_indices)}")
        print(f"Quality threshold success rate: {len(high_quality_patch_indices)/len(ilc_cmb_spatial_corrs)*100:.1f}%")
        
        print(f"\n{'='*60}")
        print("UNET FOREGROUND RECONSTRUCTION STATISTICS")
        print(f"{'='*60}")
        print(f"All patches - Spatial correlation: {np.mean(nn_foreground_spatial_corrs):.4f} ± {np.std(nn_foreground_spatial_corrs):.4f}")
        print(f"All patches - Min correlation: {np.min(nn_foreground_spatial_corrs):.4f}")
        print(f"All patches - Max correlation: {np.max(nn_foreground_spatial_corrs):.4f}")
        print(f"High-quality patches - Spatial correlation: {np.mean(high_quality_nn_foreground_spatial):.4f} ± {np.std(high_quality_nn_foreground_spatial):.4f}")
        
        print(f"\n{'='*60}")
        print("ILC CMB RECONSTRUCTION STATISTICS (HIGH-QUALITY PATCHES ONLY)")
        print(f"{'='*60}")
        print(f"Spatial correlation: {np.mean(high_quality_ilc_cmb_spatial):.4f} ± {np.std(high_quality_ilc_cmb_spatial):.4f}")
        print(f"Harmonic correlation: {np.mean(high_quality_ilc_cmb_harmonic):.4f} ± {np.std(high_quality_ilc_cmb_harmonic):.4f}")
        print(f"Min spatial correlation: {np.min(high_quality_ilc_cmb_spatial):.4f}")
        print(f"Max spatial correlation: {np.max(high_quality_ilc_cmb_spatial):.4f}")
        
        print(f"\n{'='*60}")
        print("UNET CMB RECONSTRUCTION STATISTICS (HIGH-QUALITY PATCHES ONLY)")
        print(f"{'='*60}")
        print(f"Spatial correlation: {np.mean(high_quality_nn_cmb_spatial):.4f} ± {np.std(high_quality_nn_cmb_spatial):.4f}")
        print(f"Harmonic correlation: {np.mean(high_quality_nn_cmb_harmonic):.4f} ± {np.std(high_quality_nn_cmb_harmonic):.4f}")
        print(f"Min spatial correlation: {np.min(high_quality_nn_cmb_spatial):.4f}")
        print(f"Max spatial correlation: {np.max(high_quality_nn_cmb_spatial):.4f}")
        
        # Save comprehensive summary statistics
        summary_file = os.path.join(comparison_dir, f'summary_stats_{dataset_name}_{len(high_quality_patch_indices)}high_quality_patches.txt')
        with open(summary_file, 'w') as f:
            f.write(f"UNet vs ILC Comparison Summary: {dataset_name.capitalize()} Dataset\n")
            f.write("="*80 + "\n\n")
            f.write(f"Quality threshold: {quality_threshold}\n")
            f.write(f"Total patches processed: {len(ilc_cmb_spatial_corrs)}\n")
            f.write(f"High-quality patches (threshold > {quality_threshold}): {len(high_quality_patch_indices)}\n")
            f.write(f"Quality threshold success rate: {len(high_quality_patch_indices)/len(ilc_cmb_spatial_corrs)*100:.1f}%\n")
            f.write(f"High-quality patch indices: {high_quality_patch_indices}\n\n")
            
            f.write("UNET FOREGROUND RECONSTRUCTION STATISTICS\n")
            f.write("-" * 50 + "\n")
            f.write(f"All patches - Spatial correlation: {np.mean(nn_foreground_spatial_corrs):.4f} ± {np.std(nn_foreground_spatial_corrs):.4f}\n")
            f.write(f"All patches - Min correlation: {np.min(nn_foreground_spatial_corrs):.4f}\n")
            f.write(f"All patches - Max correlation: {np.max(nn_foreground_spatial_corrs):.4f}\n")
            f.write(f"High-quality patches - Spatial correlation: {np.mean(high_quality_nn_foreground_spatial):.4f} ± {np.std(high_quality_nn_foreground_spatial):.4f}\n\n")
            
            f.write("ILC CMB RECONSTRUCTION STATISTICS (HIGH-QUALITY PATCHES ONLY)\n")
            f.write("-" * 50 + "\n")
            f.write(f"Spatial correlation: {np.mean(high_quality_ilc_cmb_spatial):.4f} ± {np.std(high_quality_ilc_cmb_spatial):.4f}\n")
            f.write(f"Harmonic correlation: {np.mean(high_quality_ilc_cmb_harmonic):.4f} ± {np.std(high_quality_ilc_cmb_harmonic):.4f}\n")
            f.write(f"Min spatial correlation: {np.min(high_quality_ilc_cmb_spatial):.4f}\n")
            f.write(f"Max spatial correlation: {np.max(high_quality_ilc_cmb_spatial):.4f}\n\n")
            
            f.write("UNET CMB RECONSTRUCTION STATISTICS (HIGH-QUALITY PATCHES ONLY)\n")
            f.write("-" * 50 + "\n")
            f.write(f"Spatial correlation: {np.mean(high_quality_nn_cmb_spatial):.4f} ± {np.std(high_quality_nn_cmb_spatial):.4f}\n")
            f.write(f"Harmonic correlation: {np.mean(high_quality_nn_cmb_harmonic):.4f} ± {np.std(high_quality_nn_cmb_harmonic):.4f}\n")
            f.write(f"Min spatial correlation: {np.min(high_quality_nn_cmb_spatial):.4f}\n")
            f.write(f"Max spatial correlation: {np.max(high_quality_nn_cmb_spatial):.4f}\n\n")
            
            f.write("DETAILED CORRELATION DATA\n")
            f.write("-" * 50 + "\n")
            f.write("All UNet foreground correlations:\n")
            for i, corr in enumerate(nn_foreground_spatial_corrs):
                status = "✓ HIGH QUALITY" if corr > quality_threshold else "✗ BELOW THRESHOLD"
                f.write(f"  Patch {i}: {corr:.4f} {status}\n")
        
        print(f"\nComprehensive summary statistics saved: {summary_file}")
        
        # Save numpy arrays for further analysis
        arrays_file = os.path.join(comparison_dir, f'correlation_arrays_{dataset_name}.npz')
        np.savez(arrays_file,
                 ilc_foreground_reconstructions=ilc_foreground_reconstructions,
                 ilc_cmb_reconstructions=ilc_cmb_reconstructions,
                 ilc_cmb_spatial_corrs=ilc_cmb_spatial_corrs,
                 ilc_cmb_harmonic_corrs=ilc_cmb_harmonic_corrs,
                 nn_foreground_reconstructions=nn_foreground_reconstructions,
                 nn_cmb_reconstructions=nn_cmb_reconstructions,
                 nn_foreground_spatial_corrs=nn_foreground_spatial_corrs,
                 nn_cmb_spatial_corrs=nn_cmb_spatial_corrs,
                 nn_cmb_harmonic_corrs=nn_cmb_harmonic_corrs,
                 high_quality_patch_indices=high_quality_patch_indices)
        print(f"Correlation arrays saved: {arrays_file}")
        
        # Save cross-power spectra containers as single numpy files
        if len(ilc_cross_spectra_container) > 0:
            print(f"\nSaving cross-power spectra containers ({len(ilc_cross_spectra_container)} patches)...")
            
            # Convert containers to numpy arrays
            ilc_cross_spectra_array = np.array(ilc_cross_spectra_container)
            unet_cross_spectra_array = np.array(unet_cross_spectra_container)
            uncleaned_cross_spectra_array = np.array(uncleaned_cross_spectra_container)
            ell_arrays_array = np.array(ell_arrays_container)
            patch_indices_array = np.array(patch_indices_container)
            
            # Save each type as separate files
            ilc_file = os.path.join(comparison_dir, 'ilc_cross_power_spectra.npy')
            unet_file = os.path.join(comparison_dir, 'unet_cross_power_spectra.npy')
            uncleaned_file = os.path.join(comparison_dir, 'uncleaned_cross_power_spectra.npy')
            ell_file = os.path.join(comparison_dir, 'ell_arrays.npy')
            indices_file = os.path.join(comparison_dir, 'patch_indices.npy')
            
            np.save(ilc_file, ilc_cross_spectra_array)
            np.save(unet_file, unet_cross_spectra_array)
            np.save(uncleaned_file, uncleaned_cross_spectra_array)
            np.save(ell_file, ell_arrays_array)
            np.save(indices_file, patch_indices_array)
            
            print(f"  ✓ Saved ILC cross-power spectra: {ilc_file}")
            print(f"  ✓ Saved UNet cross-power spectra: {unet_file}")
            print(f"  ✓ Saved Uncleaned cross-power spectra: {uncleaned_file}")
            print(f"  ✓ Saved ell arrays: {ell_file}")
            print(f"  ✓ Saved patch indices: {indices_file}")
            print(f"  Shape of each array: {ilc_cross_spectra_array.shape}")
        else:
            print(f"\nNo cross-power spectra to save (no patches met quality threshold {quality_threshold})")
        
        return summary_stats
    else:
        print(f"No patches meet the quality threshold {quality_threshold}. Exiting.")
        return {}



if __name__ == "__main__":
    main()
