#!/usr/bin/env python3
"""
Apply Internal Linear Combination (ILC) to multi-frequency dust filament patches.
This script:
1. Loads a primary CMB B-mode patch
2. Loads foreground patches for 4 frequencies (95, 145, 220, 270 GHz)
3. Adds the CMB patch to each frequency channel
4. Applies ILC to each patch individually to separate CMB from foregrounds
"""

import numpy as np
import os
import sys
import time
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt

# Add PartIII-project to the Python path for cmb_tools_main
sys.path.append(os.path.abspath("/scratch/gpfs/JDUNKLEY/hshao/PartIII-Project/"))
from cmb_tools_main import *

def load_patch_data(freq_patches_file):
    """Load patch data from numpy file."""
    print(f"Loading patches from: {freq_patches_file}")
    patches = np.load(freq_patches_file)
    print(f"Loaded patches shape: {patches.shape}")
    return patches

def compute_power_spectrum(patch, delta_ell=50, lmax=2000, pix_size=3, N=128):
    """
    Compute power spectrum of a single patch using the same parameters as the notebook.
    
    Parameters:
    -----------
    patch : array of shape (N, N)
        Input patch
    delta_ell : int
        Bin width for multipole bins
    lmax : int
        Maximum multipole
    pix_size : float
        Pixel resolution in arcminutes
    N : int
        Patch size in pixels
        
    Returns:
    --------
    ell_array : array
        Multipole values
    power_spectrum : array
        Power spectrum values
    """
    ell_array, auto_ps = calculate_2d_spectrum(
        patch, patch, delta_ell, lmax, pix_size,
        N=N, lib_mode='NumPy'
    )
    
    # Apply the same scaling as in the notebook
    cl_prefactor = ell_array * (ell_array + 1) / (2 * np.pi)
    power_spectrum = auto_ps * cl_prefactor
    
    return ell_array, power_spectrum

def load_theory_spectrum():
    """Load theory B-mode power spectrum from CAMB file."""
    theory_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"
    ell, DlTT, DlEE, DlBB, DlTE = np.loadtxt(theory_file, usecols=(0,1,2,3,4), unpack=True)
    
    # Limit to lmax
    lmax = 2000
    ell = ell[:lmax+1]
    DlBB = DlBB[:lmax+1]
    
    return ell, DlBB * np.pi  # Apply same scaling as notebook

def analyze_power_spectra(ilc_cmb_patches, ilc_foreground_patches, freq_patches_dict, 
                         cmb_patch, output_dir, n_samples=10):
    """
    Analyze and plot power spectra for ILC inputs and outputs.
    
    Parameters:
    -----------
    ilc_cmb_patches : array
        ILC-reconstructed CMB patches
    ilc_foreground_patches : array
        ILC-reconstructed foreground patches
    freq_patches_dict : dict
        Dictionary mapping frequency to foreground patches
    cmb_patch : array
        Primary CMB patch
    output_dir : str
        Directory to save plots
    n_samples : int
        Number of random patches to analyze
    """
    print(f"\n{'='*80}")
    print("POWER SPECTRUM ANALYSIS")
    print(f"{'='*80}")
    
    # Load theory spectrum
    ell_theory, theory_spectrum = load_theory_spectrum()
    
    # Select random patches for analysis
    n_patches = ilc_cmb_patches.shape[0]
    sample_indices = np.random.choice(n_patches, min(n_samples, n_patches), replace=False)
    
    print(f"Analyzing power spectra for {len(sample_indices)} random patches...")
    
    # Initialize arrays to store power spectra
    ell_array = None
    cmb_spectra = []
    fg_spectra = []
    freq_spectra = {freq: [] for freq in freq_patches_dict.keys()}
    observed_spectra = {freq: [] for freq in freq_patches_dict.keys()}
    
    # Initialize arrays for cross spectrum analysis
    cross_spectra = []
    primary_cmb_spectra = []
    
    # Compute power spectra for sample patches
    for i, patch_idx in enumerate(sample_indices):
        print(f"  Processing patch {i+1}/{len(sample_indices)} (index {patch_idx})")
        
        # ILC-reconstructed CMB
        ell_array, cmb_ps = compute_power_spectrum(ilc_cmb_patches[patch_idx])
        cmb_spectra.append(cmb_ps)
        
        # ILC-reconstructed foregrounds (average across frequencies)
        fg_avg = np.mean(ilc_foreground_patches[patch_idx], axis=0)
        ell_array, fg_ps = compute_power_spectrum(fg_avg)
        fg_spectra.append(fg_ps)
        
        # Cross spectrum between ILC CMB and primary CMB
        ell_array, cross_ps = calculate_2d_spectrum(
            ilc_cmb_patches[patch_idx], cmb_patch, 50, 2000, 3,
            N=128, lib_mode='NumPy'
        )
        # Apply scaling
        cl_prefactor = ell_array * (ell_array + 1) / (2 * np.pi)
        cross_ps_scaled = cross_ps * cl_prefactor
        cross_spectra.append(cross_ps_scaled)
        
        # Primary CMB power spectrum
        ell_array, primary_ps = compute_power_spectrum(cmb_patch)
        primary_cmb_spectra.append(primary_ps)
        
        # Individual frequency foregrounds
        for freq, patches in freq_patches_dict.items():
            ell_array, freq_ps = compute_power_spectrum(patches[patch_idx])
            freq_spectra[freq].append(freq_ps)
            
            # Observed signal (foreground + CMB)
            observed_patch = patches[patch_idx] + cmb_patch
            ell_array, observed_ps = compute_power_spectrum(observed_patch)
            observed_spectra[freq].append(observed_ps)
    
    # Convert to arrays and compute mean and std
    cmb_spectra = np.array(cmb_spectra)
    fg_spectra = np.array(fg_spectra)
    cross_spectra = np.array(cross_spectra)
    primary_cmb_spectra = np.array(primary_cmb_spectra)
    
    cmb_mean = np.mean(cmb_spectra, axis=0)
    cmb_std = np.std(cmb_spectra, axis=0)
    fg_mean = np.mean(fg_spectra, axis=0)
    fg_std = np.std(fg_spectra, axis=0)
    cross_mean = np.mean(cross_spectra, axis=0)
    cross_std = np.std(cross_spectra, axis=0)
    primary_cmb_mean = np.mean(primary_cmb_spectra, axis=0)
    primary_cmb_std = np.std(primary_cmb_spectra, axis=0)
    
    # Create comprehensive power spectrum plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('ILC Power Spectrum Analysis', fontsize=16)
    
    # Plot 1: ILC CMB vs Theory
    ax1 = axes[0, 0]
    ax1.plot(ell_theory, theory_spectrum, 'k-', label='Theory CMB', linewidth=2)
    ax1.plot(ell_array, cmb_mean, 'b-', label='ILC CMB (mean)', linewidth=2)
    ax1.fill_between(ell_array, cmb_mean - cmb_std, cmb_mean + cmb_std, 
                     alpha=0.3, color='blue', label='ILC CMB (std)')
    ax1.set_yscale('log')
    ax1.set_xscale('log')
    ax1.set_ylabel(r"$\ell(\ell+1)/2\pi \, C_{\ell}$")
    ax1.set_xlabel(r"$\ell$")
    ax1.set_title('ILC CMB Reconstruction')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Foregrounds by frequency
    ax2 = axes[0, 1]
    colors = ['red', 'green', 'orange', 'purple']
    for i, (freq, spectra) in enumerate(freq_spectra.items()):
        spectra_array = np.array(spectra)
        mean_spectrum = np.mean(spectra_array, axis=0)
        std_spectrum = np.std(spectra_array, axis=0)
        ax2.plot(ell_array, mean_spectrum, color=colors[i], 
                label=f'{freq} GHz FG', linewidth=2)
        ax2.fill_between(ell_array, mean_spectrum - std_spectrum, 
                        mean_spectrum + std_spectrum, alpha=0.2, color=colors[i])
    ax2.set_yscale('log')
    ax2.set_xscale('log')
    ax2.set_ylabel(r"$\ell(\ell+1)/2\pi \, C_{\ell}$")
    ax2.set_xlabel(r"$\ell$")
    ax2.set_title('Foreground Power Spectra')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Observed signals (FG + CMB)
    ax3 = axes[1, 0]
    for i, (freq, spectra) in enumerate(observed_spectra.items()):
        spectra_array = np.array(spectra)
        mean_spectrum = np.mean(spectra_array, axis=0)
        ax3.plot(ell_array, mean_spectrum, color=colors[i], 
                label=f'{freq} GHz Observed', linewidth=2)
    ax3.plot(ell_theory, theory_spectrum, 'k--', label='Theory CMB', linewidth=2)
    ax3.set_yscale('log')
    ax3.set_xscale('log')
    ax3.set_ylabel(r"$\ell(\ell+1)/2\pi \, C_{\ell}$")
    ax3.set_xlabel(r"$\ell$")
    ax3.set_title('Observed Signals (FG + CMB)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Cross Spectrum Analysis (Signal Preservation)
    ax4 = axes[1, 1]
    ax4.plot(ell_array, primary_cmb_mean, 'k-', label='Primary CMB', linewidth=2)
    ax4.plot(ell_array, cross_mean, 'b-', label='ILC×Primary Cross', linewidth=2)
    ax4.fill_between(ell_array, cross_mean - cross_std, cross_mean + cross_std, 
                     alpha=0.3, color='blue', label='Cross (std)')
    
    # Compute correlation coefficient
    correlation = cross_mean / np.sqrt(primary_cmb_mean * cmb_mean)
    ax4.plot(ell_array, correlation, 'r--', label='Correlation Coeff', linewidth=2)
    
    ax4.set_yscale('log')
    ax4.set_xscale('log')
    ax4.set_ylabel(r"$\ell(\ell+1)/2\pi \, C_{\ell}$")
    ax4.set_xlabel(r"$\ell$")
    ax4.set_title('Signal Preservation Test')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plot_file = os.path.join(output_dir, 'ilc_power_spectrum_analysis.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Power spectrum plot saved: {plot_file}")
    
    plt.show()
    plt.close()
    
    # Compute Mean Square Error (MSE) analysis
    print(f"\n{'='*80}")
    print("MEAN SQUARE ERROR (MSE) ANALYSIS")
    print(f"{'='*80}")
    
    mse_values = []
    mae_values = []  # Mean Absolute Error
    relative_mse_values = []
    spatial_correlation_values = []
    cross_power_spectra = []
    
    # Parameters for cross power spectrum calculation
    delta_ell = 50
    ell_cutoff = 2000
    pix_size = 3  # arcminutes
    N = 128  # patch size
    
    for patch_idx in sample_indices:
        # Get ILC reconstructed CMB and primary CMB patches
        ilc_cmb_patch = ilc_cmb_patches[patch_idx]
        primary_cmb_patch = cmb_patch
        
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
        # Flatten both patches and compute correlation
        ilc_flat = ilc_cmb_patch.flatten()
        primary_flat = primary_cmb_patch.flatten()
        
        # Use numpy corrcoef to compute Pearson correlation
        correlation_matrix = np.corrcoef(ilc_flat, primary_flat)
        spatial_corr = correlation_matrix[0, 1]  # Extract correlation coefficient
        
        # Handle NaN values (can occur if one patch has zero variance)
        if np.isnan(spatial_corr):
            spatial_corr = 0.0
            print(f"Warning: NaN correlation for patch {patch_idx}, setting to 0.0")
        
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
            print(f"Warning: Error computing cross power spectrum for patch {patch_idx}: {e}")
            # Create dummy spectrum if computation fails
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
    
    # Print MSE statistics
    print(f"MSE Analysis Results:")
    print(f"  Number of patches analyzed: {len(sample_indices)}")
    print(f"  Mean MSE: {np.mean(mse_values):.2e} ± {np.std(mse_values):.2e}")
    print(f"  Median MSE: {np.median(mse_values):.2e}")
    print(f"  MSE range: [{np.min(mse_values):.2e}, {np.max(mse_values):.2e}]")
    
    print(f"\nMAE Analysis Results:")
    print(f"  Mean MAE: {np.mean(mae_values):.2e} ± {np.std(mae_values):.2e}")
    print(f"  Median MAE: {np.median(mae_values):.2e}")
    print(f"  MAE range: [{np.min(mae_values):.2e}, {np.max(mae_values):.2e}]")
    
    print(f"\nRelative MSE Analysis:")
    print(f"  Mean relative MSE: {np.mean(relative_mse_values):.4f} ± {np.std(relative_mse_values):.4f}")
    print(f"  Median relative MSE: {np.median(relative_mse_values):.4f}")
    print(f"  Relative MSE range: [{np.min(relative_mse_values):.4f}, {np.max(relative_mse_values):.4f}]")
    
    print(f"\nSpatial Correlation Analysis:")
    print(f"  Mean spatial correlation: {np.mean(spatial_correlation_values):.4f} ± {np.std(spatial_correlation_values):.4f}")
    print(f"  Median spatial correlation: {np.median(spatial_correlation_values):.4f}")
    print(f"  Spatial correlation range: [{np.min(spatial_correlation_values):.4f}, {np.max(spatial_correlation_values):.4f}]")
    print(f"  Patches with correlation > 0.9: {np.sum(spatial_correlation_values > 0.9)}/{len(spatial_correlation_values)} ({100*np.sum(spatial_correlation_values > 0.9)/len(spatial_correlation_values):.1f}%)")
    print(f"  Patches with correlation > 0.95: {np.sum(spatial_correlation_values > 0.95)}/{len(spatial_correlation_values)} ({100*np.sum(spatial_correlation_values > 0.95)/len(spatial_correlation_values):.1f}%)")
    
    print(f"\nCross Power Spectrum Analysis:")
    print(f"  Mean cross power spectrum (across ell): {mean_cross_spectrum_value:.4f}")
    print(f"  Cross power spectrum range: [{np.min(mean_cross_spectrum):.4f}, {np.max(mean_cross_spectrum):.4f}]")
    print(f"  Higher values indicate better ILC reconstruction")
    
    # Create comprehensive ILC analysis visualization
    fig, axes = plt.subplots(2, 4, figsize=(24, 10))
    fig.suptitle('ILC CMB Reconstruction Analysis: MSE, Correlation, and Cross Power Spectrum', fontsize=16)
    
    # Plot 1: MSE distribution
    ax1 = axes[0, 0]
    ax1.hist(mse_values, bins=20, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(np.mean(mse_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(mse_values):.2e}')
    ax1.set_xlabel('MSE')
    ax1.set_ylabel('Frequency')
    ax1.set_title('MSE Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: MAE distribution
    ax2 = axes[0, 1]
    ax2.hist(mae_values, bins=20, alpha=0.7, color='green', edgecolor='black')
    ax2.axvline(np.mean(mae_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(mae_values):.2e}')
    ax2.set_xlabel('MAE')
    ax2.set_ylabel('Frequency')
    ax2.set_title('MAE Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Spatial correlation distribution
    ax3 = axes[0, 2]
    ax3.hist(spatial_correlation_values, bins=20, alpha=0.7, color='purple', edgecolor='black')
    ax3.axvline(np.mean(spatial_correlation_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(spatial_correlation_values):.4f}')
    ax3.axvline(0.9, color='orange', linestyle=':', linewidth=2, label='Threshold: 0.9')
    ax3.axvline(0.95, color='green', linestyle=':', linewidth=2, label='Threshold: 0.95')
    ax3.set_xlabel('Spatial Correlation')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Spatial Correlation Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Relative MSE distribution
    ax4 = axes[1, 0]
    ax4.hist(relative_mse_values, bins=20, alpha=0.7, color='orange', edgecolor='black')
    ax4.axvline(np.mean(relative_mse_values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(relative_mse_values):.4f}')
    ax4.set_xlabel('Relative MSE')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Relative MSE Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Cross Power Spectrum
    ax5 = axes[1, 1]
    ax5.plot(ell_array, mean_cross_spectrum, 'b-', linewidth=2, label='Mean Cross Spectrum')
    ax5.fill_between(ell_array, mean_cross_spectrum - std_cross_spectrum, 
                     mean_cross_spectrum + std_cross_spectrum, alpha=0.3, color='blue', label='±1σ')
    ax5.axhline(0, color='red', linestyle='--', alpha=0.7, label='Zero line')
    ax5.set_xlabel(r'$\ell$ (Multipole)')
    ax5.set_ylabel(r'$C_\ell^{ILC \times Primary}$')
    ax5.set_title('Cross Power Spectrum\n(ILC × Primary CMB)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')
    
    # Plot 6: MSE vs Spatial Correlation scatter
    ax6 = axes[1, 2]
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
    ax7 = axes[1, 3]
    sample_idx = sample_indices[0]  # Use first sample for visualization
    ilc_sample = ilc_cmb_patches[sample_idx]
    primary_sample = cmb_patch
    
    # Create side-by-side comparison
    combined_patch = np.hstack([ilc_sample, primary_sample])
    im = ax7.imshow(combined_patch, cmap='RdYlBu_r', aspect='auto')
    ax7.set_title(f'ILC vs Primary CMB\nPatch {sample_idx}')
    ax7.set_xlabel('X pixels (ILC | Primary)')
    ax7.set_ylabel('Y pixels')
    ax7.axvline(x=ilc_sample.shape[1]-0.5, color='black', linewidth=2)
    ax7.text(ilc_sample.shape[1]/2, -5, 'ILC', ha='center', va='top')
    ax7.text(ilc_sample.shape[1] + ilc_sample.shape[1]/2, -5, 'Primary', ha='center', va='top')
    plt.colorbar(im, ax=ax7, label='Temperature (μK)')
    
    # Plot 8: Sample patch difference
    ax8 = axes[0, 3]
    diff_sample = ilc_sample - primary_sample
    im = ax8.imshow(diff_sample, cmap='RdYlBu_r', aspect='auto')
    ax8.set_title(f'Pixel-wise Difference\n(ILC - Primary)')
    ax8.set_xlabel('X pixels')
    ax8.set_ylabel('Y pixels')
    plt.colorbar(im, ax=ax8, label='Difference (μK)')
    
    plt.tight_layout()
    
    # Save the MSE analysis plot
    mse_plot_file = os.path.join(output_dir, 'ilc_mse_analysis.png')
    plt.savefig(mse_plot_file, dpi=300, bbox_inches='tight')
    print(f"MSE analysis plot saved: {mse_plot_file}")
    
    plt.show()
    plt.close()
    
    # Print summary statistics
    print(f"\nPower Spectrum Analysis Summary:")
    print(f"  Number of patches analyzed: {len(sample_indices)}")
    print(f"  Multipole range: {ell_array[0]:.0f} - {ell_array[-1]:.0f}")
    
    # Compute and print signal preservation metrics
    mean_correlation = np.mean(correlation)
    std_correlation = np.std(correlation)
    print(f"\nSignal Preservation Analysis:")
    print(f"  Mean correlation coefficient: {mean_correlation:.4f} ± {std_correlation:.4f}")
    print(f"  Cross spectrum vs primary CMB ratio: {np.mean(cross_mean/primary_cmb_mean):.4f}")
    
    # Check if cross spectrum aligns with primary CMB
    alignment_metric = np.mean(np.abs(cross_mean - primary_cmb_mean) / primary_cmb_mean)
    print(f"  Cross spectrum alignment error: {alignment_metric:.4f}")
    
    # Overall quality assessment
    print(f"\nOverall ILC Quality Assessment:")
    mse_quality = "EXCELLENT" if np.mean(relative_mse_values) < 0.01 else "GOOD" if np.mean(relative_mse_values) < 0.05 else "FAIR" if np.mean(relative_mse_values) < 0.1 else "POOR"
    correlation_quality = "EXCELLENT" if mean_correlation > 0.95 else "GOOD" if mean_correlation > 0.9 else "FAIR" if mean_correlation > 0.8 else "POOR"
    spatial_corr_quality = "EXCELLENT" if np.mean(spatial_correlation_values) > 0.95 else "GOOD" if np.mean(spatial_correlation_values) > 0.9 else "FAIR" if np.mean(spatial_correlation_values) > 0.8 else "POOR"
    cross_spectrum_quality = "EXCELLENT" if mean_cross_spectrum_value > 0.8 else "GOOD" if mean_cross_spectrum_value > 0.6 else "FAIR" if mean_cross_spectrum_value > 0.4 else "POOR"
    
    print(f"  MSE Quality: {mse_quality} (relative MSE: {np.mean(relative_mse_values):.4f})")
    print(f"  Power Spectrum Correlation: {correlation_quality} (correlation: {mean_correlation:.4f})")
    print(f"  Spatial Correlation: {spatial_corr_quality} (correlation: {np.mean(spatial_correlation_values):.4f})")
    print(f"  Cross Power Spectrum: {cross_spectrum_quality} (mean value: {mean_cross_spectrum_value:.4f})")
    
    # Combined assessment
    excellent_count = sum([mse_quality == "EXCELLENT", correlation_quality == "EXCELLENT", 
                          spatial_corr_quality == "EXCELLENT", cross_spectrum_quality == "EXCELLENT"])
    good_count = sum([mse_quality == "GOOD", correlation_quality == "GOOD", 
                     spatial_corr_quality == "GOOD", cross_spectrum_quality == "GOOD"])
    
    if excellent_count >= 3 and np.mean(spatial_correlation_values) > 0.95 and np.mean(relative_mse_values) < 0.01 and mean_cross_spectrum_value > 0.8:
        print(f"  ✅ EXCELLENT: ILC is highly signal-preserving across all metrics!")
    elif (excellent_count + good_count) >= 3 and np.mean(spatial_correlation_values) > 0.9 and np.mean(relative_mse_values) < 0.05 and mean_cross_spectrum_value > 0.6:
        print(f"  ✅ GOOD: ILC preserves signal well across most metrics")
    elif np.mean(spatial_correlation_values) > 0.8 and np.mean(relative_mse_values) < 0.1 and mean_cross_spectrum_value > 0.4:
        print(f"  ⚠️  FAIR: ILC shows moderate signal preservation")
    else:
        print(f"  ❌ POOR: ILC may not be preserving signal adequately")
    
    return ell_array, cmb_mean, fg_mean, theory_spectrum, cross_mean, primary_cmb_mean, mse_values, mae_values, relative_mse_values, spatial_correlation_values, mean_cross_spectrum, std_cross_spectrum

def apply_ilc_to_single_patch(freq_patches, cmb_patch, get_residuals=False):
    """
    Apply ILC to a single patch across all frequencies.
    
    Parameters:
    -----------
    freq_patches : array of shape (n_freq, height, width)
        Patches at different frequencies for the same spatial location
    cmb_patch : array of shape (height, width)
        Primary CMB B-mode patch to add to each frequency
    get_residuals : bool
        Whether to return ILC residuals
        
    Returns:
    --------
    ilc_cmb : array of shape (height, width)
        ILC-reconstructed CMB patch
    ilc_foregrounds : array of shape (height, width)
        ILC-reconstructed foreground patch
    ilc_residuals : array of shape (height, width)
        ILC residuals (ILC CMB - Primary CMB) if get_residuals is True
    weights : array of shape (n_freq,)
        ILC weights for all frequency channels
    """
    n_freq, height, width = freq_patches.shape
    
    # Add CMB to each frequency channel
    observed_patches = freq_patches + cmb_patch[np.newaxis, :, :]
    
    # Flatten patches for ILC calculation
    observed_flat = observed_patches.reshape(n_freq, -1)  # Shape: (n_freq, n_pixels)
    
    # Compute covariance matrix
    # C_ij = <d_i d_j> where d_i is the observed signal at frequency i
    # np.cov returns a scalar when n_freq==1; atleast_2d for trace/inv
    covariance = np.atleast_2d(np.cov(observed_flat))
    
    # Add small regularization to avoid singular matrix
    regularization = 1e-10 * np.trace(covariance) / n_freq
    covariance += regularization * np.eye(n_freq)
    
    # ILC weights following your template: w = (a^T C^{-1} a)^{-1} * a^T C^{-1}
    # where a is the vector of ones (CMB has same amplitude at all frequencies)
    a_matrix = np.ones(n_freq)
    
    try:
        # Compute inverse covariance matrix
        inv_cov = np.linalg.inv(covariance)
        
        # ILC weights: w = (a^T C^{-1} a)^{-1} * a^T C^{-1}
        denominator = np.dot(a_matrix.T, np.dot(inv_cov, a_matrix))
        weights = np.dot(a_matrix.T, inv_cov) / denominator
        
        # Weights should sum to ~1.0 for proper CMB preservation
        
    except np.linalg.LinAlgError:
        print("Warning: Singular covariance matrix, using equal weights")
        weights = np.ones(n_freq) / n_freq
    
    # Cleaned CMB map: linear combo of frequency maps (following your template)
    # CMB_clean = ILC_w[0] * cmb_fg_maps[0] + ILC_w[1] * cmb_fg_maps[1] + ...
    ilc_cmb = np.zeros((height, width))
    for i in range(n_freq):
        ilc_cmb += weights[i] * observed_patches[i]
    
    # Reconstruct foregrounds by subtracting ILC CMB from observed signal
    # For each frequency: foreground = observed - ILC_CMB
    ilc_foregrounds = np.zeros((n_freq, height, width))
    for i in range(n_freq):
        ilc_foregrounds[i] = observed_patches[i] - ilc_cmb

    # Compute ILC residuals by subtracting CMB realization from ILC CMB reconstruction
    if get_residuals:
        ilc_residuals = ilc_cmb - cmb_patch
        return ilc_cmb, ilc_foregrounds, weights, ilc_residuals
    else:
        return ilc_cmb, ilc_foregrounds, weights

def apply_ilc_to_single_patch_with_unet(freq_patches, cmb_patch, unet_cmb_prediction):
    """
    Apply ILC to a single patch across all frequencies, including UNet CMB prediction.
    This allows the ILC to potentially leverage the UNet's learned CMB reconstruction capabilities
    
    Parameters:
    -----------
    freq_patches : array of shape (n_freq, height, width)
        Patches at different frequencies for the same spatial location
    cmb_patch : array of shape (height, width)
        Primary CMB B-mode patch to add to each frequency
    unet_cmb_prediction : array of shape (height, width)
        UNet CMB prediction patch to include in observed signals
        
    Returns:
    --------
    ilc_cmb : array of shape (height, width)
        ILC-reconstructed CMB patch
    ilc_foregrounds : array of shape (n_freq, height, width)
        ILC-reconstructed foreground patches for each frequency
    ilc_unet : array of shape (height, width)
        ILC-reconstructed UNet prediction patch
    weights : array of shape (n_freq + 1,)
        ILC weights for all frequency channels plus UNet
    """
    n_freq, height, width = freq_patches.shape
    
    # Add CMB to each frequency channel
    observed_patches = freq_patches + cmb_patch[np.newaxis, :, :]
    
    # Append UNet CMB prediction to observed signals
    # Shape becomes (n_freq + 1, height, width)
    observed_patches_with_unet = np.vstack([observed_patches, unet_cmb_prediction[np.newaxis, :, :]])
    
    # Flatten patches for ILC calculation
    observed_flat = observed_patches_with_unet.reshape(n_freq + 1, -1)  # Shape: (n_freq + 1, n_pixels)
    
    # Compute covariance matrix
    # C_ij = <d_i d_j> where d_i is the observed signal at frequency i
    covariance = np.atleast_2d(np.cov(observed_flat))
    
    # Add small regularization to avoid singular matrix
    regularization = 1e-10 * np.trace(covariance) / (n_freq + 1)
    covariance += regularization * np.eye(n_freq + 1)
    
    # ILC weights following the template: w = (a^T C^{-1} a)^{-1} * a^T C^{-1}
    # where a is the vector of ones (CMB has same amplitude at all frequencies)
    a_matrix = np.ones(n_freq + 1)
    
    try:
        # Compute inverse covariance matrix
        inv_cov = np.linalg.inv(covariance)
        
        # ILC weights: w = (a^T C^{-1} a)^{-1} * a^T C^{-1}
        denominator = np.dot(a_matrix.T, np.dot(inv_cov, a_matrix))
        weights = np.dot(a_matrix.T, inv_cov) / denominator
        
        # Weights should sum to ~1.0 for proper CMB preservation
        
    except np.linalg.LinAlgError:
        print("Warning: Singular covariance matrix, using equal weights")
        weights = np.ones(n_freq + 1) / (n_freq + 1)
    
    # Cleaned CMB map: linear combo of frequency maps and UNet prediction
    # CMB_clean = ILC_w[0] * cmb_fg_maps[0] + ILC_w[1] * cmb_fg_maps[1] + ... + ILC_w[n_freq] * unet_prediction
    ilc_cmb = np.zeros((height, width))
    for i in range(n_freq):
        ilc_cmb += weights[i] * observed_patches[i]
    ilc_cmb += weights[n_freq] * unet_cmb_prediction
    
    # Reconstruct foregrounds by subtracting ILC CMB from observed signal
    # For each frequency: foreground = observed - ILC_CMB
    ilc_foregrounds = np.zeros((n_freq, height, width))
    for i in range(n_freq):
        ilc_foregrounds[i] = observed_patches[i] - ilc_cmb
    
    # Reconstruct UNet prediction by subtracting ILC CMB from UNet prediction
    ilc_unet = unet_cmb_prediction - ilc_cmb
    
    return ilc_cmb, ilc_foregrounds, ilc_unet, weights

def apply_ilc_to_all_patches(freq_files, cmb_patch_file, output_dir):
    """
    Apply ILC to all patches across all frequencies.
    
    Parameters:
    -----------
    freq_files : dict
        Dictionary mapping frequency to file path
    cmb_patch_file : str
        Path to primary CMB patch file
    output_dir : str
        Directory to save ILC results
    """
    print("="*80)
    print("APPLYING ILC TO MULTI-FREQUENCY PATCHES")
    print("="*80)
    
    # Load primary CMB patch
    print(f"Loading primary CMB patch from: {cmb_patch_file}")
    cmb_patch = np.load(cmb_patch_file)
    print(f"CMB patch shape: {cmb_patch.shape}")
    
    # Load all frequency patches
    freq_patches = {}
    n_patches = None
    
    frequencies = sorted(freq_files.keys())
    print(f"Processing frequencies: {frequencies}")
    
    for freq in frequencies:
        patches = load_patch_data(freq_files[freq])
        freq_patches[freq] = patches
        
        if n_patches is None:
            n_patches = patches.shape[0]
        else:
            assert patches.shape[0] == n_patches, f"Inconsistent number of patches: {patches.shape[0]} vs {n_patches}"
    
    print(f"Total patches to process: {n_patches}")
    
    # Initialize output arrays
    ilc_cmb_patches = np.zeros((n_patches, cmb_patch.shape[0], cmb_patch.shape[1]), dtype=np.float32)
    ilc_foreground_patches = np.zeros((n_patches, len(frequencies), cmb_patch.shape[0], cmb_patch.shape[1]), dtype=np.float32)
    ilc_weights = np.zeros((n_patches, len(frequencies)), dtype=np.float32)
    
    # Process each patch
    print(f"\nProcessing {n_patches} patches...")
    start_time = time.time()
    
    for patch_idx in tqdm(range(n_patches), desc="Applying ILC"):
        # Extract patches for this spatial location across all frequencies
        freq_patch_data = np.array([freq_patches[freq][patch_idx] for freq in frequencies])
        
        # Apply ILC to this patch
        ilc_cmb, ilc_fg, weights = apply_ilc_to_single_patch(freq_patch_data, cmb_patch)
        
        # Store results
        ilc_cmb_patches[patch_idx] = ilc_cmb
        ilc_foreground_patches[patch_idx] = ilc_fg
        ilc_weights[patch_idx] = weights
    
    total_time = time.time() - start_time
    print(f"ILC processing completed in {total_time:.2f} seconds")
    print(f"Average time per patch: {total_time/n_patches:.3f} seconds")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    # Save ILC-reconstructed CMB patches
    cmb_output_file = os.path.join(output_dir, "ilc_reconstructed_cmb_patches.npy")
    np.save(cmb_output_file, ilc_cmb_patches)
    print(f"Saved ILC CMB patches: {cmb_output_file}")
    
    # Save ILC-reconstructed foreground patches
    fg_output_file = os.path.join(output_dir, "ilc_reconstructed_foreground_patches.npy")
    np.save(fg_output_file, ilc_foreground_patches)
    print(f"Saved ILC foreground patches: {fg_output_file}")
    
    # Save ILC weights
    weights_output_file = os.path.join(output_dir, "ilc_weights.npy")
    np.save(weights_output_file, ilc_weights)
    print(f"Saved ILC weights: {weights_output_file}")
    
    # Print summary statistics
    print(f"\n{'='*80}")
    print("ILC PROCESSING SUMMARY")
    print(f"{'='*80}")
    print(f"Total patches processed: {n_patches}")
    print(f"Frequencies: {frequencies}")
    print(f"CMB patches shape: {ilc_cmb_patches.shape}")
    print(f"Foreground patches shape: {ilc_foreground_patches.shape}")
    print(f"Weights shape: {ilc_weights.shape}")
    
    # Print weight statistics
    print(f"\nILC Weight Statistics:")
    for i, freq in enumerate(frequencies):
        weights_freq = ilc_weights[:, i]
        print(f"  {freq} GHz: mean={weights_freq.mean():.4f}, std={weights_freq.std():.4f}, range=[{weights_freq.min():.4f}, {weights_freq.max():.4f}]")
    
    # Print CMB reconstruction statistics
    print(f"\nCMB Reconstruction Statistics:")
    print(f"  Mean: {ilc_cmb_patches.mean():.2e}")
    print(f"  Std: {ilc_cmb_patches.std():.2e}")
    print(f"  Range: [{ilc_cmb_patches.min():.2e}, {ilc_cmb_patches.max():.2e}]")
    
    print(f"\nFiles saved in: {output_dir}")
    
    # Perform power spectrum analysis
    print(f"\n{'='*80}")
    print("STARTING POWER SPECTRUM ANALYSIS")
    print(f"{'='*80}")
    
    # Create frequency patches dictionary for analysis
    freq_patches_dict = {}
    for freq in frequencies:
        freq_patches_dict[freq] = freq_patches[freq]
    
    # Run power spectrum analysis
    ell_array, cmb_mean, fg_mean, theory_spectrum = analyze_power_spectra(
        ilc_cmb_patches, ilc_foreground_patches, freq_patches_dict, 
        cmb_patch, output_dir, n_samples=20
    )
    
    print(f"\n{'='*80}")
    print("POWER SPECTRUM ANALYSIS COMPLETED")
    print(f"{'='*80}")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Apply ILC to multi-frequency dust filament patches",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default file paths (recommended)
  python apply_ilc_to_patches.py --cmb primary_cmb_bmode_patch.npy --output ./ilc_results/
  
  # Use custom file paths
  python apply_ilc_to_patches.py --freq95 /path/to/95GHz.npy \\
                                 --freq145 /path/to/145GHz.npy \\
                                 --freq220 /path/to/220GHz.npy \\
                                 --freq270 /path/to/270GHz.npy \\
                                 --cmb primary_cmb_bmode_patch.npy \\
                                 --output ./ilc_results/
        """
    )
    
    parser.add_argument('--freq95', type=str, 
                       default='/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/sim1-150_freq95_all_patches.npy',
                       help='Path to 95 GHz patches file')
    parser.add_argument('--freq145', type=str, 
                       default='/tigress/hshao/DustFilaments_data/concatenated_patches/sim1-150_freq145_all_patches.npy',
                       help='Path to 145 GHz patches file')
    parser.add_argument('--freq220', type=str, 
                       default='/tigress/hshao/DustFilaments_data/concatenated_patches/sim1-150_freq220_all_patches.npy',
                       help='Path to 220 GHz patches file')
    parser.add_argument('--freq270', type=str, 
                       default='/tigress/hshao/DustFilaments_data/concatenated_patches/sim1-150_freq270_all_patches.npy',
                       help='Path to 270 GHz patches file')
    parser.add_argument('--cmb', type=str, 
                       default='/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/primary_cmb_bmode_patch.npy',
                       help='Path to primary CMB patch file')
    parser.add_argument('--output', type=str, required=True, help='Output directory for ILC results')
    
    return parser.parse_args()

def main():
    """Main function."""
    args = parse_arguments()
    
    # Build frequency files dictionary
    freq_files = {}
    if args.freq95:
        freq_files[95] = args.freq95
    if args.freq145:
        freq_files[145] = args.freq145
    if args.freq220:
        freq_files[220] = args.freq220
    if args.freq270:
        freq_files[270] = args.freq270
    
    if len(freq_files) < 2:
        print("Error: Need at least 2 frequency channels for ILC")
        sys.exit(1)
    
    print(f"Processing {len(freq_files)} frequency channels: {sorted(freq_files.keys())}")
    
    # Apply ILC
    apply_ilc_to_all_patches(freq_files, args.cmb, args.output)

if __name__ == "__main__":
    main()
