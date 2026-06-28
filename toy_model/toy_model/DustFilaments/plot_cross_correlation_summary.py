#!/usr/bin/env python3
"""
Plot summary of cross-correlation arrays from UNet-ILC comparison.

This script:
1. Loads the three cross-correlation text files
2. Computes mean and standard deviation for each method
3. Creates a plot with mean curves and ±1σ error bands
"""

import numpy as np
import matplotlib.pyplot as plt
import os

def load_cross_correlation_data(file_path):
    """Load cross-correlation data from text file."""
    print(f"Loading data from: {file_path}")
    
    # Read the file, skipping header lines
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Skip header lines (first 3 lines)
    data_lines = lines[3:]
    
    # Parse data
    patch_indices = []
    ell_arrays = []
    correlation_arrays = []
    
    for line in data_lines:
        if line.strip():  # Skip empty lines
            values = line.strip().split()
            patch_idx = int(values[0])
            ell_values = [float(x) for x in values[1:5]]  # 4 ell values
            corr_values = [float(x) for x in values[5:9]]  # 4 correlation values
            
            patch_indices.append(patch_idx)
            ell_arrays.append(ell_values)
            correlation_arrays.append(corr_values)
    
    # Convert to numpy arrays
    ell_array = np.array(ell_arrays[0])  # All patches have same ell values
    correlation_data = np.array(correlation_arrays)  # Shape: (n_patches, 4)
    
    print(f"  Loaded {len(patch_indices)} patches")
    print(f"  Ell values: {ell_array}")
    print(f"  Correlation data shape: {correlation_data.shape}")
    
    return ell_array, correlation_data

def compute_statistics(correlation_data):
    """Compute mean and standard deviation across patches."""
    mean_corr = np.mean(correlation_data, axis=0)
    std_corr = np.std(correlation_data, axis=0)
    
    return mean_corr, std_corr

def create_summary_plot(ell_array, ilc_data, unet_data, uncleaned_data, output_path):
    """Create summary plot with mean curves and error bands."""
    
    # Compute statistics for each method
    ilc_mean, ilc_std = compute_statistics(ilc_data)
    unet_mean, unet_std = compute_statistics(unet_data)
    uncleaned_mean, uncleaned_std = compute_statistics(uncleaned_data)
    
    print(f"\nStatistics Summary:")
    print(f"ILC mean: {ilc_mean}")
    print(f"ILC std: {ilc_std}")
    print(f"UNet mean: {unet_mean}")
    print(f"UNet std: {unet_std}")
    print(f"Uncleaned mean: {uncleaned_mean}")
    print(f"Uncleaned std: {uncleaned_std}")
    
    # Create the plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Plot mean curves with markers
    ax.plot(ell_array, ilc_mean, 'b-', linewidth=2, label=r'$C_{\ell}^{\rm{ILC}, B}$', 
            marker='o', markersize=6, markerfacecolor='blue', markeredgecolor='blue')
    ax.plot(ell_array, unet_mean, 'r-', linewidth=2, label=r'$C_{\ell}^{\rm{UNet}, B}$', 
            marker='o', markersize=6, markerfacecolor='red', markeredgecolor='red')
    ax.plot(ell_array, uncleaned_mean, 'k-', linewidth=2, label=r'$C_{\ell}^{\rm{Uncleaned}, B}$', 
            marker='o', markersize=6, markerfacecolor='black', markeredgecolor='black')
    
    # Add error bands (±1σ)
    ax.fill_between(ell_array, ilc_mean - ilc_std, ilc_mean + ilc_std, 
                    alpha=0.3, color='blue', label='ILC ±1σ')
    ax.fill_between(ell_array, unet_mean - unet_std, unet_mean + unet_std, 
                    alpha=0.3, color='red', label='UNet ±1σ')
    ax.fill_between(ell_array, uncleaned_mean - uncleaned_std, uncleaned_mean + uncleaned_std, 
                    alpha=0.3, color='black', label='Uncleaned ±1σ')
    
    # Formatting
    ax.set_xlabel(r'$\ell$ (Multipole)', fontsize=12)
    ax.set_ylabel('Normalized Cross Power', fontsize=12)
    ax.set_title(r'Cross-Power Spectra Summary (Mean $\pm 1\sigma$ - test set)', fontsize=14)
    ax.legend(fontsize=10, loc=(0.7, 0.6))
    ax.grid(True, alpha=0.3)
    ax.set_xlim(20, 180)
    
    # Set y-axis limits to show the data clearly
    all_means = np.concatenate([ilc_mean, unet_mean, uncleaned_mean])
    all_stds = np.concatenate([ilc_std, unet_std, uncleaned_std])
    y_min = np.min(all_means - all_stds) - 0.1
    y_max = np.max(all_means + all_stds) + 0.1
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    
    plt.show()

def main():
    """Main function to create the summary plot."""
    
    # File paths
    base_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/multi_freq_ilc_analysis/unet_ilc_comparison_test"
    
    ilc_file = os.path.join(base_dir, "ilc_cross_correlation_arrays.txt")
    unet_file = os.path.join(base_dir, "unet_cross_correlation_arrays.txt")
    uncleaned_file = os.path.join(base_dir, "uncleaned_cross_correlation_arrays.txt")
    
    # Output path
    output_path = os.path.join(base_dir, "cross_correlation_summary.png")
    
    print("="*60)
    print("CROSS-CORRELATION SUMMARY PLOT")
    print("="*60)
    
    # Load data from all three files
    ell_array, ilc_data = load_cross_correlation_data(ilc_file)
    _, unet_data = load_cross_correlation_data(unet_file)
    _, uncleaned_data = load_cross_correlation_data(uncleaned_file)
    
    # Create the summary plot
    create_summary_plot(ell_array, ilc_data, unet_data, uncleaned_data, output_path)
    
    print("\n" + "="*60)
    print("SUMMARY PLOT COMPLETED")
    print("="*60)

if __name__ == "__main__":
    main()
