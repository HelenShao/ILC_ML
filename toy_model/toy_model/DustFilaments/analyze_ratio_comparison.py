#!/usr/bin/env python3
"""
Analyze cross-power spectra across different foreground-to-CMB ratio values.
Creates comparison plots showing mean ± std for each method and ratio.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import glob

def load_cross_power_data(base_dir, ratio_values):
    """
    Load cross-power spectra data for all ratios.
    
    Args:
        base_dir (str): Base directory containing ratio subdirectories
        ratio_values (list): List of ratio values to analyze
    
    Returns:
        dict: Dictionary containing data for each ratio and method
    """
    
    data = {}
    
    for ratio in ratio_values:
        ratio_dir = os.path.join(base_dir, f'unet_ilc_comparison_test_ratio_{ratio}')
        
        if not os.path.exists(ratio_dir):
            print(f"Warning: Directory not found: {ratio_dir}")
            continue
            
        print(f"Loading data for ratio {ratio}...")
        
        # Load cross-power spectra files
        ilc_file = os.path.join(ratio_dir, 'ilc_cross_power_spectra.npy')
        unet_file = os.path.join(ratio_dir, 'unet_cross_power_spectra.npy')
        uncleaned_file = os.path.join(ratio_dir, 'uncleaned_cross_power_spectra.npy')
        ell_file = os.path.join(ratio_dir, 'ell_arrays.npy')
        indices_file = os.path.join(ratio_dir, 'patch_indices.npy')
        
        try:
            # Load data
            ilc_spectra = np.load(ilc_file)
            unet_spectra = np.load(unet_file)
            uncleaned_spectra = np.load(uncleaned_file)
            ell_arrays = np.load(ell_file)
            patch_indices = np.load(indices_file)
            
            # Store in data structure
            data[ratio] = {
                'ilc_spectra': ilc_spectra,
                'unet_spectra': unet_spectra,
                'uncleaned_spectra': uncleaned_spectra,
                'ell_arrays': ell_arrays,
                'patch_indices': patch_indices,
                'n_patches': len(patch_indices)
            }
            
            print(f"  ✓ Loaded {len(patch_indices)} patches for ratio {ratio}")
            print(f"  ✓ Spectra shape: {ilc_spectra.shape}")
            
        except Exception as e:
            print(f"  ✗ Error loading ratio {ratio}: {e}")
            continue
    
    return data

def compute_statistics(spectra_array):
    """
    Compute mean and standard deviation across patches.
    
    Args:
        spectra_array (np.array): Shape (n_patches, n_ell_bins)
    
    Returns:
        tuple: (mean_spectrum, std_spectrum)
    """
    mean_spectrum = np.mean(spectra_array, axis=0)
    std_spectrum = np.std(spectra_array, axis=0)
    return mean_spectrum, std_spectrum

def create_comparison_plots(data, output_dir):
    """
    Create comparison plots for all ratios and methods.
    
    Args:
        data (dict): Data dictionary from load_cross_power_data
        output_dir (str): Output directory for plots
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    ratios = sorted(data.keys())
    methods = ['ilc', 'unet', 'uncleaned']
    method_labels = ['ILC', 'UNet', 'Uncleaned 220GHz']
    method_colors = ['blue', 'red', 'black']
    
    # Get ell values (same for all patches and ratios)
    ell_values = data[ratios[0]]['ell_arrays'][0]  # First patch, first ratio
    
    print(f"\nCreating comparison plots...")
    print(f"Ell values: {ell_values}")
    print(f"Ratios: {ratios}")
    
    # Create individual plots for each method
    for method, label, color in zip(methods, method_labels, method_colors):
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        for ratio in ratios:
            spectra_array = data[ratio][f'{method}_spectra']
            mean_spectrum, std_spectrum = compute_statistics(spectra_array)
            
            # Plot mean curve with markers
            ax.plot(ell_values, mean_spectrum, 'o-', linewidth=2, markersize=6,
                   label=f'Ratio {ratio} (N={data[ratio]["n_patches"]})',
                   color=color, alpha=0.8)
            
            # Add error bands
            ax.fill_between(ell_values, mean_spectrum - std_spectrum, 
                           mean_spectrum + std_spectrum, alpha=0.2, color=color)
        
        # Formatting
        ax.set_xlabel(r'$\ell$ (Multipole)', fontsize=12)
        ax.set_ylabel('Normalized Cross Power', fontsize=12)
        ax.set_title(f'{label} Cross-Power Spectra Comparison\n(Mean ± 1σ across different FG/CMB ratios)', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(min(ell_values)-10, max(ell_values)+10)
        
        # Set y-axis limits to show all curves clearly
        all_means = []
        all_stds = []
        for ratio in ratios:
            spectra_array = data[ratio][f'{method}_spectra']
            mean_spectrum, std_spectrum = compute_statistics(spectra_array)
            all_means.extend(mean_spectrum)
            all_stds.extend(std_spectrum)
        
        y_min = min(all_means) - max(all_stds) - 0.1
        y_max = max(all_means) + max(all_stds) + 0.1
        ax.set_ylim(y_min, y_max)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(output_dir, f'{method}_cross_power_comparison.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved {label} comparison plot: {plot_file}")
    
    # Create combined plot with all methods and ratios
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, (method, label, color) in enumerate(zip(methods, method_labels, method_colors)):
        ax = axes[idx]
        
        for ratio in ratios:
            spectra_array = data[ratio][f'{method}_spectra']
            mean_spectrum, std_spectrum = compute_statistics(spectra_array)
            
            # Plot mean curve with markers
            ax.plot(ell_values, mean_spectrum, 'o-', linewidth=2, markersize=4,
                   label=f'Ratio {ratio} (N={data[ratio]["n_patches"]})',
                   alpha=0.8)
            
            # Add error bands
            ax.fill_between(ell_values, mean_spectrum - std_spectrum, 
                           mean_spectrum + std_spectrum, alpha=0.2)
        
        # Formatting
        ax.set_xlabel(r'$\ell$ (Multipole)', fontsize=12)
        ax.set_ylabel('Normalized Cross Power', fontsize=12)
        ax.set_title(f'{label}', fontsize=14)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(min(ell_values)-10, max(ell_values)+10)
        
        # Set y-axis limits
        all_means = []
        all_stds = []
        for ratio in ratios:
            spectra_array = data[ratio][f'{method}_spectra']
            mean_spectrum, std_spectrum = compute_statistics(spectra_array)
            all_means.extend(mean_spectrum)
            all_stds.extend(std_spectrum)
        
        y_min = min(all_means) - max(all_stds) - 0.1
        y_max = max(all_means) + max(all_stds) + 0.1
        ax.set_ylim(y_min, y_max)
    
    plt.suptitle('Cross-Power Spectra Comparison Across FG/CMB Ratios\n(Mean ± 1σ)', fontsize=16)
    plt.tight_layout()
    
    # Save combined plot
    combined_file = os.path.join(output_dir, 'all_methods_comparison.png')
    plt.savefig(combined_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved combined comparison plot: {combined_file}")

def print_summary_statistics(data):
    """
    Print summary statistics for each ratio and method.
    
    Args:
        data (dict): Data dictionary from load_cross_power_data
    """
    
    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS")
    print(f"{'='*80}")
    
    ratios = sorted(data.keys())
    
    for ratio in ratios:
        print(f"\nRatio {ratio} (FG/CMB = {ratio}):")
        print(f"  Number of qualifying patches: {data[ratio]['n_patches']}")
        
        for method in ['ilc', 'unet', 'uncleaned']:
            spectra_array = data[ratio][f'{method}_spectra']
            mean_spectrum, std_spectrum = compute_statistics(spectra_array)
            
            print(f"  {method.upper()}:")
            print(f"    Mean cross-power: {np.mean(mean_spectrum):.4f} ± {np.mean(std_spectrum):.4f}")
            print(f"    Range: [{np.min(mean_spectrum):.4f}, {np.max(mean_spectrum):.4f}]")

def main():
    """Main function to analyze ratio comparison data."""
    
    # Configuration
    base_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/multi_freq_ilc_analysis"
    ratio_values = [1.0, 2.0, 5.0, 10.0]
    output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/multi_freq_ilc_analysis/ratio_comparison_analysis"
    
    print("="*80)
    print("CROSS-POWER SPECTRA RATIO COMPARISON ANALYSIS")
    print("="*80)
    print(f"Base directory: {base_dir}")
    print(f"Ratio values: {ratio_values}")
    print(f"Output directory: {output_dir}")
    
    # Load data
    data = load_cross_power_data(base_dir, ratio_values)
    
    if not data:
        print("No data loaded. Exiting.")
        return
    
    # Print summary statistics
    print_summary_statistics(data)
    
    # Create comparison plots
    create_comparison_plots(data, output_dir)
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETED")
    print(f"{'='*80}")
    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
