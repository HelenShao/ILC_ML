#!/usr/bin/env python3
"""
Script to load and plot the mean cross spectrum with shaded error bounds.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

import sys, os
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
from common_imports import *
from cmb_tools_main import *

import matplotlib as mpl
mpl.rcParams['text.usetex'] = False  # Disable LaTeX

# Set global font sizes
plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 20,
    'axes.labelsize': 20,   
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 20,
    'figure.titlesize': 24
})

def find_data_files(data_dir, dataset_split='test'):
    """
    Find the cross spectrum data files in the directory.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the data files
    dataset_split : str
        Dataset split (test, train, val)
        
    Returns:
    --------
    dict : Dictionary with file paths for each data type
    """
    
    # List all files in the directory
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")
    
    files = os.listdir(data_dir)
    print(f"Found {len(files)} files in {data_dir}")
    
    # Define possible file patterns
    patterns = {
        'ell': ['ell_array', 'ell', 'multipole'],
        'mean': ['mean_cross_spectrum', 'mean_spectrum', 'cross_spectrum'],
        'upper': ['upper_1sigma_band', 'upper_percentile_band', 'upper_bound'],
        'lower': ['lower_1sigma_band', 'lower_percentile_band', 'lower_bound']
    }
    
    # Find files for each data type
    found_files = {}
    suffix = f"_{dataset_split}"
    
    for data_type, pattern_list in patterns.items():
        found_file = None
        
        # First try with dataset suffix
        for pattern in pattern_list:
            filename = f"{pattern}{suffix}.txt"
            filepath = os.path.join(data_dir, filename)
            if os.path.exists(filepath):
                found_file = filepath
                break
        
        # If not found with suffix, try without suffix
        if found_file is None:
            for pattern in pattern_list:
                filename = f"{pattern}.txt"
                filepath = os.path.join(data_dir, filename)
                if os.path.exists(filepath):
                    found_file = filepath
                    break
        
        if found_file is None:
            raise FileNotFoundError(f"Could not find {data_type} file for dataset '{dataset_split}'")
        
        found_files[data_type] = found_file
        print(f"Found {data_type} file: {os.path.basename(found_file)}")
    
    return found_files

def load_data(data_dir, dataset_split='test'):
    """
    Load the cross spectrum data from files.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the data files
    dataset_split : str
        Dataset split (test, train, val)
        
    Returns:
    --------
    ell : numpy.ndarray
        Multipole values
    mean_spectrum : numpy.ndarray
        Mean cross spectrum values
    upper_bound : numpy.ndarray
        Upper 1-sigma bound
    lower_bound : numpy.ndarray
        Lower 1-sigma bound
    """
    
    # Find the data files
    files = find_data_files(data_dir, dataset_split)
    
    # Load data
    print(f"Loading data from {data_dir}...")
    ell = np.loadtxt(files['ell'], comments='#')
    mean_spectrum = np.loadtxt(files['mean'], comments='#')
    upper_bound = np.loadtxt(files['upper'], comments='#')
    lower_bound = np.loadtxt(files['lower'], comments='#')
    
    # Clip values to ensure they don't exceed 1.0 for normalized cross spectra
    mean_spectrum = np.clip(mean_spectrum, None, 1.0)
    upper_bound = np.clip(upper_bound, None, 1.0)
    lower_bound = np.clip(lower_bound, None, 1.0)
    
    # Validate data consistency
    if not (len(ell) == len(mean_spectrum) == len(upper_bound) == len(lower_bound)):
        raise ValueError("All data arrays must have the same length")
    
    print(f"Loaded {len(ell)} data points")
    print(f"Ell range: {ell[0]:.1f} to {ell[-1]:.1f}")
    
    return ell, mean_spectrum, upper_bound, lower_bound

def plot_cross_spectrum(ell, mean_spectrum, upper_bound, lower_bound, 
                       dataset_split='test', save_path=None, show_plot=True,
                       color='blue', alpha=0.3, linewidth=2):
    """
    Plot the cross spectrum with shaded error bounds.
    
    Parameters:
    -----------
    ell : numpy.ndarray
        Multipole values
    mean_spectrum : numpy.ndarray
        Mean cross spectrum values
    upper_bound : numpy.ndarray
        Upper 1-sigma bound
    lower_bound : numpy.ndarray
        Lower 1-sigma bound
    dataset_split : str
        Dataset split name for title
    save_path : str, optional
        Path to save the plot
    show_plot : bool
        Whether to display the plot
    color : str
        Color for the plot
    alpha : float
        Alpha value for shaded region
    linewidth : int
        Line width for the mean curve
    """
    
    # Create the shaded region
    plt.fill_between(ell, lower_bound, upper_bound, 
                     alpha=alpha, color=color)
    
    # Plot the mean curve
    plt.plot(ell, mean_spectrum, color=color, linewidth=linewidth, 
             label=f'{dataset_split.capitalize()}')

def plot_single_dataset(ell, mean_spectrum, upper_bound, lower_bound, 
                       dataset_split='test', save_path=None, show_plot=True):
    """
    Plot a single dataset cross spectrum with shaded error bounds.
    
    Parameters:
    -----------
    ell : numpy.ndarray
        Multipole values
    mean_spectrum : numpy.ndarray
        Mean cross spectrum values
    upper_bound : numpy.ndarray
        Upper 1-sigma bound
    lower_bound : numpy.ndarray
        Lower 1-sigma bound
    dataset_split : str
        Dataset split name for title
    save_path : str, optional
        Path to save the plot
    show_plot : bool
        Whether to display the plot
    """
    
    # Set up the plot
    plt.figure(figsize=(14, 6))
    
    # Plot the data
    plot_cross_spectrum(ell, mean_spectrum, upper_bound, lower_bound, 
                       dataset_split=dataset_split, color='blue')
    
    # Customize the plot
    plt.xlabel('Multipole ℓ')
    plt.ylabel('Normalized Cross Power Spectrum')
    plt.title(f'Mean Cross Spectrum - {dataset_split.capitalize()} Dataset')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Set axis limits with some padding
    x_padding = (ell[-1] - ell[0]) * 0.05
    plt.xlim(ell[0] - x_padding, ell[-1] + x_padding)
    plt.ylim(-0.1, 1.0)
    
    # Add some statistics to the plot
    stats_text = f'Mean: {np.mean(mean_spectrum):.3f}\nStd: {np.std(mean_spectrum):.3f}'
    plt.text(0.02, 0.15, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save the plot if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    # Show the plot if requested
    if show_plot:
        plt.show()
    else:
        plt.close()

def plot_all_datasets(data_dir, save_path=None, show_plot=True):
    """
    Plot all available datasets on the same plot for comparison.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the data files
    save_path : str, optional
        Path to save the plot
    show_plot : bool
        Whether to display the plot
    """
    
    # Detect available splits
    available_splits = detect_available_splits(data_dir)
    if not available_splits:
        raise ValueError(f"No dataset splits found in {data_dir}")
    
    print(f"Found datasets: {available_splits}")
    
    # Define colors for different datasets
    colors = {
        'train': 'blue',
        'val': 'green', 
        'validation': 'green',
        'test': 'red'
    }
    
    # Set up the plot
    plt.figure(figsize=(16, 8))
    
    # Load and plot each dataset
    all_ells = []
    all_means = []
    
    for split in available_splits:
        try:
            # Load data for this split
            ell, mean_spectrum, upper_bound, lower_bound = load_data(data_dir, split)
            
            # Store for axis limits
            all_ells.extend([ell[0], ell[-1]])
            all_means.extend([np.min(mean_spectrum), np.max(mean_spectrum)])
            
            # Get color for this dataset
            color = colors.get(split, 'gray')
            
            # Plot this dataset
            plot_cross_spectrum(ell, mean_spectrum, upper_bound, lower_bound,
                              dataset_split=split, color=color, alpha=0.2, linewidth=2)
            
            print(f"Plotted {split} dataset")
            
        except Exception as e:
            print(f"Warning: Could not load {split} dataset: {e}")
            continue
    
    # Customize the plot
    plt.xlabel('Multipole ℓ')
    plt.ylabel('Normalized Cross Power Spectrum')
    plt.title('Cross Spectrum Comparison - All Datasets')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Set axis limits with some padding
    if all_ells:
        x_min, x_max = min(all_ells), max(all_ells)
        x_padding = (x_max - x_min) * 0.05
        plt.xlim(x_min - x_padding, x_max + x_padding)
    plt.ylim(-0.1, 1.0)
    
    plt.tight_layout()
    
    # Save the plot if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")
    
    # Show the plot if requested
    if show_plot:
        plt.show()
    else:
        plt.close()

def plot_model_comparison(model_dirs, model_names=None, dataset_split='test', 
                         save_path=None, show_plot=True, include_philcox=True):
    """
    Plot test cross spectra from different UNet models for comparison.
    
    Parameters:
    -----------
    model_dirs : list
        List of directories containing model results
    model_names : list, optional
        List of model names for legend (if None, uses directory names)
    dataset_split : str
        Dataset split to plot (default: test)
    save_path : str, optional
        Path to save the plot
    show_plot : bool
        Whether to display the plot
    include_philcox : bool, optional
        Whether to include Philcox+18 data points (default: True)
    """
    
    if not model_dirs:
        raise ValueError("No model directories provided")
    
    # Use directory names as model names if not provided
    if model_names is None:
        model_names = [os.path.basename(os.path.normpath(d)) for d in model_dirs]
    
    if len(model_names) != len(model_dirs):
        raise ValueError("Number of model names must match number of model directories")
    
    # Define Philcox+18 data
    philcox_ell = np.array([30, 60, 75, 90, 100, 120, 135, 150, 165, 180, 200, 215, 235, 250, 270, 285])
    philcox_y = np.array([0.50, 0.20, 0.25, 0.07, 0.02, 0.12, 0.03, 0.11, 0.13, -0.08, 0.17, -0.08, -0.12, -0.22, -0.03, 0.02])
    philcox_yerr = np.array([0.24, 0.06, 0.14, 0.08, 0.07, 0.08, 0.08, 0.06, 0.04, 0.08, 0.10, 0.06, 0.06, 0.05, 0.05, 0.05])
    
    # Define colors for different models
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    # Set up the plot
    plt.figure(figsize=(16, 8))
    
    # Load and plot each model
    all_ells = []
    all_means = []
    
    for i, (model_dir, model_name) in enumerate(zip(model_dirs, model_names)):
        try:
            # Check if directory exists
            if not os.path.exists(model_dir):
                print(f"Warning: Model directory '{model_dir}' not found, skipping...")
                continue
            
            # Load data for this model
            ell, mean_spectrum, upper_bound, lower_bound = load_data(model_dir, dataset_split)
            
            # Store for axis limits
            all_ells.extend([ell[0], ell[-1]])
            all_means.extend([np.min(mean_spectrum), np.max(mean_spectrum)])
            
            # Get color for this model
            color = colors[i % len(colors)]
            
            # Plot this model
            plot_cross_spectrum(ell, mean_spectrum, upper_bound, lower_bound,
                              dataset_split=model_name, color=color, alpha=0.2, linewidth=2)
            
            print(f"Plotted {model_name} model")
            
        except Exception as e:
            print(f"Warning: Could not load {model_name} model: {e}")
            continue
    
    # Add Philcox+18 data points if requested
    if include_philcox:
        # Truncate Philcox data to model ell range
        if all_ells:
            max_model_ell = max(all_ells)
            mask = philcox_ell <= max_model_ell
            philcox_ell_truncated = philcox_ell[mask]
            philcox_y_truncated = philcox_y[mask]
            philcox_yerr_truncated = philcox_yerr[mask]
        else:
            # If no model data, use all Philcox data
            philcox_ell_truncated = philcox_ell
            philcox_y_truncated = philcox_y
            philcox_yerr_truncated = philcox_yerr
        
        plt.errorbar(philcox_ell_truncated, philcox_y_truncated, yerr=philcox_yerr_truncated, 
                    fmt='ko', markersize=6, capsize=3, capthick=1, 
                    elinewidth=1, label='Philcox+18', zorder=10)
        print(f"Added {len(philcox_ell_truncated)} Philcox+18 data points (truncated to model range)")
        
        # Update axis limits to include truncated Philcox data
        if len(philcox_ell_truncated) > 0:
            all_ells.extend([philcox_ell_truncated[0], philcox_ell_truncated[-1]])
            all_means.extend([np.min(philcox_y_truncated - philcox_yerr_truncated), np.max(philcox_y_truncated + philcox_yerr_truncated)])
    
    # Customize the plot
    plt.xlabel('Multipole ℓ')
    plt.ylabel('Normalized Cross Power Spectrum')
    plt.title(f'Cross Spectrum Comparison - {dataset_split.capitalize()} Dataset')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Set axis limits with some padding
    if all_ells:
        x_min, x_max = min(all_ells), max(all_ells)
        x_padding = (x_max - x_min) * 0.05
        plt.xlim(x_min - x_padding, x_max + x_padding)
    
    # Set y-axis limits to accommodate negative values if Philcox data is included
    if include_philcox and all_means:
        y_min, y_max = min(all_means), max(all_means)
        y_padding = (y_max - y_min) * 0.1
        plt.ylim(y_min - y_padding, y_max + y_padding)
    else:
        plt.ylim(-0.1, 1.0)
    
    plt.tight_layout()
    
    # Save the plot if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to: {save_path}")
    
    # Show the plot if requested
    if show_plot:
        plt.show()
    else:
        plt.close()

def detect_available_splits(data_dir):
    """
    Automatically detect available dataset splits in the directory.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the data files
        
    Returns:
    --------
    list : List of available dataset splits
    """
    
    if not os.path.exists(data_dir):
        return []
    
    files = os.listdir(data_dir)
    splits = set()
    
    # Look for files with dataset suffixes
    for file in files:
        if file.endswith('.txt'):
            # Extract suffix from filename
            parts = file.replace('.txt', '').split('_')
            if len(parts) > 1:
                # Check if the last part looks like a dataset split
                last_part = parts[-1]
                if last_part in ['test', 'train', 'val', 'validation']:
                    splits.add(last_part)
    
    return sorted(list(splits))

def main():
    """Main function to run the plotting script."""
    
    parser = argparse.ArgumentParser(description='Plot cross spectrum with error bounds')
    parser.add_argument('--data_dir', type=str, 
                       default='experiment_full_dataset/results_DustFilaments',
                       help='Directory containing the data files')
    parser.add_argument('--dataset_split', type=str, default='test',
                       help='Dataset split to plot (default: test)')
    parser.add_argument('--save_path', type=str, default=None,
                       help='Path to save the plot (optional)')
    parser.add_argument('--no_show', action='store_true',
                       help='Do not display the plot (useful for batch processing)')
    parser.add_argument('--list_splits', action='store_true',
                       help='List available dataset splits and exit')
    parser.add_argument('--all_datasets', action='store_true',
                       help='Plot all available datasets on the same plot for comparison')
    parser.add_argument('--model_dirs', nargs='+', type=str,
                       help='List of model directories to compare (for model comparison)')
    parser.add_argument('--model_names', nargs='+', type=str,
                       help='List of model names for legend (optional, for model comparison)')
    parser.add_argument('--compare_models', action='store_true',
                       help='Compare test cross spectra from different UNet models')
    parser.add_argument('--no_philcox', action='store_true',
                       help='Do not include Philcox+18 data points in model comparison')
    
    args = parser.parse_args()
    
    try:
        # Check if user wants to list available splits
        if args.list_splits:
            available_splits = detect_available_splits(args.data_dir)
            if available_splits:
                print(f"Available dataset splits in {args.data_dir}:")
                for split in available_splits:
                    print(f"  - {split}")
            else:
                print(f"No dataset splits found in {args.data_dir}")
            return 0
        
        # Handle model comparison
        if args.compare_models:
            if not args.model_dirs:
                print("Error: --model_dirs must be specified for model comparison")
                return 1
            
            # Generate default save path if not provided
            if args.save_path is None:
                args.save_path = 'cross_spectrum_model_comparison.png'
            
            # Plot model comparison
            plot_model_comparison(
                model_dirs=args.model_dirs,
                model_names=args.model_names,
                dataset_split=args.dataset_split,
                save_path=args.save_path,
                show_plot=not args.no_show,
                include_philcox=not args.no_philcox
            )
            
            print("Model comparison plotting completed successfully!")
            return 0
        
        # Check if data directory exists (for single dataset or all datasets)
        if not os.path.exists(args.data_dir):
            print(f"Error: Data directory '{args.data_dir}' not found.")
            return 1
        
        # Handle plotting all datasets
        if args.all_datasets:
            # Generate default save path if not provided
            if args.save_path is None:
                args.save_path = os.path.join(
                    args.data_dir, 
                    'cross_spectrum_comparison_all_datasets.png'
                )
            
            # Plot all datasets
            plot_all_datasets(
                data_dir=args.data_dir,
                save_path=args.save_path,
                show_plot=not args.no_show
            )
            
            print("Comparison plotting completed successfully!")
            return 0
        
        # Handle single dataset plotting
        # Load the data
        ell, mean_spectrum, upper_bound, lower_bound = load_data(
            args.data_dir, args.dataset_split
        )
        
        # Generate default save path if not provided
        if args.save_path is None:
            args.save_path = os.path.join(
                args.data_dir, 
                f'cross_spectrum_plot_{args.dataset_split}.png'
            )
        
        # Create the plot
        plot_single_dataset(
            ell, mean_spectrum, upper_bound, lower_bound,
            dataset_split=args.dataset_split,
            save_path=args.save_path,
            show_plot=not args.no_show
        )
        
        print("Plotting completed successfully!")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nAvailable dataset splits:")
        available_splits = detect_available_splits(args.data_dir)
        if available_splits:
            for split in available_splits:
                print(f"  - {split}")
        else:
            print("  None found")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 