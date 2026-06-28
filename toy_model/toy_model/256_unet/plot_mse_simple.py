import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

def extract_metrics_from_file(file_path):
    """Extract MSE and correlation metrics from a metrics file."""
    # Extract experiment number from the filename
    filename = os.path.basename(file_path)
    experiment_num = int(re.search(r'metrics_(\d+)\.txt', filename).group(1))
    
    with open(file_path, 'r') as f:
        content = f.read()
        
        # Extract MSE values - using exact patterns matched to the file format
        train_mse_match = re.search(r'TRAIN SET METRICS:\nMSE: ([\d\.]+)', content)
        val_mse_match = re.search(r'VAL SET METRICS:\nMSE: ([\d\.]+)', content)
        test_mse_match = re.search(r'TEST SET METRICS:\nMSE: ([\d\.]+)', content)
        
        # Extract correlation values - using exact patterns matched to the file format
        train_corr_match = re.search(r'TRAIN SET METRICS:\nMSE: [\d\.]+\nCorrelation: ([\d\.]+)', content)
        val_corr_match = re.search(r'VAL SET METRICS:\nMSE: [\d\.]+\nCorrelation: ([\d\.]+)', content)
        test_corr_match = re.search(r'TEST SET METRICS:\nMSE: [\d\.]+\nCorrelation: ([\d\.]+)', content)
        
        train_mse = float(train_mse_match.group(1)) if train_mse_match else None
        val_mse = float(val_mse_match.group(1)) if val_mse_match else None
        test_mse = float(test_mse_match.group(1)) if test_mse_match else None
        
        train_corr = float(train_corr_match.group(1)) if train_corr_match else None
        val_corr = float(val_corr_match.group(1)) if val_corr_match else None
        test_corr = float(test_corr_match.group(1)) if test_corr_match else None
    
    print(f"File: {filename}, Patches: {experiment_num}")
    print(f"  Train MSE: {train_mse}, Corr: {train_corr}")
    print(f"  Val MSE: {val_mse}, Corr: {val_corr}")
    print(f"  Test MSE: {test_mse}, Corr: {test_corr}")
    
    return {
        'patches': experiment_num,
        'train_mse': train_mse,
        'val_mse': val_mse,
        'test_mse': test_mse,
        'train_corr': train_corr,
        'val_corr': val_corr,
        'test_corr': test_corr
    }

def plot_mse(data, output_path):
    """Create MSE plot from extracted data."""
    # Sort data by number of patches
    data.sort(key=lambda x: x['patches'])
    
    # Prepare plotting data
    patches = [d['patches'] for d in data]
    train_mse = [d['train_mse'] for d in data]
    val_mse = [d['val_mse'] for d in data]
    test_mse = [d['test_mse'] for d in data]
    
    # Create the plot
    plt.figure(figsize=(12, 8))  # Larger figure size
    
    # Increase font size for all text
    plt.rcParams.update({'font.size': 14})
    
    # Plot data points with clear markers and lines
    plt.plot(patches, train_mse, 'bo-', markersize=10, label='Train MSE')
    plt.plot(patches, val_mse, 'rs-', markersize=10, label='Validation MSE')
    plt.plot(patches, test_mse, 'g^-', markersize=10, label='Test MSE')
    
    # Calculate y-axis range for better positioning
    y_values = [v for v in train_mse + val_mse + test_mse if v is not None]
    if y_values:
        y_min, y_max = min(y_values), max(y_values)
        y_range = y_max - y_min
    else:
        y_range = 0
    
    # Add data labels with 3 decimal places
    # Position labels with vertical offsets to ensure no overlap
    for i, p in enumerate(patches):
        # Train label positioned below the point
        plt.text(p, train_mse[i] - y_range * 0.03, f'{train_mse[i]:.3f}', 
                ha='center', va='top', fontsize=12, 
                color='blue', fontweight='bold')
        
        # Validation label positioned slightly higher and slightly to the right
        # Use more moderate offsets
        x_offset = 0.01 * p  # Smaller horizontal offset
        plt.text(p + x_offset, val_mse[i] + y_range * 0.02, f'{val_mse[i]:.3f}', 
                ha='left', va='bottom', fontsize=12, 
                color='red', fontweight='bold')
        
        # Test label positioned well below the point
        plt.text(p, test_mse[i] - y_range * 0.03, f'{test_mse[i]:.3f}', 
                ha='center', va='top', fontsize=12, 
                color='green', fontweight='bold')
    
    # Set axis scales
    plt.xscale('log' if len(patches) > 3 else 'linear')
    
    # Set labels and title
    plt.xlabel('Number of Training Patches', fontsize=16)
    plt.ylabel('Mean Squared Error (MSE)', fontsize=16)
    plt.title('MSE Comparison Across Training Set Sizes', fontsize=18, fontweight='bold')
    
    # Customize x-axis ticks to show exact experiment sizes
    plt.xticks(patches, [str(p) for p in patches], fontsize=14)
    plt.yticks(fontsize=14)
    
    # Add grid and legend
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=14)
    
    # Add significant padding to y-axis to make room for the labels
    y_min, y_max = plt.ylim()
    plt.ylim(y_min * 0.9, y_max * 1.1)
    
    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"MSE plot saved to: {os.path.abspath(output_path)}")

def plot_correlation(data, output_path):
    """Create correlation coefficient plot from extracted data."""
    # Sort data by number of patches
    data.sort(key=lambda x: x['patches'])
    
    # Prepare plotting data
    patches = [d['patches'] for d in data]
    
    # Check if correlation data exists
    has_corr_data = any(d.get('train_corr') is not None or 
                          d.get('val_corr') is not None or 
                          d.get('test_corr') is not None for d in data)
    
    if not has_corr_data:
        print("No correlation data found in metrics files. Skipping correlation plot.")
        return
    
    # Filter out None values for plotting
    plot_data = []
    for d in data:
        plot_item = {
            'patches': d['patches'],
            'train_corr': d['train_corr'] if d.get('train_corr') is not None else np.nan,
            'val_corr': d['val_corr'] if d.get('val_corr') is not None else np.nan,
            'test_corr': d['test_corr'] if d.get('test_corr') is not None else np.nan
        }
        plot_data.append(plot_item)
    
    patches = [d['patches'] for d in plot_data]
    train_corr = [d['train_corr'] for d in plot_data]
    val_corr = [d['val_corr'] for d in plot_data]
    test_corr = [d['test_corr'] for d in plot_data]
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Increase font size for all text
    plt.rcParams.update({'font.size': 14})
    
    # Plot data points with clear markers and lines
    plt.plot(patches, train_corr, 'bo-', markersize=10, label='Train Correlation')
    plt.plot(patches, val_corr, 'rs-', markersize=10, label='Validation Correlation')
    plt.plot(patches, test_corr, 'g^-', markersize=10, label='Test Correlation')
    
    # Calculate y-axis range for better positioning
    y_values = [v for v in train_corr + val_corr + test_corr if not np.isnan(v)]
    if y_values:
        y_min, y_max = min(y_values), max(y_values)
        y_range = y_max - y_min if y_max > y_min else 0.1  # Ensure non-zero range
    else:
        print("No valid correlation values to plot.")
        return
    
    # Add data labels with 3 decimal places
    for i, p in enumerate(patches):
        # Train label positioned above the point
        if not np.isnan(train_corr[i]):
            plt.text(p, train_corr[i] + y_range * 0.03, f'{train_corr[i]:.3f}', 
                    ha='center', va='bottom', fontsize=12, 
                    color='blue', fontweight='bold')
        
        # Validation label positioned slightly higher and slightly to the right
        if not np.isnan(val_corr[i]):
            x_offset = 0.01 * p
            plt.text(p + x_offset, val_corr[i] + y_range * 0.02, f'{val_corr[i]:.3f}', 
                    ha='left', va='bottom', fontsize=12, 
                    color='red', fontweight='bold')
        
        # Test label positioned below the point
        if not np.isnan(test_corr[i]):
            plt.text(p, test_corr[i] - y_range * 0.03, f'{test_corr[i]:.3f}', 
                    ha='center', va='top', fontsize=12, 
                    color='green', fontweight='bold')
    
    # Set axis scales
    plt.xscale('log' if len(patches) > 3 else 'linear')
    
    # Set y-axis limits to 0-1 range with padding
    plt.ylim(0, 1.05)
    
    # Add reference line for perfect correlation
    plt.axhline(y=1.0, color='black', linestyle='--', alpha=0.3, label='Perfect Correlation')
    
    # Set labels and title
    plt.xlabel('Number of Training Patches', fontsize=16)
    plt.ylabel('Correlation Coefficient', fontsize=16)
    plt.title('Correlation Comparison Across Training Set Sizes', fontsize=18, fontweight='bold')
    
    # Customize x-axis ticks to show exact experiment sizes
    plt.xticks(patches, [str(p) for p in patches], fontsize=14)
    plt.yticks(fontsize=14)
    
    # Add grid and legend
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=14)
    
    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Correlation plot saved to: {os.path.abspath(output_path)}")

def plot_correlation_differences(data, output_path):
    """Create plot of absolute percentage differences in correlation coefficients."""
    # Sort data by number of patches
    data.sort(key=lambda x: x['patches'])
    
    # Calculate absolute percentage differences
    patches = []
    abs_corr_diffs = []
    
    for d in data:
        if d['train_corr'] is not None and d['val_corr'] is not None and d['train_corr'] != 0:
            patches.append(d['patches'])
            corr_diff = abs(((d['val_corr'] - d['train_corr']) / d['train_corr']) * 100)
            abs_corr_diffs.append(corr_diff)
    
    if not patches:
        print("No valid correlation difference data to plot.")
        return
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Increase font size for all text
    plt.rcParams.update({'font.size': 14})
    
    # Plot data points with clear markers and lines
    plt.plot(patches, abs_corr_diffs, 'mo-', markersize=10, label='Absolute Correlation Difference')
    
    # Add data labels with 2 decimal places
    for i, p in enumerate(patches):
        plt.text(p, abs_corr_diffs[i] + 0.5, f'{abs_corr_diffs[i]:.2f}%', 
                ha='center', va='bottom', fontsize=12, 
                color='magenta', fontweight='bold')
    
    # Set axis scales
    plt.xscale('log' if len(patches) > 3 else 'linear')
    
    # Set labels and title
    plt.xlabel('Number of Training Patches', fontsize=16)
    plt.ylabel('Absolute Percentage Difference (%)', fontsize=16)
    plt.title('Absolute Percentage Difference in Correlation Coefficients', fontsize=18, fontweight='bold')
    
    # Customize x-axis ticks to show exact experiment sizes
    plt.xticks(patches, [str(p) for p in patches], fontsize=14)
    plt.yticks(fontsize=14)
    
    # Add grid and legend
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=14)
    
    # Add padding to y-axis to make room for labels
    y_min, y_max = plt.ylim()
    plt.ylim(y_min, y_max * 1.1)
    
    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Correlation differences plot saved to: {os.path.abspath(output_path)}")

def main():
    # Find all experiment directories that don't end with "_og"
    experiment_dirs = []
    for dir_path in glob.glob('experiment_*'):
        if not dir_path.endswith('_og'):
            experiment_dirs.append(dir_path)
    
    if not experiment_dirs:
        print("No experiment directories found (excluding those ending with '_og')!")
        return
    
    print(f"Found {len(experiment_dirs)} experiment directories (excluding ones with '_og'):")
    for dir_path in experiment_dirs:
        print(f"  - {dir_path}")
    
    # Find metrics files from those directories
    metrics_files = []
    for dir_path in experiment_dirs:
        metrics_path = os.path.join(dir_path, f"metrics_{os.path.basename(dir_path).split('_')[1]}.txt")
        if os.path.exists(metrics_path):
            metrics_files.append(metrics_path)
    
    if not metrics_files:
        print("No metrics files found!")
        return
    
    print(f"Found {len(metrics_files)} metrics files:")
    for file_path in metrics_files:
        print(f"  - {file_path}")
    
    # Extract data from each file
    data = []
    for file in metrics_files:
        try:
            metrics = extract_metrics_from_file(file)
            data.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    if not data:
        print("No data extracted from metrics files!")
        return
    
    # Create output directory if it doesn't exist
    output_dir = 'metric_plots'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Create both plots and save to the output directory
    try:
        mse_output_path = os.path.join(output_dir, 'mse_comparison.png')
        plot_mse(data, mse_output_path)
    except Exception as e:
        print(f"Error creating MSE plot: {e}")
    
    try:
        corr_output_path = os.path.join(output_dir, 'correlation_comparison.png')
        plot_correlation(data, corr_output_path)
    except Exception as e:
        print(f"Error creating correlation plot: {e}")
    
    try:
        corr_diff_output_path = os.path.join(output_dir, 'correlation_differences.png')
        plot_correlation_differences(data, corr_diff_output_path)
    except Exception as e:
        print(f"Error creating correlation differences plot: {e}")
    
    # Calculate and save percentage differences
    try:
        # Sort data by number of patches
        data.sort(key=lambda x: x['patches'])
        
        # Calculate percentage differences
        percent_diffs = []
        for d in data:
            patches = d['patches']
            
            # Calculate MSE percentage difference
            if d['train_mse'] is not None and d['val_mse'] is not None and d['train_mse'] != 0:
                mse_diff = ((d['val_mse'] - d['train_mse']) / d['train_mse']) * 100
            else:
                mse_diff = None
                
            # Calculate correlation percentage difference
            if d['train_corr'] is not None and d['val_corr'] is not None and d['train_corr'] != 0:
                corr_diff = ((d['val_corr'] - d['train_corr']) / d['train_corr']) * 100
            else:
                corr_diff = None
                
            percent_diffs.append({
                'patches': patches,
                'mse_diff': mse_diff,
                'corr_diff': corr_diff
            })
        
        # Save results to a text file
        diff_output_path = os.path.join(output_dir, 'metric_differences.txt')
        with open(diff_output_path, 'w') as f:
            f.write("Percentage Differences Between Validation and Training Metrics\n")
            f.write("=" * 60 + "\n\n")
            
            for diff in percent_diffs:
                f.write(f"Number of Patches: {diff['patches']}\n")
                f.write(f"MSE Difference: {diff['mse_diff']:.2f}% " if diff['mse_diff'] is not None else "MSE Difference: N/A ")
                f.write(f"(Val: {data[percent_diffs.index(diff)]['val_mse']:.3f}, Train: {data[percent_diffs.index(diff)]['train_mse']:.3f})\n")
                
                f.write(f"Correlation Difference: {diff['corr_diff']:.2f}% " if diff['corr_diff'] is not None else "Correlation Difference: N/A ")
                f.write(f"(Val: {data[percent_diffs.index(diff)]['val_corr']:.3f}, Train: {data[percent_diffs.index(diff)]['train_corr']:.3f})\n")
                f.write("-" * 60 + "\n")
        
        print(f"\nMetric differences saved to: {os.path.abspath(diff_output_path)}")
        
    except Exception as e:
        print(f"Error calculating and saving metric differences: {e}")
    
    print("="*80)
    print("Processing complete!")

if __name__ == "__main__":
    main() 