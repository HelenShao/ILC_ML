import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

def extract_metrics_from_file(file_path):
    """Extract MSE and correlation metrics from a metrics file."""
    # Extract simulation number from the filename
    filename = os.path.basename(file_path)
    sims_match = re.search(r'metrics_(\d+)\.txt', filename)
    if sims_match:
        sims_num = int(sims_match.group(1))
    else:
        # Fallback: try to extract from directory name
        dir_name = os.path.basename(os.path.dirname(file_path))
        sims_match = re.search(r'DustFilaments_(\d+)', dir_name)
        if sims_match:
            sims_num = int(sims_match.group(1))
        else:
            # Default for old experiment
            sims_num = 50
    
    with open(file_path, 'r') as f:
        content = f.read()
        
        # Extract train correlation value - handle both formats
        train_corr_match = re.search(r'TRAIN SET METRICS.*?\n.*?Correlation: ([\d\.]+)', content, re.DOTALL)
        if train_corr_match:
            train_corr = float(train_corr_match.group(1))
        else:
            # Format 2: "Spatial Correlation: X.XXXXX" (for metrics_150.txt)
            train_corr_match = re.search(r'TRAIN SET METRICS.*?\n.*?Spatial Correlation: ([\d\.]+)', content, re.DOTALL)
            if train_corr_match:
                train_corr = float(train_corr_match.group(1))
            else:
                train_corr = None
        
        # Extract validation correlation value - handle both formats
        val_corr_match = re.search(r'VAL SET METRICS.*?\n.*?Correlation: ([\d\.]+)', content, re.DOTALL)
        if val_corr_match:
            val_corr = float(val_corr_match.group(1))
        else:
            # Format 2: "Spatial Correlation: X.XXXXX" (for metrics_150.txt)
            val_corr_match = re.search(r'VAL SET METRICS.*?\n.*?Spatial Correlation: ([\d\.]+)', content, re.DOTALL)
            if val_corr_match:
                val_corr = float(val_corr_match.group(1))
            else:
                val_corr = None
        
        # Extract test correlation value - handle both formats
        test_corr_match = re.search(r'TEST SET METRICS.*?\n.*?Correlation: ([\d\.]+)', content, re.DOTALL)
        if test_corr_match:
            test_corr = float(test_corr_match.group(1))
        else:
            # Format 2: "Spatial Correlation: X.XXXXX" (for metrics_150.txt)
            test_corr_match = re.search(r'TEST SET METRICS.*?\n.*?Spatial Correlation: ([\d\.]+)', content, re.DOTALL)
            if test_corr_match:
                test_corr = float(test_corr_match.group(1))
            else:
                test_corr = None
        
        # Also extract MSE for potential future use
        mse_match = re.search(r'TEST SET METRICS.*?\n.*?MSE: ([\d\.]+)', content, re.DOTALL)
        test_mse = float(mse_match.group(1)) if mse_match else None
    
    return {
        'sims': sims_num,
        'train_corr': train_corr,
        'val_corr': val_corr,
        'test_corr': test_corr,
        'test_mse': test_mse
    }

def plot_correlation_comparison(data_50, data_100, data_150, output_path):
    """Create correlation comparison plot between 50, 100, and 150 sims UNets."""
    # Sort data by number of simulations
    data_50.sort(key=lambda x: x['sims'])
    data_100.sort(key=lambda x: x['sims'])
    data_150.sort(key=lambda x: x['sims'])
    
    # Prepare plotting data for all three metrics
    sims_50 = [d['sims'] for d in data_50]
    train_corr_50 = [d['train_corr'] for d in data_50]
    val_corr_50 = [d['val_corr'] for d in data_50]
    test_corr_50 = [d['test_corr'] for d in data_50]
    
    sims_100 = [d['sims'] for d in data_100]
    train_corr_100 = [d['train_corr'] for d in data_100]
    val_corr_100 = [d['val_corr'] for d in data_100]
    test_corr_100 = [d['test_corr'] for d in data_100]
    
    sims_150 = [d['sims'] for d in data_150]
    train_corr_150 = [d['train_corr'] for d in data_150]
    val_corr_150 = [d['val_corr'] for d in data_150]
    test_corr_150 = [d['test_corr'] for d in data_150]
    
    # Create the plot
    plt.figure(figsize=(15, 10))
    
    # Increase font size for all text
    plt.rcParams.update({'font.size': 18})
    
    # Plot data points with different marker shapes for train, val, test
    # Train: circle (o), Val: square (s), Test: triangle (^)
    # Connect points across simulations for each metric type
    
    # Train correlations - Blue
    plt.plot(sims_50 + sims_100 + sims_150, train_corr_50 + train_corr_100 + train_corr_150, 'bo-', markersize=10, label='Train')
    
    # Validation correlations - Red
    plt.plot(sims_50 + sims_100 + sims_150, val_corr_50 + val_corr_100 + val_corr_150, 'rs-', markersize=10, label='Validation')
    
    # Test correlations - Green
    plt.plot(sims_50 + sims_100 + sims_150, test_corr_50 + test_corr_100 + test_corr_150, 'g^-', markersize=10, label='Test')
    
    # Calculate y-axis range for better positioning
    y_values = [v for v in train_corr_50 + val_corr_50 + test_corr_50 + 
                train_corr_100 + val_corr_100 + test_corr_100 + 
                train_corr_150 + val_corr_150 + test_corr_150 if v is not None]
    if y_values:
        y_min, y_max = min(y_values), max(y_values)
        y_range = y_max - y_min if y_max > y_min else 0.1  # Ensure non-zero range
    else:
        y_range = 0.1
    
    # Add data labels with 3 decimal places
    all_sims = sims_50 + sims_100 + sims_150
    all_train = train_corr_50 + train_corr_100 + train_corr_150
    all_val = val_corr_50 + val_corr_100 + val_corr_150
    all_test = test_corr_50 + test_corr_100 + test_corr_150
    
    for i, s in enumerate(all_sims):
        # Train label positioned above the point
        plt.text(s, all_train[i] + y_range * 0.03, f'{all_train[i]:.3f}', 
                ha='center', va='bottom', fontsize=16, 
                color='blue', fontweight='bold')
        
        # Validation label positioned slightly higher and slightly to the right
        x_offset = 0.01 * s  # Smaller horizontal offset
        plt.text(s + x_offset, all_val[i] + y_range * 0.02, f'{all_val[i]:.3f}', 
                ha='left', va='bottom', fontsize=16, 
                color='red', fontweight='bold')
        
        # Test label positioned below the point
        plt.text(s, all_test[i] - y_range * 0.03, f'{all_test[i]:.3f}', 
                ha='center', va='top', fontsize=16, 
                color='green', fontweight='bold')
    
    # Set axis scales
    plt.xscale('linear')
    
    # Set y-axis limits to fixed range to highlight differences
    plt.ylim(0.35, 0.55)
    
    # Set labels and title
    plt.xlabel('Number of Simulations', fontsize=20)
    plt.ylabel('Correlation Coefficient', fontsize=20)
    plt.title('Correlation Comparison: 50 vs 100 vs 150 Sims UNet (DustFilaments)', fontsize=22, fontweight='bold')
    
    # Customize x-axis ticks to show exact simulation sizes
    all_sims = sorted(set(sims_50 + sims_100 + sims_150))
    plt.xticks(all_sims, [str(s) for s in all_sims], fontsize=18)
    plt.yticks(fontsize=18)
    
    # Add grid and legend
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=18)
    
    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to: {os.path.abspath(output_path)}")

def main():
    # Paths for all UNet architectures - using exact paths provided
    base_path = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet'
    
    # Exact paths for each metrics file
    metrics_file_50 = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset_old/results_DustFilaments/metrics_50.txt'
    metrics_file_100 = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset/results_DustFilaments_100/metrics_100.txt'
    metrics_file_150 = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset/results_DustFilaments/metrics_150.txt'
    
    # Check if files exist and create lists
    metrics_files_50 = [metrics_file_50] if os.path.exists(metrics_file_50) else []
    metrics_files_100 = [metrics_file_100] if os.path.exists(metrics_file_100) else []
    metrics_files_150 = [metrics_file_150] if os.path.exists(metrics_file_150) else []
    
    # Extract data from files
    data_50 = []
    for file in metrics_files_50:
        try:
            metrics = extract_metrics_from_file(file)
            data_50.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    data_100 = []
    for file in metrics_files_100:
        try:
            metrics = extract_metrics_from_file(file)
            data_100.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    data_150 = []
    for file in metrics_files_150:
        try:
            metrics = extract_metrics_from_file(file)
            data_150.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(base_path, 'comparison_plots')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Create comparison plot
    output_path = os.path.join(output_dir, 'dustfilaments_correlation_comparison.png')
    plot_correlation_comparison(data_50, data_100, data_150, output_path)
    
    print("="*80)
    print("Processing complete!")

if __name__ == "__main__":
    main() 