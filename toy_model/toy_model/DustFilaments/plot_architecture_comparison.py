import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

def extract_metrics_from_file(file_path):
    """Extract MSE and correlation metrics from a metrics file."""
    # Extract architecture info from the file path
    if 'deeper_UNet_2048' in file_path:
        architecture = 2048
    elif 'deeper_UNet' in file_path and 'deeper_UNet_2048' not in file_path:
        architecture = 1024
    else:
        architecture = 512
    
    with open(file_path, 'r') as f:
        content = f.read()
        
        # Extract train correlation value
        train_corr_match = re.search(r'TRAIN SET METRICS.*?\n.*?Spatial Correlation: ([\d\.]+)', content, re.DOTALL)
        train_corr = float(train_corr_match.group(1)) if train_corr_match else None
        
        # Extract validation correlation value
        val_corr_match = re.search(r'VAL SET METRICS.*?\n.*?Spatial Correlation: ([\d\.]+)', content, re.DOTALL)
        val_corr = float(val_corr_match.group(1)) if val_corr_match else None
        
        # Extract test correlation value
        test_corr_match = re.search(r'TEST SET METRICS.*?\n.*?Spatial Correlation: ([\d\.]+)', content, re.DOTALL)
        test_corr = float(test_corr_match.group(1)) if test_corr_match else None
        
        # Also extract MSE for potential future use
        mse_match = re.search(r'TEST SET METRICS.*?\n.*?MSE: ([\d\.]+)', content, re.DOTALL)
        test_mse = float(mse_match.group(1)) if mse_match else None
    
    return {
        'architecture': architecture,
        'train_corr': train_corr,
        'val_corr': val_corr,
        'test_corr': test_corr,
        'test_mse': test_mse
    }

def plot_architecture_comparison(data_512, data_1024, data_2048, output_path):
    """Create correlation comparison plot between 512, 1024, and 2048 bottleneck architectures."""
    # Sort data by architecture size
    data_512.sort(key=lambda x: x['architecture'])
    data_1024.sort(key=lambda x: x['architecture'])
    data_2048.sort(key=lambda x: x['architecture'])
    
    # Prepare plotting data for all three metrics
    arch_512 = [d['architecture'] for d in data_512]
    train_corr_512 = [d['train_corr'] for d in data_512]
    val_corr_512 = [d['val_corr'] for d in data_512]
    test_corr_512 = [d['test_corr'] for d in data_512]
    
    arch_1024 = [d['architecture'] for d in data_1024]
    train_corr_1024 = [d['train_corr'] for d in data_1024]
    val_corr_1024 = [d['val_corr'] for d in data_1024]
    test_corr_1024 = [d['test_corr'] for d in data_1024]
    
    arch_2048 = [d['architecture'] for d in data_2048]
    train_corr_2048 = [d['train_corr'] for d in data_2048]
    val_corr_2048 = [d['val_corr'] for d in data_2048]
    test_corr_2048 = [d['test_corr'] for d in data_2048]
    
    # Create the plot
    plt.figure(figsize=(15, 10))
    
    # Increase font size for all text
    plt.rcParams.update({'font.size': 18})
    
    # Plot data points with different marker shapes for train, val, test
    # Train: circle (o), Val: square (s), Test: triangle (^)
    # Connect points across architectures for each metric type
    
    # Train correlations - Blue
    plt.plot(arch_512 + arch_1024 + arch_2048, train_corr_512 + train_corr_1024 + train_corr_2048, 'bo-', markersize=10, label='Train')
    
    # Validation correlations - Red
    plt.plot(arch_512 + arch_1024 + arch_2048, val_corr_512 + val_corr_1024 + val_corr_2048, 'rs-', markersize=10, label='Validation')
    
    # Test correlations - Green
    plt.plot(arch_512 + arch_1024 + arch_2048, test_corr_512 + test_corr_1024 + test_corr_2048, 'g^-', markersize=10, label='Test')
    
    # Calculate y-axis range for better positioning
    y_values = [v for v in train_corr_512 + val_corr_512 + test_corr_512 + 
                train_corr_1024 + val_corr_1024 + test_corr_1024 + 
                train_corr_2048 + val_corr_2048 + test_corr_2048 if v is not None]
    if y_values:
        y_min, y_max = min(y_values), max(y_values)
        y_range = y_max - y_min if y_max > y_min else 0.1  # Ensure non-zero range
    else:
        y_range = 0.1
    
    # Add data labels with 3 decimal places
    all_arch = arch_512 + arch_1024 + arch_2048
    all_train = train_corr_512 + train_corr_1024 + train_corr_2048
    all_val = val_corr_512 + val_corr_1024 + val_corr_2048
    all_test = test_corr_512 + test_corr_1024 + test_corr_2048
    
    for i, arch in enumerate(all_arch):
        # Train label positioned above the point
        plt.text(arch, all_train[i] + y_range * 0.03, f'{all_train[i]:.3f}', 
                ha='center', va='bottom', fontsize=16, 
                color='blue', fontweight='bold')
        
        # Validation label positioned slightly higher and slightly to the right
        x_offset = 0.01 * arch  # Smaller horizontal offset
        plt.text(arch + x_offset, all_val[i] + y_range * 0.02, f'{all_val[i]:.3f}', 
                ha='left', va='bottom', fontsize=16, 
                color='red', fontweight='bold')
        
        # Test label positioned below the point
        plt.text(arch, all_test[i] - y_range * 0.03, f'{all_test[i]:.3f}', 
                ha='center', va='top', fontsize=16, 
                color='green', fontweight='bold')
    
    # Set axis scales
    plt.xscale('linear')
    
    # Set y-axis limits to fixed range to highlight differences
    plt.ylim(0.4, 0.51)
    
    # Set labels and title
    plt.xlabel('Bottleneck Size (Feature Dimensions)', fontsize=20)
    plt.ylabel('Correlation Coefficient', fontsize=20)
    plt.title('Correlation Comparison: 512 vs 1024 vs 2048 Bottleneck UNet (DustFilaments)', fontsize=22, fontweight='bold')
    
    # Customize x-axis ticks to show exact architecture sizes
    all_arch = sorted(set(arch_512 + arch_1024 + arch_2048))
    plt.xticks(all_arch, [str(arch) for arch in all_arch], fontsize=18)
    plt.yticks(fontsize=18)
    
    # Add grid and legend
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=18)
    
    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Architecture comparison plot saved to: {os.path.abspath(output_path)}")

def main():
    # Paths for all UNet architectures
    base_path = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments'
    
    # Exact paths for each metrics file
    metrics_file_512 = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/experiment_full_dataset/results_DustFilaments/metrics.txt'
    metrics_file_1024 = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset/results_DustFilaments/metrics_150.txt'
    metrics_file_2048 = '/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet_2048/experiment_full_dataset/results_DustFilaments/metrics.txt'
    
    # Check if files exist and create lists
    metrics_files_512 = [metrics_file_512] if os.path.exists(metrics_file_512) else []
    metrics_files_1024 = [metrics_file_1024] if os.path.exists(metrics_file_1024) else []
    metrics_files_2048 = [metrics_file_2048] if os.path.exists(metrics_file_2048) else []
    
    # Extract data from files
    data_512 = []
    for file in metrics_files_512:
        try:
            metrics = extract_metrics_from_file(file)
            data_512.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    data_1024 = []
    for file in metrics_files_1024:
        try:
            metrics = extract_metrics_from_file(file)
            data_1024.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    data_2048 = []
    for file in metrics_files_2048:
        try:
            metrics = extract_metrics_from_file(file)
            data_2048.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    # Print extracted data for verification
    print("Extracted data:")
    print(f"512 bottleneck: {data_512}")
    print(f"1024 bottleneck: {data_1024}")
    print(f"2048 bottleneck: {data_2048}")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(base_path, 'deeper_UNet', 'comparison_plots')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Create comparison plot
    output_path = os.path.join(output_dir, 'architecture_correlation_comparison.png')
    plot_architecture_comparison(data_512, data_1024, data_2048, output_path)
    
    print("="*80)
    print("Processing complete!")

if __name__ == "__main__":
    main() 