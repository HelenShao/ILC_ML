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
        
        # Extract test correlation value
        test_corr_match = re.search(r'TEST SET METRICS:\nMSE: [\d\.]+\nCorrelation: ([\d\.]+)', content)
        test_corr = float(test_corr_match.group(1)) if test_corr_match else None
    
    return {
        'patches': experiment_num,
        'test_corr': test_corr
    }

def plot_test_correlation_comparison(data_128, data_256, data_512, output_path):
    """Create test correlation comparison plot between 128, 256, and 512 feature UNets."""
    # Sort data by number of patches
    data_128.sort(key=lambda x: x['patches'])
    data_256.sort(key=lambda x: x['patches'])
    data_512.sort(key=lambda x: x['patches'])
    
    # Prepare plotting data
    patches_128 = [d['patches'] for d in data_128]
    test_corr_128 = [d['test_corr'] for d in data_128]
    
    patches_256 = [d['patches'] for d in data_256]
    test_corr_256 = [d['test_corr'] for d in data_256]
    
    patches_512 = [d['patches'] for d in data_512]
    test_corr_512 = [d['test_corr'] for d in data_512]
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Increase font size for all text
    plt.rcParams.update({'font.size': 14})
    
    # Plot data points with clear markers and lines
    plt.plot(patches_128, test_corr_128, 'go-', markersize=10, label='128 Features UNet')
    plt.plot(patches_256, test_corr_256, 'bo-', markersize=10, label='256 Features UNet')
    plt.plot(patches_512, test_corr_512, 'rs-', markersize=10, label='512 Features UNet')
    
    # Add data labels with 3 decimal places
    for i, p in enumerate(patches_128):
        plt.text(p, test_corr_128[i] + 0.02, f'{test_corr_128[i]:.3f}', 
                ha='center', va='bottom', fontsize=12, 
                color='green', fontweight='bold')
    
    for i, p in enumerate(patches_256):
        plt.text(p, test_corr_256[i] - 0.02, f'{test_corr_256[i]:.3f}', 
                ha='center', va='top', fontsize=12, 
                color='blue', fontweight='bold')
    
    for i, p in enumerate(patches_512):
        plt.text(p, test_corr_512[i] + 0.02, f'{test_corr_512[i]:.3f}', 
                ha='center', va='bottom', fontsize=12, 
                color='red', fontweight='bold')
    
    # Set axis scales
    plt.xscale('log')
    
    # Set y-axis limits to 0-1 range with padding
    plt.ylim(0, 1.05)
    
    # Add reference line for perfect correlation
    plt.axhline(y=1.0, color='black', linestyle='--', alpha=0.3, label='Perfect Correlation')
    
    # Set labels and title
    plt.xlabel('Number of Training Patches', fontsize=16)
    plt.ylabel('Test Correlation Coefficient', fontsize=16)
    plt.title('Test Correlation Comparison: 128 vs 256 vs 512 Features UNet', fontsize=18, fontweight='bold')
    
    # Customize x-axis ticks to show exact experiment sizes
    all_patches = sorted(set(patches_128 + patches_256 + patches_512))
    plt.xticks(all_patches, [str(p) for p in all_patches], fontsize=14)
    plt.yticks(fontsize=14)
    
    # Add grid and legend
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=14)
    
    # Save the figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved to: {os.path.abspath(output_path)}")

def main():
    # Paths for all UNet architectures
    base_path = '/scratch/gpfs/hshao/ILC_ML/toy_model'
    path_128 = os.path.join(base_path, 'simpler_unet')
    path_256 = os.path.join(base_path, '256_unet')
    path_512 = base_path
    
    # Find metrics files for 128 feature UNet
    metrics_files_128 = []
    for dir_path in glob.glob(os.path.join(path_128, 'experiment_*')):
        if not dir_path.endswith('_og'):
            metrics_path = os.path.join(dir_path, f"metrics_{os.path.basename(dir_path).split('_')[1]}.txt")
            if os.path.exists(metrics_path):
                metrics_files_128.append(metrics_path)
    
    # Find metrics files for 256 feature UNet
    metrics_files_256 = []
    for dir_path in glob.glob(os.path.join(path_256, 'experiment_*')):
        if not dir_path.endswith('_og'):
            metrics_path = os.path.join(dir_path, f"metrics_{os.path.basename(dir_path).split('_')[1]}.txt")
            if os.path.exists(metrics_path):
                metrics_files_256.append(metrics_path)
    
    # Find metrics files for 512 feature UNet
    metrics_files_512 = []
    for dir_path in glob.glob(os.path.join(path_512, 'experiment_*')):
        if not dir_path.endswith('_og'):
            metrics_path = os.path.join(dir_path, f"metrics_{os.path.basename(dir_path).split('_')[1]}.txt")
            if os.path.exists(metrics_path):
                metrics_files_512.append(metrics_path)
    
    # Extract data from files
    data_128 = []
    for file in metrics_files_128:
        try:
            metrics = extract_metrics_from_file(file)
            data_128.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    data_256 = []
    for file in metrics_files_256:
        try:
            metrics = extract_metrics_from_file(file)
            data_256.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    data_512 = []
    for file in metrics_files_512:
        try:
            metrics = extract_metrics_from_file(file)
            data_512.append(metrics)
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(base_path, 'comparison_plots')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Create comparison plot
    output_path = os.path.join(output_dir, 'test_correlation_comparison.png')
    plot_test_correlation_comparison(data_128, data_256, data_512, output_path)
    
    print("="*80)
    print("Processing complete!")

if __name__ == "__main__":
    main() 