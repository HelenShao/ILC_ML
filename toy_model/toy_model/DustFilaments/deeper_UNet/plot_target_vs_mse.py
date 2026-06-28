import matplotlib.pyplot as plt
import numpy as np
import os

# Set global font sizes
plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 18,
    'axes.labelsize': 16,   
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.titlesize': 18
})

def load_data_from_file(filename):
    """Load target squared mean and MSE data from file using np.loadtxt"""
    # Skip header lines (lines starting with #)
    data = np.loadtxt(filename, comments='#')
    target_squared = data[:, 0]  # First column
    mse_values = data[:, 1]      # Second column
    return target_squared, mse_values

def create_scatter_plot():
    """Create scatter plot of target squared mean vs MSE for all datasets"""
    
    # File paths
    base_dir = "experiment_full_dataset/results_DustFilaments"
    train_file = os.path.join(base_dir, "target_squared_vs_mse_train.txt")
    val_file = os.path.join(base_dir, "target_squared_vs_mse_val.txt")
    test_file = os.path.join(base_dir, "target_squared_vs_mse_test.txt")
    
    # Colors that will look good when inverted (dark backgrounds)
    # Using colors that will become bright/visible when inverted
    train_color = '#1f77b4'  # Blue - will become bright blue when inverted
    val_color = '#ff7f0e'    # Orange - will become bright orange when inverted  
    test_color = '#2ca02c'   # Green - will become bright green when inverted
    
    # Load data
    print("Loading data...")
    train_target, train_mse = load_data_from_file(train_file)
    val_target, val_mse = load_data_from_file(val_file)
    test_target, test_mse = load_data_from_file(test_file)
    
    print(f"Train: {len(train_target)} points")
    print(f"Validation: {len(val_target)} points")
    print(f"Test: {len(test_target)} points")
    
    # Create figure with subplots for hexbin plots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plot data with hexbin plots
    # Train dataset
    hb1 = ax1.hexbin(train_target, train_mse, gridsize=50, cmap='Blues', alpha=0.8, mincnt=1, 
                     norm=plt.matplotlib.colors.LogNorm(), edgecolors='none')
    ax1.set_xlabel('ILC MSE')
    ax1.set_ylabel('Reconstructed MSE')
    ax1.set_title('Train Dataset')
    cbar1 = plt.colorbar(hb1, ax=ax1)
    cbar1.set_label('Count')
    
    # Validation dataset
    hb2 = ax2.hexbin(val_target, val_mse, gridsize=50, cmap='Oranges', alpha=0.8, mincnt=1,
                     norm=plt.matplotlib.colors.LogNorm(), edgecolors='none')
    ax2.set_xlabel('ILC MSE')
    ax2.set_ylabel('Reconstructed MSE')
    ax2.set_title('Validation Dataset')
    cbar2 = plt.colorbar(hb2, ax=ax2)
    cbar2.set_label('Count')
    
    # Test dataset
    hb3 = ax3.hexbin(test_target, test_mse, gridsize=50, cmap='Greens', alpha=0.8, mincnt=1,
                     norm=plt.matplotlib.colors.LogNorm(), edgecolors='none')
    ax3.set_xlabel('ILC MSE')
    ax3.set_ylabel('Reconstructed MSE')
    ax3.set_title('Test Dataset')
    cbar3 = plt.colorbar(hb3, ax=ax3)
    cbar3.set_label('Count')
    
    # Set individual limits and add y=x diagonal lines for each subplot
    # Train dataset
    train_x_min, train_x_max = np.min(train_target), np.max(train_target)
    train_y_min, train_y_max = np.min(train_mse), np.max(train_mse)
    # Calculate limits to center the data and make diagonal go corner to corner
    train_min = min(train_x_min, train_y_min)
    train_max = max(train_x_max, train_y_max)
    # Add some padding to center the data, but reduce the max
    train_range = train_max - train_min
    train_padding = train_range * 0.1
    train_max_reduced = train_min + train_range * 0.7  # Reduce max to 70% of range
    ax1.set_xlim(train_min - train_padding, train_max_reduced + train_padding)
    ax1.set_ylim(train_min - train_padding, 0.004)  # Set ylim max to 0.4e-2
    # y=x diagonal line from corner to corner
    ax1.plot([train_min - train_padding, train_max_reduced + train_padding], 
             [train_min - train_padding, train_max_reduced + train_padding], 'k--', alpha=0.7, linewidth=2.0, label='y=x')
    ax1.grid(True, alpha=0.3)
    # Set scientific notation for tick labels
    ax1.ticklabel_format(style='scientific', axis='both', scilimits=(0,0))
    
    # Calculate statistics for train dataset
    train_avg_mse = np.mean(train_mse)
    train_mse_larger_count = np.sum(train_mse > train_target)
    train_mse_larger_percent = (train_mse_larger_count / len(train_mse)) * 100
    ax1.text(0.05, 0.95, f'Avg MSE: {train_avg_mse:.1e}\nNN MSE < ILC MSE: {(100-train_mse_larger_percent):.1f}%',  
             transform=ax1.transAxes, fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.legend(loc='lower right')
    
    # Validation dataset
    val_x_min, val_x_max = np.min(val_target), np.max(val_target)
    val_y_min, val_y_max = np.min(val_mse), np.max(val_mse)
    # Calculate limits to center the data and make diagonal go corner to corner
    val_min = min(val_x_min, val_y_min)
    val_max = max(val_x_max, val_y_max)
    # Add some padding to center the data, but reduce the max
    val_range = val_max - val_min
    val_padding = val_range * 0.1
    val_max_reduced = val_min + val_range * 0.7  # Reduce max to 70% of range
    ax2.set_xlim(val_min - val_padding, val_max_reduced + val_padding)
    ax2.set_ylim(val_min - val_padding, 0.004)  # Set ylim max to 0.4e-2
    # y=x diagonal line from corner to corner
    ax2.plot([val_min - val_padding, val_max_reduced + val_padding], 
             [val_min - val_padding, val_max_reduced + val_padding], 'k--', alpha=0.7, linewidth=2.0, label='y=x')
    ax2.grid(True, alpha=0.3)
    # Set scientific notation for tick labels
    ax2.ticklabel_format(style='scientific', axis='both', scilimits=(0,0))
    
    # Calculate statistics for validation dataset
    val_avg_mse = np.mean(val_mse)
    val_mse_larger_count = np.sum(val_mse > val_target)
    val_mse_larger_percent = (val_mse_larger_count / len(val_mse)) * 100
    ax2.text(0.05, 0.95, f'Avg MSE: {val_avg_mse:.1e}\nNN MSE < ILC MSE: {(100-val_mse_larger_percent):.1f}%', 
             transform=ax2.transAxes, fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax2.legend(loc='lower right')
    
    # Test dataset
    test_x_min, test_x_max = np.min(test_target), np.max(test_target)
    test_y_min, test_y_max = np.min(test_mse), np.max(test_mse)
    # Calculate limits to center the data and make diagonal go corner to corner
    test_min = min(test_x_min, test_y_min)
    test_max = max(test_x_max, test_y_max)
    # Add some padding to center the data, but reduce the max
    test_range = test_max - test_min
    test_padding = test_range * 0.1
    test_max_reduced = test_min + test_range * 0.7  # Reduce max to 70% of range
    ax3.set_xlim(test_min - test_padding, test_max_reduced + test_padding)
    ax3.set_ylim(test_min - test_padding, 0.004)  # Set ylim max to 0.4e-2
    # y=x diagonal line from corner to corner
    ax3.plot([test_min - test_padding, test_max_reduced + test_padding], 
             [test_min - test_padding, test_max_reduced + test_padding], 'k--', alpha=0.7, linewidth=2.0, label='y=x')
    ax3.grid(True, alpha=0.3)
    # Set scientific notation for tick labels
    ax3.ticklabel_format(style='scientific', axis='both', scilimits=(0,0))
    
    # Calculate statistics for test dataset
    test_avg_mse = np.mean(test_mse)
    test_mse_larger_count = np.sum(test_mse > test_target)
    test_mse_larger_percent = (test_mse_larger_count / len(test_mse)) * 100
    ax3.text(0.05, 0.95, f'Avg MSE: {test_avg_mse:.1e}\nNN MSE < ILC MSE: {(100-test_mse_larger_percent):.1f}%', 
             transform=ax3.transAxes, fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax3.legend(loc='lower right')
    
    # Use log scale if data spans multiple orders of magnitude
    # if max_val / min_val > 100:
    #     for ax in [ax1, ax2, ax3]:
    #         ax.set_xscale('log')
    #         ax.set_yscale('log')
    
    # Tight layout
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(base_dir, "target_squared_vs_mse_scatter.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_file}")
    
    # Show plot
    plt.show()
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print("=" * 50)
    
    for name, target, mse in [("Train", train_target, train_mse), 
                             ("Validation", val_target, val_mse), 
                             ("Test", test_target, test_mse)]:
        target_smaller_count = np.sum(target < mse)
        total_count = len(target)
        percentage = (target_smaller_count / total_count) * 100
        
        print(f"{name}:")
        print(f"  Total points: {total_count}")
        print(f"  Target squared mean < MSE: {target_smaller_count} ({percentage:.2f}%)")
        print(f"  Mean target squared: {np.mean(target):.6f}")
        print(f"  Mean MSE: {np.mean(mse):.6f}")
        print(f"  Correlation: {np.corrcoef(target, mse)[0,1]:.4f}")
        print()

if __name__ == "__main__":
    create_scatter_plot() 