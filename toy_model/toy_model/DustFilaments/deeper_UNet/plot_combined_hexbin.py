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

def create_combined_hexbin_plot():
    """Create a single hexbin plot combining all three datasets"""
    
    # File paths
    base_dir = "experiment_full_dataset/results_DustFilaments"
    train_file = os.path.join(base_dir, "target_squared_vs_mse_train.txt")
    val_file = os.path.join(base_dir, "target_squared_vs_mse_val.txt")
    test_file = os.path.join(base_dir, "target_squared_vs_mse_test.txt")
    
    # Load data
    print("Loading data...")
    train_target, train_mse = load_data_from_file(train_file)
    val_target, val_mse = load_data_from_file(val_file)
    test_target, test_mse = load_data_from_file(test_file)
    
    print(f"Train: {len(train_target)} points")
    print(f"Validation: {len(val_target)} points")
    print(f"Test: {len(test_target)} points")
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Create overlapping hexbin plots with different colors
    # Train dataset (blue)
    hb1 = ax.hexbin(train_target, train_mse, gridsize=50, cmap='Blues', alpha=0.6, mincnt=1, 
                    norm=plt.matplotlib.colors.LogNorm(), edgecolors='none')
    
    # Validation dataset (orange)
    hb2 = ax.hexbin(val_target, val_mse, gridsize=50, cmap='Oranges', alpha=0.6, mincnt=1,
                    norm=plt.matplotlib.colors.LogNorm(), edgecolors='none')
    
    # Test dataset (green)
    hb3 = ax.hexbin(test_target, test_mse, gridsize=50, cmap='Greens', alpha=0.6, mincnt=1,
                    norm=plt.matplotlib.colors.LogNorm(), edgecolors='none')
    
    # Set labels and title
    ax.set_xlabel('Uncleaned MSE')
    ax.set_ylabel('Reconstructed MSE')
    ax.set_title('Overlapping Datasets: Uncleaned vs Reconstructed MSE')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='blue', alpha=0.6, label='Train'),
                      Patch(facecolor='orange', alpha=0.6, label='Validation'),
                      Patch(facecolor='green', alpha=0.6, label='Test')]
    ax.legend(handles=legend_elements, loc='upper left')
    
    # Set axis limits
    ax.set_xlim(-0.0002, 0.007)  # Set xlim from -0.0002 to 0.007
    ax.set_ylim(-0.0002, 0.003)  # Set ylim from -0.0002 to 0.003
    
    # Add y=x diagonal line
    ax.plot([-0.0002, 0.003], [-0.0002, 0.003], 'k--', alpha=0.7, linewidth=2.0)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Set scientific notation for tick labels
    ax.ticklabel_format(style='scientific', axis='both', scilimits=(0,0))
    
    # Calculate and display combined statistics
    all_mse_combined = np.concatenate([train_mse, val_mse, test_mse])
    all_target_combined = np.concatenate([train_target, val_target, test_target])
    combined_avg_mse = np.mean(all_mse_combined)
    combined_mse_larger_count = np.sum(all_mse_combined > all_target_combined)
    combined_mse_larger_percent = (combined_mse_larger_count / len(all_mse_combined)) * 100
    
    # Add text box with combined statistics
    ax.text(0.05, 0.95, f'Combined Avg MSE: {combined_avg_mse:.1e}\nNN MSE < Target: {(100-combined_mse_larger_percent):.1f}%',  
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Tight layout
    plt.tight_layout()
    
    # Save plot
    output_file = os.path.join(base_dir, "combined_target_vs_mse_hexbin.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Combined plot saved to: {output_file}")
    
    # Show plot
    plt.show()
    
    # Print summary statistics
    print("\nCombined Summary Statistics:")
    print("=" * 50)
    print(f"Total points: {len(all_mse_combined)}")
    print(f"Combined Avg MSE: {combined_avg_mse:.1e}")
    print(f"NN MSE < Target: {combined_mse_larger_percent:.1f}%")
    print(f"NN MSE > Target: {(100-combined_mse_larger_percent):.1f}%")
    
    # Individual dataset statistics
    print("\nIndividual Dataset Statistics:")
    print("=" * 50)
    
    for name, target, mse in [("Train", train_target, train_mse), 
                             ("Validation", val_target, val_mse), 
                             ("Test", test_target, test_mse)]:
        avg_mse = np.mean(mse)
        mse_larger_count = np.sum(mse > target)
        mse_larger_percent = (mse_larger_count / len(mse)) * 100
        
        print(f"{name}:")
        print(f"  Total points: {len(mse)}")
        print(f"  Avg MSE: {avg_mse:.1e}")
        print(f"  NN MSE < Target: {mse_larger_percent:.1f}%")
        print(f"  NN MSE > Target: {(100-mse_larger_percent):.1f}%")
        print()

if __name__ == "__main__":
    create_combined_hexbin_plot() 