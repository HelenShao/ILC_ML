import numpy as np
import matplotlib.pyplot as plt
import os

def investigate_cross_spectrum_bounds(output_dir='experiment_full_dataset/results_DustFilaments'):
    """Investigate why the upper 1-sigma band might exceed 1.0"""
    
    # Load the data
    mean_file = os.path.join(output_dir, 'mean_cross_spectrum.txt')
    std_file = os.path.join(output_dir, 'std_cross_spectrum.txt')
    
    if not os.path.exists(mean_file) or not os.path.exists(std_file):
        print(f"Files not found in {output_dir}")
        print("Please run compute_cross_spectrum.py first")
        return
    
    mean_cross_spectrum = np.loadtxt(mean_file)
    std_cross_spectrum = np.loadtxt(std_file)
    
    # Calculate the bands
    upper_band = mean_cross_spectrum + std_cross_spectrum
    lower_band = mean_cross_spectrum - std_cross_spectrum
    
    print("Cross Spectrum Bounds Analysis")
    print("="*50)
    print(f"Mean cross spectrum range: [{mean_cross_spectrum.min():.6f}, {mean_cross_spectrum.max():.6f}]")
    print(f"Standard deviation range: [{std_cross_spectrum.min():.6f}, {std_cross_spectrum.max():.6f}]")
    print(f"Upper band range: [{upper_band.min():.6f}, {upper_band.max():.6f}]")
    print(f"Lower band range: [{lower_band.min():.6f}, {lower_band.max():.6f}]")
    
    # Check for violations
    upper_violations = np.sum(upper_band > 1.0)
    lower_violations = np.sum(lower_band < -1.0)
    
    print(f"\nBoundary Violations:")
    print(f"Upper band > 1.0: {upper_violations} points ({upper_violations/len(upper_band)*100:.2f}%)")
    print(f"Lower band < -1.0: {lower_violations} points ({lower_violations/len(lower_band)*100:.2f}%)")
    
    if upper_violations > 0:
        print(f"\nMaximum upper band value: {upper_band.max():.6f}")
        max_idx = np.argmax(upper_band)
        print(f"At index {max_idx}:")
        print(f"  Mean: {mean_cross_spectrum[max_idx]:.6f}")
        print(f"  Std: {std_cross_spectrum[max_idx]:.6f}")
        print(f"  Upper band: {upper_band[max_idx]:.6f}")
    
    # Plot the results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Mean and bands
    x = np.arange(len(mean_cross_spectrum))
    ax1.plot(x, mean_cross_spectrum, 'b-', label='Mean', linewidth=2)
    ax1.fill_between(x, lower_band, upper_band, alpha=0.3, color='blue', label='±1σ bands')
    ax1.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Upper bound (1.0)')
    ax1.axhline(y=-1.0, color='red', linestyle='--', alpha=0.7, label='Lower bound (-1.0)')
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax1.set_xlabel('Multipole bin index')
    ax1.set_ylabel('Normalized Cross Power Spectrum')
    ax1.set_title('Cross Spectrum with 1σ Bands')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Standard deviation
    ax2.plot(x, std_cross_spectrum, 'g-', label='Standard Deviation', linewidth=2)
    ax2.set_xlabel('Multipole bin index')
    ax2.set_ylabel('Standard Deviation')
    ax2.set_title('Standard Deviation Across Patches')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cross_spectrum_bounds_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Additional analysis
    print(f"\nDetailed Statistics:")
    print(f"Mean of mean cross spectrum: {np.mean(mean_cross_spectrum):.6f}")
    print(f"Std of mean cross spectrum: {np.std(mean_cross_spectrum):.6f}")
    print(f"Mean of standard deviation: {np.mean(std_cross_spectrum):.6f}")
    print(f"Std of standard deviation: {np.std(std_cross_spectrum):.6f}")
    
    # Check for extreme values
    extreme_std = std_cross_spectrum > 0.5  # Arbitrary threshold
    if np.any(extreme_std):
        print(f"\nExtreme standard deviations (>0.5): {np.sum(extreme_std)} points")
        print(f"Indices: {np.where(extreme_std)[0]}")
        print(f"Values: {std_cross_spectrum[extreme_std]}")

if __name__ == "__main__":
    investigate_cross_spectrum_bounds() 