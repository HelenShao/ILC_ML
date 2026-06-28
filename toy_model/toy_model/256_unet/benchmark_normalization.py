import torch
import numpy as np
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from unet_overfitting_test import SimpleDataset, generate_map_pair

plt.rcParams['text.usetex'] = False

def calculate_dataset_statistics(num_samples=1000, ell_cutoff=200, nside=2048, lmax=1000, toy_model="scale_mod"):
    """Calculate global mean and std for both input and target data"""
    print("Calculating dataset statistics...")
    all_input_data = []
    all_target_data = []
    
    # Generate a large sample of data
    for i in tqdm(range(num_samples)):
        small_map, large_map = generate_map_pair(i, ell_cutoff, nside, lmax)
        if toy_model == "scale_mod":
            all_input_data.append(small_map)   # Input is small-scale map
            all_target_data.append(large_map)  # Target is large-scale map
        else:
            all_input_data.append(small_map)   # Input is small-scale map
            all_target_data.append(2 * small_map)  # Target is 2x input
    
    # Convert to numpy arrays
    all_input_data = np.array(all_input_data)
    all_target_data = np.array(all_target_data)
    
    # Calculate statistics
    input_mean = np.mean(all_input_data)
    input_std = np.std(all_input_data)
    target_mean = np.mean(all_target_data)
    target_std = np.std(all_target_data)
    
    print(f"Input statistics - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
    print(f"Target statistics - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    
    return input_mean, input_std, target_mean, target_std

def benchmark_normalization_stats(sizes, toy_model="scale_mod"):
    """Benchmark normalization statistics computation for different dataset sizes"""
    results = {
        'sizes': sizes,
        'times': [],
        'input_means': [],
        'input_stds': [],
        'target_means': [],
        'target_stds': []
    }
    
    # Create stats directory
    stats_dir = "global_stats"
    os.makedirs(stats_dir, exist_ok=True)
    
    for size in sizes:
        print(f"\nBenchmarking size: {size}")
        start_time = time.time()
        
        # Calculate statistics
        input_mean, input_std, target_mean, target_std = calculate_dataset_statistics(
            num_samples=size,
            toy_model=toy_model
        )
        
        end_time = time.time()
        computation_time = end_time - start_time
        
        # Save results
        results['times'].append(computation_time)
        results['input_means'].append(input_mean)
        results['input_stds'].append(input_std)
        results['target_means'].append(target_mean)
        results['target_stds'].append(target_std)
        
        # Save statistics to file
        stats_file = os.path.join(stats_dir, f"stats_{toy_model}_{size}.npz")
        np.savez(stats_file,
                input_mean=input_mean,
                input_std=input_std,
                target_mean=target_mean,
                target_std=target_std,
                size=size)
        print(f"Saved statistics to {stats_file}")
        print(f"Computation time: {computation_time:.2f} seconds")
    
    return results

def plot_benchmark_results(results, toy_model):
    """Plot benchmark results"""
    plt.figure(figsize=(15, 10))
    
    # Plot computation time
    plt.subplot(2, 2, 1)
    plt.plot(results['sizes'], results['times'], 'o-')
    plt.xlabel('Dataset Size')
    plt.ylabel('Computation Time (s)')
    plt.title('Computation Time vs Dataset Size')
    plt.xscale('log')
    plt.grid(True)
    
    # Plot means
    plt.subplot(2, 2, 2)
    plt.plot(results['sizes'], results['input_means'], 'o-', label='Input')
    plt.plot(results['sizes'], results['target_means'], 's-', label='Target')
    plt.xlabel('Dataset Size')
    plt.ylabel('Mean')
    plt.title('Mean vs Dataset Size')
    plt.xscale('log')
    plt.legend()
    plt.grid(True)
    
    # Plot standard deviations
    plt.subplot(2, 2, 3)
    plt.plot(results['sizes'], results['input_stds'], 'o-', label='Input')
    plt.plot(results['sizes'], results['target_stds'], 's-', label='Target')
    plt.xlabel('Dataset Size')
    plt.ylabel('Standard Deviation')
    plt.title('Standard Deviation vs Dataset Size')
    plt.xscale('log')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'normalization_benchmark_{toy_model}.png')
    plt.close()

def main():
    # Test sizes to benchmark
    sizes = [100, 500, 1000, 2000, 5000, 10000]
    
    # Test both toy models
    for toy_model in ["scale_mod", "simple_scaling"]:
        print(f"\nBenchmarking {toy_model} model...")
        results = benchmark_normalization_stats(sizes, toy_model)
        plot_benchmark_results(results, toy_model)
        print(f"Results saved to normalization_benchmark_{toy_model}.png")

if __name__ == "__main__":
    main() 