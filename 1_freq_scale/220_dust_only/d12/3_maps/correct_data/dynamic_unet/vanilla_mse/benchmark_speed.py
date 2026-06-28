import torch
import time
import numpy as np
import argparse
from accelerate import Accelerator
import matplotlib.pyplot as plt

# Import the load_best_model function
from load_best_model import load_best_model

def benchmark_inference(model, input_shape, num_iterations=100, use_accelerate=False, batch_size=1):
    """Benchmark model inference speed"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize accelerator if needed
    if use_accelerate:
        accelerator = Accelerator(mixed_precision='fp16')
        model = accelerator.prepare(model)
    else:
        model = model.to(device)
    
    # Create random input tensor
    input_batch = torch.randn((batch_size,) + input_shape, device=device)
    
    # Warmup
    print(f"Running {'with Accelerate' if use_accelerate else 'without Accelerate'} - Warmup phase...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_batch)
    
    # Main benchmark
    print(f"Running {'with Accelerate' if use_accelerate else 'without Accelerate'} - Benchmark phase...")
    times = []
    with torch.no_grad():
        for i in range(num_iterations):
            start_time = time.time()
            _ = model(input_batch)
            torch.cuda.synchronize()  # Make sure GPU operations are completed
            end_time = time.time()
            elapsed = end_time - start_time
            times.append(elapsed)
            if i % 10 == 0:
                print(f"Iteration {i}/{num_iterations}: {elapsed:.5f} seconds")
    
    # Calculate statistics
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    print(f"\nResults {'with Accelerate' if use_accelerate else 'without Accelerate'}:")
    print(f"Average inference time: {avg_time:.5f} seconds")
    print(f"Standard deviation: {std_time:.5f} seconds")
    print(f"Min time: {min_time:.5f} seconds")
    print(f"Max time: {max_time:.5f} seconds")
    print(f"Throughput: {batch_size/avg_time:.1f} images/second")
    
    return avg_time, std_time, min_time, max_time

def plot_comparison(results_standard, results_accelerate, batch_sizes):
    """Plot comparison of standard vs accelerate performance"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Inference time plot
    x = np.arange(len(batch_sizes))
    width = 0.35
    
    # Extract average times
    std_times = [r[0] for r in results_standard]
    acc_times = [r[0] for r in results_accelerate]
    
    # Error bars
    std_errors = [r[1] for r in results_standard]
    acc_errors = [r[1] for r in results_accelerate]
    
    rects1 = ax1.bar(x - width/2, std_times, width, yerr=std_errors, label='Standard')
    rects2 = ax1.bar(x + width/2, acc_times, width, yerr=acc_errors, label='Accelerate')
    
    ax1.set_ylabel('Average Inference Time (s)')
    ax1.set_xlabel('Batch Size')
    ax1.set_title('Inference Time Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(batch_sizes)
    ax1.legend()
    
    # Add value labels to the bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax1.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width()/2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', rotation=0, fontsize=8)
    
    autolabel(rects1)
    autolabel(rects2)
    
    # Throughput plot
    std_throughput = [batch_sizes[i]/std_times[i] for i in range(len(batch_sizes))]
    acc_throughput = [batch_sizes[i]/acc_times[i] for i in range(len(batch_sizes))]
    
    rects3 = ax2.bar(x - width/2, std_throughput, width, label='Standard')
    rects4 = ax2.bar(x + width/2, acc_throughput, width, label='Accelerate')
    
    ax2.set_ylabel('Throughput (images/second)')
    ax2.set_xlabel('Batch Size')
    ax2.set_title('Throughput Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(batch_sizes)
    ax2.legend()
    
    # Add value labels
    def autolabel2(rects):
        for rect in rects:
            height = rect.get_height()
            ax2.annotate(f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width()/2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', rotation=0, fontsize=8)
    
    autolabel2(rects3)
    autolabel2(rects4)
    
    fig.tight_layout()
    plt.savefig('benchmark_results.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Benchmark model inference speed')
    parser.add_argument('--rank', type=int, default=0, help='Rank of model to load')
    parser.add_argument('--iterations', type=int, default=50, help='Number of iterations for benchmark')
    parser.add_argument('--fp16', action='store_true', default=True, help='Use mixed precision (default: True)')
    parser.add_argument('--no-fp16', dest='fp16', action='store_false', help='Disable mixed precision')
    args = parser.parse_args()
    
    # Model parameters
    in_channels = 3
    height, width = 256, 256
    
    # Load model (without accelerate for clean benchmarking)
    model = load_best_model(model_rank=args.rank, use_accelerate=False)
    model.eval()
    
    print(f"Benchmarking model rank {args.rank}...")
    
    # Test different batch sizes
    batch_sizes = [1, 4, 8, 16]
    results_standard = []
    results_accelerate = []
    
    for batch_size in batch_sizes:
        print(f"\n=== Batch size: {batch_size} ===")
        
        # Standard evaluation
        model_copy1 = load_best_model(model_rank=args.rank, use_accelerate=False)
        std_results = benchmark_inference(
            model_copy1, 
            (in_channels, height, width), 
            num_iterations=args.iterations, 
            use_accelerate=False,
            batch_size=batch_size
        )
        results_standard.append(std_results)
        
        # Accelerate evaluation
        model_copy2 = load_best_model(model_rank=args.rank, use_accelerate=False)
        acc_results = benchmark_inference(
            model_copy2, 
            (in_channels, height, width), 
            num_iterations=args.iterations, 
            use_accelerate=True,
            batch_size=batch_size
        )
        results_accelerate.append(acc_results)
        
        # Print speedup
        speedup = std_results[0] / acc_results[0]
        print(f"Speedup with Accelerate: {speedup:.2f}x")
    
    # Plot comparison
    plot_comparison(results_standard, results_accelerate, batch_sizes)
    print(f"\nBenchmark complete! Results saved to benchmark_results.png") 