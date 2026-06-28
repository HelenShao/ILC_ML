import os
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

def load_training_summary(experiment_dir):
    """Load training summary from a single experiment directory"""
    summary_file = os.path.join(experiment_dir, 'results_scale_mod', f'training_summary_{os.path.basename(experiment_dir).split("_")[1]}.txt')
    if not os.path.exists(summary_file):
        return None
    
    with open(summary_file, 'r') as f:
        lines = f.readlines()
    
    # Extract key metrics
    metrics = {}
    for line in lines:
        if ':' in line:
            key, value = line.split(':')
            key = key.strip()
            value = value.strip()
            if key in ['Training size', 'Best epoch', 'Training loss at best epoch', 
                      'Validation loss at best epoch', 'Overfitting gap', 
                      'Final training loss', 'Final validation loss']:
                try:
                    metrics[key] = float(value)
                except ValueError:
                    metrics[key] = value
    
    return metrics

def analyze_overfitting():
    """Analyze overfitting across all experiments"""
    # Get all experiment directories
    experiment_dirs = sorted(glob('experiment_*'))
    
    # Collect metrics from all experiments
    all_metrics = []
    for exp_dir in experiment_dirs:
        metrics = load_training_summary(exp_dir)
        if metrics:
            all_metrics.append(metrics)
    
    # Sort by training size
    all_metrics.sort(key=lambda x: x['Training size'])
    
    # Extract data for plotting
    train_sizes = [m['Training size'] for m in all_metrics]
    train_losses = [m['Training loss at best epoch'] for m in all_metrics]
    val_losses = [m['Validation loss at best epoch'] for m in all_metrics]
    overfitting_gaps = [m['Overfitting gap'] for m in all_metrics]
    
    # Create plots
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Training and Validation Losses
    plt.subplot(2, 1, 1)
    plt.plot(train_sizes, train_losses, 'o-', label='Training Loss')
    plt.plot(train_sizes, val_losses, 'o-', label='Validation Loss')
    plt.xlabel('Training Size')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses vs Training Size')
    plt.xscale('log')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Overfitting Gap
    plt.subplot(2, 1, 2)
    plt.plot(train_sizes, overfitting_gaps, 'o-', color='red')
    plt.xlabel('Training Size')
    plt.ylabel('Overfitting Gap')
    plt.title('Overfitting Gap vs Training Size')
    plt.xscale('log')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('overfitting_analysis.png')
    plt.close()
    
    # Find optimal training size
    optimal_idx = np.argmin(overfitting_gaps)
    optimal_size = train_sizes[optimal_idx]
    
    # Save analysis results
    with open('overfitting_analysis.txt', 'w') as f:
        f.write("Overfitting Analysis\n")
        f.write("="*50 + "\n\n")
        f.write(f"Optimal Training Size: {optimal_size}\n")
        f.write(f"Reason: Smallest overfitting gap of {overfitting_gaps[optimal_idx]:.6f}\n\n")
        
        f.write("Detailed Metrics for Optimal Size:\n")
        f.write("-"*30 + "\n")
        optimal_metrics = all_metrics[optimal_idx]
        for key, value in optimal_metrics.items():
            f.write(f"{key}: {value}\n")
        
        f.write("\nMetrics for All Training Sizes:\n")
        f.write("-"*30 + "\n")
        for metrics in all_metrics:
            f.write(f"\nTraining Size: {metrics['Training size']}\n")
            f.write(f"Training Loss: {metrics['Training loss at best epoch']:.6f}\n")
            f.write(f"Validation Loss: {metrics['Validation loss at best epoch']:.6f}\n")
            f.write(f"Overfitting Gap: {metrics['Overfitting gap']:.6f}\n")

if __name__ == "__main__":
    analyze_overfitting() 