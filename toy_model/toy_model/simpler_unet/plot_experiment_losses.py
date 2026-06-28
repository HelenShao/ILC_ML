import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
from matplotlib.ticker import LogFormatter

def plot_losses(file_path, output_dir):
    # Extract the experiment number from the filename
    experiment_num = os.path.basename(file_path).split('_')[1].split('.')[0]
    
    # Read the CSV file
    df = pd.read_csv(file_path)
    
    # Create figure with linear-log scale (linear x, log y)
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    # Plot training loss with semilogy (log y-axis, linear x-axis)
    ax1.semilogy(df['epoch'], df['train_loss'], 'b-', label='Training Loss', linewidth=2)
    
    # Find minimum validation loss and its epoch
    min_val_loss = df['min_val_loss'].iloc[-1]
    min_loss_epoch = df.loc[df['val_loss'] == min_val_loss, 'epoch'].iloc[0] if min_val_loss in df['val_loss'].values else df['epoch'][df['val_loss'].idxmin()]
    
    # Plot validation loss without splitting into normal and spike values
    ax1.semilogy(df['epoch'], df['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    
    # Create a text box with statistics - positioned at the bottom of the plot
    early_spikes = df[df['epoch'] <= 20]['val_loss'].max()
    textstr = '\n'.join((
        f'Min Val Loss: {min_val_loss:.6f} (epoch {min_loss_epoch})',
        f'Early Training Spikes: {early_spikes:.2f}',
        f'Training Loss at End: {df["train_loss"].iloc[-1]:.6f}'
    ))
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    # Position the text box at the bottom left of the plot
    ax1.text(0.05, 0.05, textstr, transform=ax1.transAxes, fontsize=10,
            verticalalignment='bottom', bbox=props)
    
    # Check for large validation loss spikes
    max_val_loss = df['val_loss'].max()
    if max_val_loss > 100 * min_val_loss:
        # Add text about spikes
        ax1.text(0.5, 0.95, f"Validation loss has spikes up to {max_val_loss:.1f}",
                transform=ax1.transAxes, fontsize=10,
                ha='center', va='top', bbox=dict(boxstyle='round', facecolor='red', alpha=0.2))
    
    # Mark the minimum validation loss
    ax1.plot(min_loss_epoch, min_val_loss, 'ro', markersize=10, label=f'Min Val Loss')
    
    # Set y-axis limit to show important details
    # Use a dynamic range based on min and max values to ensure all data is visible
    val_loss_nospikes = df[df['val_loss'] < 100 * min_val_loss]['val_loss']
    if not val_loss_nospikes.empty:
        y_max = max(val_loss_nospikes.max() * 2, df['train_loss'].max() * 2)
    else:
        y_max = df['train_loss'].max() * 2
    
    y_min = min(min_val_loss / 2, df['train_loss'].min() / 2)
    ax1.set_ylim(y_min, y_max)
    
    # Add labels and title
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (log scale)', fontsize=12)
    plt.title(f'Loss Curves for {experiment_num} Training Patches', fontsize=14)
    ax1.grid(True, which="both", ls="--", alpha=0.3)
    
    # Add legend
    ax1.legend(loc='upper right')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save the figure
    output_path = os.path.join(output_dir, f'loss_curves_{experiment_num}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot for experiment {experiment_num} saved to: {os.path.abspath(output_path)}")
    
    # Return some analysis about the spikes
    early_epochs = df[df['epoch'] <= 15]
    has_early_spikes = early_epochs['val_loss'].max() > 5 * min_val_loss
    
    # Fix the error with max_spike_epoch retrieval
    max_spike_idx = df['val_loss'].idxmax()
    max_spike_epoch = df.iloc[max_spike_idx]['epoch']
    
    return {
        'experiment': experiment_num,
        'min_val_loss': min_val_loss,
        'min_val_loss_epoch': min_loss_epoch,
        'has_early_spikes': has_early_spikes,
        'max_spike': df['val_loss'].max(),
        'max_spike_epoch': max_spike_epoch,
        'final_train_loss': df['train_loss'].iloc[-1]
    }

def main():
    # Define the base directory
    base_dir = '.'
    
    # Create output directory for the plots if it doesn't exist
    output_dir = os.path.join(base_dir, 'loss_plots')
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory created at: {os.path.abspath(output_dir)}")
    print("="*80)
    
    # Find all experiment directories
    experiment_dirs = glob.glob(os.path.join(base_dir, 'experiment_*'))
    # Filter out directories that end with "_og"
    experiment_dirs = [dir for dir in experiment_dirs if not dir.endswith("_og")]
    print(f"Found {len(experiment_dirs)} experiment directories to process")
    
    # Collect analysis for summary
    analysis_results = []
    
    processed_count = 0
    for exp_dir in experiment_dirs:
        # Extract experiment number
        exp_num = os.path.basename(exp_dir).split('_')[1]
        
        # Construct the path to the losses file
        losses_file = os.path.join(exp_dir, 'results_scale_mod', f'losses_{exp_num}.txt')
        
        if os.path.exists(losses_file):
            print(f"\nProcessing experiment {exp_num}...")
            print(f"Reading loss data from: {losses_file}")
            try:
                analysis = plot_losses(losses_file, output_dir)
                analysis_results.append(analysis)
                processed_count += 1
            except Exception as e:
                print(f"Error processing {losses_file}: {str(e)}")
        else:
            print(f"\nWARNING: File not found: {losses_file}")
    
    # Create a summary plot comparing all experiments
    if processed_count > 0:
        try:
            create_summary_plot(analysis_results, output_dir)
        except Exception as e:
            print(f"Error creating summary plot: {str(e)}")
    
    print("="*80)
    print(f"Processing complete! {processed_count} plots generated.")
    print(f"All plots saved to: {os.path.abspath(output_dir)}")

def create_summary_plot(analysis_results, output_dir):
    # Sort by experiment number (converted to int)
    analysis_results.sort(key=lambda x: int(x['experiment']))
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Extract experiment sizes and minimum validation losses
    experiment_sizes = [int(analysis['experiment']) for analysis in analysis_results]
    min_val_losses = [analysis['min_val_loss'] for analysis in analysis_results]
    
    # Plot minimum validation loss vs experiment size (log y-axis, linear x-axis if few points)
    if len(experiment_sizes) > 3:
        plt.loglog(experiment_sizes, min_val_losses, 'o-', linewidth=2, markersize=10)
    else:
        plt.semilogy(experiment_sizes, min_val_losses, 'o-', linewidth=2, markersize=10)
    
    # Add labels for each point
    for i, analysis in enumerate(analysis_results):
        plt.annotate(f"{analysis['experiment']} patches",
                     (experiment_sizes[i], min_val_losses[i]),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center')
    
    # Add labels and title
    if len(experiment_sizes) > 3:
        plt.xlabel('Number of Training Patches (log scale)', fontsize=12)
    else:
        plt.xlabel('Number of Training Patches', fontsize=12)
    plt.ylabel('Minimum Validation Loss (log scale)', fontsize=12)
    plt.title('Minimum Validation Loss vs. Training Dataset Size', fontsize=14)
    plt.grid(True, which="both", ls="--", alpha=0.3)
    
    # Save the figure
    output_path = os.path.join(output_dir, 'summary_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Summary plot saved to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    main() 