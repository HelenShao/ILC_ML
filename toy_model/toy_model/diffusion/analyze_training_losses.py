import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def analyze_training_losses(losses_file_path):
    """Analyze training losses from the diffusion model"""
    
    # Load the losses data
    df = pd.read_csv(losses_file_path)
    
    print("=== DIFFUSION MODEL TRAINING ANALYSIS ===\n")
    print(f"Training completed for {len(df)} epochs")
    print(f"Final epoch: {df['epoch'].iloc[-1]}")
    print(f"Training dataset size: 10,000 samples")
    
    # Key metrics
    final_train_loss = df['train_loss'].iloc[-1]
    final_val_loss = df['val_loss'].iloc[-1]
    best_val_loss = df['min_val_loss'].iloc[-1]
    best_epoch = df.loc[df['val_loss'] == best_val_loss, 'epoch'].iloc[0]
    
    print(f"\n=== FINAL METRICS ===")
    print(f"Final Training Loss: {final_train_loss:.6f}")
    print(f"Final Validation Loss: {final_val_loss:.6f}")
    print(f"Best Validation Loss: {best_val_loss:.6f} (Epoch {best_epoch})")
    print(f"Overfitting Gap: {final_train_loss - final_val_loss:.6f}")
    
    # Loss reduction analysis
    initial_train_loss = df['train_loss'].iloc[0]
    initial_val_loss = df['val_loss'].iloc[0]
    train_loss_reduction = (initial_train_loss - final_train_loss) / initial_train_loss * 100
    val_loss_reduction = (initial_val_loss - final_val_loss) / initial_val_loss * 100
    
    print(f"\n=== LOSS REDUCTION ===")
    print(f"Training Loss Reduction: {train_loss_reduction:.2f}%")
    print(f"Validation Loss Reduction: {val_loss_reduction:.2f}%")
    
    # Learning rate analysis
    print(f"\n=== LEARNING RATE ===")
    print(f"Initial LR: {df['lr'].iloc[0]:.2e}")
    print(f"Final LR: {df['lr'].iloc[-1]:.2e}")
    print(f"LR Reduction: {df['lr'].iloc[0] / df['lr'].iloc[-1]:.1f}x")
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Diffusion Model Training Analysis (10,000 samples)', fontsize=16, fontweight='bold')
    
    # 1. Training and Validation Losses
    axes[0, 0].plot(df['epoch'], df['train_loss'], label='Training Loss', linewidth=2, alpha=0.8)
    axes[0, 0].plot(df['epoch'], df['val_loss'], label='Validation Loss', linewidth=2, alpha=0.8)
    axes[0, 0].axhline(y=best_val_loss, color='red', linestyle='--', alpha=0.7, label=f'Best Val Loss: {best_val_loss:.6f}')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Losses')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Loss difference (overfitting indicator)
    loss_diff = df['train_loss'] - df['val_loss']
    axes[0, 1].plot(df['epoch'], loss_diff, color='purple', linewidth=2)
    axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
    axes[0, 1].fill_between(df['epoch'], loss_diff, 0, alpha=0.3, color='purple')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Train Loss - Val Loss')
    axes[0, 1].set_title('Overfitting Indicator (Positive = Overfitting)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Learning rate over time
    axes[1, 0].plot(df['epoch'], df['lr'], color='green', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Loss reduction percentage over time
    train_loss_pct = (initial_train_loss - df['train_loss']) / initial_train_loss * 100
    val_loss_pct = (initial_val_loss - df['val_loss']) / initial_val_loss * 100
    
    axes[1, 1].plot(df['epoch'], train_loss_pct, label='Training Loss Reduction %', linewidth=2)
    axes[1, 1].plot(df['epoch'], val_loss_pct, label='Validation Loss Reduction %', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss Reduction (%)')
    axes[1, 1].set_title('Loss Reduction Progress')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    output_path = Path(losses_file_path).parent / 'training_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nAnalysis plot saved to: {output_path}")
    
    # Additional analysis
    print(f"\n=== DETAILED ANALYSIS ===")
    
    # Convergence analysis
    last_10_train = df['train_loss'].tail(10)
    last_10_val = df['val_loss'].tail(10)
    
    train_convergence = (last_10_train.max() - last_10_train.min()) / last_10_train.mean()
    val_convergence = (last_10_val.max() - last_10_val.min()) / last_10_val.mean()
    
    print(f"Training Loss Stability (last 10 epochs): {train_convergence:.4f}")
    print(f"Validation Loss Stability (last 10 epochs): {val_convergence:.4f}")
    
    # Memory usage analysis
    print(f"\n=== MEMORY USAGE ===")
    print(f"Average GPU Memory: {df['gpu_mem'].mean():.1f} MB")
    print(f"Average System Memory: {df['sys_mem'].mean():.1f} MB")
    print(f"Memory Usage Stable: {'Yes' if df['gpu_mem'].std() < 100 else 'No'}")
    
    # Performance insights
    print(f"\n=== PERFORMANCE INSIGHTS ===")
    
    if final_val_loss < 0.02:
        print("✅ Excellent validation loss achieved!")
    elif final_val_loss < 0.05:
        print("✅ Good validation loss achieved!")
    elif final_val_loss < 0.1:
        print("⚠️  Moderate validation loss - consider longer training")
    else:
        print("❌ High validation loss - model may need improvement")
    
    if abs(final_train_loss - final_val_loss) < 0.01:
        print("✅ Good generalization - minimal overfitting")
    elif abs(final_train_loss - final_val_loss) < 0.05:
        print("⚠️  Moderate overfitting detected")
    else:
        print("❌ Significant overfitting detected")
    
    if train_convergence < 0.1:
        print("✅ Training has converged well")
    else:
        print("⚠️  Training may still be improving")
    
    plt.show()
    
    return df

if __name__ == "__main__":
    # Analyze the losses
    losses_file = "experiment_10000/results_scale_mod_diffusion/losses_10000.txt"
    df = analyze_training_losses(losses_file) 