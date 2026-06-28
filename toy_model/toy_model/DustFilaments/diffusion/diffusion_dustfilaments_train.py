import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import math
import time
import pickle
import psutil
import os
import sys
from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from diffusers import DDPMScheduler, UNet2DConditionModel
from accelerate import Accelerator

plt.rcParams['text.usetex'] = False

def organize_numpy_arrays(input_data, target_data, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, 
                         random_state=42, shuffle=True):
    """
    Organizes input and target numpy arrays into a dictionary structure
    suitable for SimpleDataset.
    
    Args:
        input_data (np.ndarray): Input patches with shape (N, H, W) or (N, C, H, W)
        target_data (np.ndarray): Target patches with shape (N, H, W) or (N, C, H, W)
        train_ratio (float): Proportion of data for training (default: 0.8)
        val_ratio (float): Proportion of data for validation (default: 0.1)
        test_ratio (float): Proportion of data for testing (default: 0.1)
        random_state (int): Random seed for reproducibility (default: 42)
        shuffle (bool): Whether to shuffle the data before splitting (default: True)
    
    Returns:
        dict: Dictionary with structure:
            {
                'train': {'input': tensor, 'target': tensor},
                'valid': {'input': tensor, 'target': tensor},
                'test': {'input': tensor, 'target': tensor}
            }
    """
    # Ensure ratios sum to 1
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Convert to torch tensors if they aren't already
    if not isinstance(input_data, torch.Tensor):
        input_data = torch.from_numpy(input_data).float()
    if not isinstance(target_data, torch.Tensor):
        target_data = torch.from_numpy(target_data).float()
    
    # Ensure input and target have the same number of samples
    if len(input_data) != len(target_data):
        raise ValueError(f"Input and target must have same number of samples. "
                       f"Got {len(input_data)} and {len(target_data)}")
    
    # Add channel dimension if not present (assume single channel)
    if input_data.dim() == 3:
        input_data = input_data.unsqueeze(1)  # (N, H, W) -> (N, 1, H, W)
    if target_data.dim() == 3:
        target_data = target_data.unsqueeze(1)  # (N, 1, H, W)
    
    print(f"Input data shape: {input_data.shape}")
    print(f"Target data shape: {target_data.shape}")
    
    # Calculate split sizes
    n_samples = len(input_data)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val  # Remaining samples go to test
    
    print(f"Data split: Train={n_train}, Val={n_val}, Test={n_test}")
    
    # Create indices for splitting
    indices = np.arange(n_samples)
    if shuffle:
        np.random.seed(random_state)
        np.random.shuffle(indices)
    
    # Split indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    # Split the data
    train_input = input_data[train_indices]
    train_target = target_data[train_indices]
    
    val_input = input_data[val_indices]
    val_target = target_data[val_indices]
    
    test_input = input_data[test_indices]
    test_target = target_data[test_indices]
    
    # Create the dictionary structure
    data_dict = {
        'train': {
            'input': train_input,
            'target': train_target
        },
        'valid': {
            'input': val_input,
            'target': val_target
        },
        'test': {
            'input': test_input,
            'target': test_target
        }
    }
    
    print(f"Created data dictionary with:")
    print(f"  Train: {len(train_input)} samples")
    print(f"  Valid: {len(val_input)} samples")
    print(f"  Test: {len(test_input)} samples")
    
    return data_dict

class DustFilamentsDataset(Dataset):
    def __init__(self, 
                 image_dict,
                 dataset_type):
        
        self.image_dict = image_dict
        self.dataset_type = dataset_type
    
    def __len__(self):
        return len(self.image_dict[self.dataset_type]['input'])
    
    def __getitem__(self, idx):
        # Get input and target from the data dictionary
        x = self.image_dict[self.dataset_type]['input'][idx]
        y = self.image_dict[self.dataset_type]['target'][idx]
        
        # No normalization - use raw data with weight initialization instead
        return x, y

# Diffusion model architecture adapted for DustFilaments
class ClassConditionedUnet(nn.Module):
    def __init__(self, num_cond=1, sample_size=128, init_weights_stats=None):
        super().__init__()

        # Self.model is now a conditional UNet adapted for 128x128 patches
        self.model = UNet2DConditionModel(
            sample_size=sample_size,  # 128x128 patches
            in_channels=1,            # Input channels for the noisy image
            out_channels=1,           # Output channels for the predicted noise
            layers_per_block=2,       # 2 layers per UNet block
            block_out_channels=(32, 64, 128, 256),  # 4 levels for 128x128
            down_block_types=(
                "DownBlock2D",        # First block: no attention
                "DownBlock2D",        # Second block: no attention
                "DownBlock2D",        # Third block: no attention
                "DownBlock2D",        # Fourth block: no attention
            ),
            up_block_types=(
                "UpBlock2D",          # First block: no attention
                "UpBlock2D",          # Second block: no attention
                "UpBlock2D",          # Third block: no attention
                "UpBlock2D",          # Fourth block: no attention
            ),
            cross_attention_dim=64,   # Cross-attention dimension
        )

        # WEIGHT INITIALIZATION: Special initialization for the last layer using global statistics
        if init_weights_stats is not None:
            # Load train data mean and std from pickle file
            with open(init_weights_stats, 'rb') as f:
                loaded_stats_dict = pickle.load(f)
            
            print(f"Loaded Statistics for diffusion model: {loaded_stats_dict}")
            
            # Get target mean for initialization
            train_y_mean = loaded_stats_dict["train_y_mean"]
            
            # Access the last conv layer in the upsampling path
            last_conv = None
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d) and module.out_channels == 1:
                    last_conv = module
                    break
            
            if last_conv is not None:
                # Initialize weights to 0
                nn.init.zeros_(last_conv.weight)
                # Initialize bias to train_y_mean - this directly biases outputs toward this mean value
                nn.init.constant_(last_conv.bias, train_y_mean)
                print(f"Last layer initialized with bias = {train_y_mean}")
            else:
                print("Warning: Could not find final convolutional layer for weight initialization")

        # Initialize condition projection layer
        self.condition_projection = nn.Linear(1, self.model.config.cross_attention_dim)

    def forward(self, x, t, condition):
        # Shape of x: (bs, 1, 128, 128)
        # Shape of condition: (bs, 1, 128, 128)
        
        # Process condition for cross-attention
        # First, project condition to cross_attention_dim
        condition = condition.reshape(condition.shape[0], -1)  # (bs, 128*128)
        condition = condition.unsqueeze(-1)  # (bs, 128*128, 1)
        
        # Project to cross_attention_dim using the initialized layer
        condition = self.condition_projection(condition)  # (bs, 128*128, cross_attention_dim)
        
        # Feed this to the UNet alongside the timestep and return the prediction
        return self.model(x, t, encoder_hidden_states=condition).sample

def get_gpu_memory_usage():
    """Get current GPU memory usage in MB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0

def get_system_memory_usage():
    """Get current system memory usage in MB"""
    return psutil.Process().memory_info().rss / 1024**2

def train_model(image_dict, config, num_epochs=100, batch_size=32, max_grad_norm=1.0, init_weights_stats=None):
    """Train the diffusion model with the given configuration"""
    # Create output directory for this experiment
    output_dir = f"experiment_diffusion/results_dustfilaments_diffusion"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("DIFFUSION TRAINING FOR DUSTFILAMENTS")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}")
    print(f"Checkpoint files: checkpoint_<epoch>.pt")
    print(f"Final model: best_model.pt")
    print(f"Loss history: losses.txt")
    print(f"Training summary: training_summary.txt")
    print(f"{'='*60}\n")
    
    # Initialize accelerator
    accelerator = Accelerator(mixed_precision='fp16')
    device = accelerator.device
    
    # Create noise scheduler
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",  # Better than linear schedule
        beta_start=0.0001,  # Start with very small noise
        beta_end=0.02,      # End with moderate noise - this controls max noise level
        thresholding=False,  # Disable dynamic thresholding
        dynamic_thresholding_ratio=0.995,  # Threshold at 99.5th percentile
        prediction_type="epsilon",  # Predict noise directly
        variance_type="fixed_small",  # Use fixed small variance for stability
        clip_sample=False,  # Disable clipping to allow full range of values
    )
    
    print("\nUsing weight initialization approach (no normalization)")
    print(f"Weight initialization stats file: {init_weights_stats}")
    
    # Create datasets (no normalization)
    train_dataset = DustFilamentsDataset(
        image_dict=image_dict,
        dataset_type='train'
    )
    val_dataset = DustFilamentsDataset(
        image_dict=image_dict,
        dataset_type='valid'
    )
    
    # Print sample statistics to verify data
    print("\nVerifying raw data statistics:")
    train_sample = train_dataset[0]
    val_sample = val_dataset[0]
    print("Training sample:")
    print(f"Input - Mean: {train_sample[0].mean():.6f}, Std: {train_sample[0].std():.6f}")
    print(f"Target - Mean: {train_sample[1].mean():.6f}, Std: {train_sample[1].std():.6f}")
    print("Validation sample:")
    print(f"Input - Mean: {val_sample[0].mean():.6f}, Std: {val_sample[0].std():.6f}")
    print(f"Target - Mean: {val_sample[1].mean():.6f}, Std: {val_sample[1].std():.6f}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Print dataset sizes and batch counts for debugging
    print(f"\nDataset sizes:")
    print(f"Train dataset size: {len(train_dataset)}, batches: {len(train_loader)}")
    print(f"Val dataset size: {len(val_dataset)}, batches: {len(val_loader)}")
    
    # Initialize model with weight initialization
    model = ClassConditionedUnet(init_weights_stats=init_weights_stats)
    print(f"Initialized diffusion model with weight initialization")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    
    # Initialize learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Initialize gradient scaler for mixed precision training
    scaler = GradScaler()
    
    # Prepare model, optimizer, and schedulers with accelerator
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    
    # Initialize training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    start_epoch = 0
    
    # Check for existing checkpoints
    checkpoint_path = os.path.join(output_dir, 'checkpoint.pt')
    best_model_path = os.path.join(output_dir, 'best_model.pt')
    
    if os.path.exists(checkpoint_path):
        print(f"\nFound existing checkpoint: {checkpoint_path}")
        print("Loading checkpoint to resume training...")
        
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        train_losses = checkpoint['train_losses']
        val_losses = checkpoint['val_losses']
        best_val_loss = checkpoint['best_val_loss']
        
        print(f"Resuming training from epoch {start_epoch}")
        print(f"Previous best validation loss: {best_val_loss:.6f}")
    
    # Training loop
    for epoch in range(start_epoch, num_epochs):
        # Training phase
        model.train()
        batch_train_losses = []
        
        for x, y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            x, y = x.to(device), y.to(device)
            
            # Create random noise
            noise = torch.randn_like(y)
            
            # Create timesteps - sample from full range 0 to 999 (all 1000 timesteps)
            # Add small probability of getting pure noise (timestep 999)
            if np.random.random() < 0.05:  # 5% chance of pure noise
                timesteps = torch.full((y.shape[0],), 999, dtype=torch.long, device=device)
            else:
                timesteps = torch.randint(0, 1000, (y.shape[0],)).long().to(device)
            
            noisy_y = noise_scheduler.add_noise(y, noise, timesteps)
            
            optimizer.zero_grad()
            
            # Enable mixed precision training
            with autocast():
                # Get the model prediction (noise prediction)
                pred = model(noisy_y, timesteps, x)
                
                # Calculate the loss (MSE between predicted and actual noise)
                loss = F.mse_loss(pred, noise)
            
            # Backprop and update the params with mixed precision
            accelerator.backward(scaler.scale(loss))
            
            # Add gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            scaler.step(optimizer)
            scaler.update()
            
            batch_train_losses.append(loss.item())
        
        avg_train_loss = np.mean(batch_train_losses)
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        batch_val_losses = []
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                
                # Create random noise
                noise = torch.randn_like(y)
                # Create timesteps - sample from full range 0 to 999 (all 1000 timesteps)
                timesteps = torch.randint(0, 1000, (y.shape[0],)).long().to(device)
                noisy_y = noise_scheduler.add_noise(y, noise, timesteps)
                
                # Enable mixed precision for validation too
                with autocast():
                    # Get model prediction
                    pred = model(noisy_y, timesteps, x)
                    
                    # Calculate loss
                    val_loss = F.mse_loss(pred, noise)
                
                batch_val_losses.append(val_loss.item())
        
        avg_val_loss = np.mean(batch_val_losses)
        val_losses.append(avg_val_loss)
        
        # Print batch statistics for debugging
        if epoch == start_epoch:  # First epoch of this training session
            print("\nFirst epoch batch statistics:")
            print(f"Train - Mean: {avg_train_loss:.6f}, Std: {np.std(batch_train_losses):.6f}")
            print(f"Val - Mean: {avg_val_loss:.6f}, Std: {np.std(batch_val_losses):.6f}")
            print("\nSample validation batch:")
            print(f"Input shape: {x.shape}, Target shape: {y.shape}")
            print(f"Input stats - Mean: {x.mean().item():.6f}, Std: {x.std().item():.6f}")
            print(f"Target stats - Mean: {y.mean().item():.6f}, Std: {y.std().item():.6f}")
            print(f"Prediction stats - Mean: {pred.mean().item():.6f}, Std: {pred.std().item():.6f}")
            print(f"Timestep range: {timesteps.min().item()} to {timesteps.max().item()}")
            print(f"Pure noise samples (t=999): {(timesteps == 999).sum().item()}/{timesteps.shape[0]}")
        
        # Update best validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Save losses to file
        losses_path = os.path.join(output_dir, 'losses.txt')
        with open(losses_path, 'w') as f:
            f.write("epoch,train_loss,val_loss,min_val_loss,lr,gpu_mem,sys_mem,time_per_epoch\n")
            for i in range(len(train_losses)):
                f.write(f"{i+1},{train_losses[i]:.6f},{val_losses[i]:.6f},{min(val_losses[:i+1]):.6f}\n")
        
        # Save model checkpoint after each epoch
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': accelerator.unwrap_model(model).state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': avg_val_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'config': config
        }, checkpoint_path)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Best Val Loss: {best_val_loss:.6f}")
    
    # Save final model at the end of training
    final_model_path = os.path.join(output_dir, 'final_model.pt')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': accelerator.unwrap_model(model).state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_loss': avg_val_loss,
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'config': config
    }, final_model_path)
    print(f"Final model saved to {final_model_path} with validation loss: {avg_val_loss:.6f} (Best: {best_val_loss:.6f})")
    
    return train_losses, val_losses

def plot_results(train_losses, val_losses, output_dir):
    """Plot training and validation losses"""
    plt.figure(figsize=(15, 10))
    
    # Plot training and validation losses
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses')
    plt.legend()
    plt.grid(True)
    
    # Plot final validation loss
    plt.subplot(2, 1, 2)
    plt.plot(val_losses, 'o-', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title('Validation Loss Over Time')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'))
    plt.close()

def print_training_summary(train_losses, val_losses, output_dir):
    """Print a summary of training results"""
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    
    # Find best epoch and loss
    best_epoch = np.argmin(val_losses) + 1  # +1 because epochs are 1-indexed
    best_val_loss = min(val_losses)
    best_train_loss = train_losses[best_epoch - 1]
    overfitting_gap = best_train_loss - best_val_loss
    
    # Print results
    print(f"\nDataset: DustFilaments")
    print(f"Best epoch: {best_epoch}")
    print(f"Training loss at best epoch: {best_train_loss:.6f}")
    print(f"Validation loss at best epoch: {best_val_loss:.6f}")
    print(f"Overfitting gap: {overfitting_gap:.6f}")
    
    # Calculate final losses
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    print(f"\nFinal training loss: {final_train_loss:.6f}")
    print(f"Final validation loss: {final_val_loss:.6f}")
    
    # Save summary to file
    summary_path = os.path.join(output_dir, 'training_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("TRAINING SUMMARY\n")
        f.write("="*50 + "\n\n")
        f.write(f"Dataset: DustFilaments\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Training loss at best epoch: {best_train_loss:.6f}\n")
        f.write(f"Validation loss at best epoch: {best_val_loss:.6f}\n")
        f.write(f"Overfitting gap: {overfitting_gap:.6f}\n\n")
        f.write(f"Final training loss: {final_train_loss:.6f}\n")
        f.write(f"Final validation loss: {final_val_loss:.6f}\n")
        f.write("="*50 + "\n")
    
    print(f"\nSummary saved to {summary_path}")
    print("="*50 + "\n")

def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Model parameters
    config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments',
        "negative_slope": 0.01,
        "toy_model": "DustFilaments",
        "normalize": False  # No normalization, use weight initialization instead
    }
    
    print(f"\nStarting diffusion training for DustFilaments dataset...")
    print(f"Config: {config}")
    
    # Load DustFilaments data
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    
    print(f"Loading data from:")
    print(f"  Input: {input_file}")
    print(f"  Target: {target_file}")
    
    # Load the data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)
    
    print(f"Data loaded:")
    print(f"  Input shape: {input_patches.shape}")
    print(f"  Target shape: {target_patches.shape}")
    
    # Load weight initialization statistics
    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_global_pixel_statistics.npz"
    
    # Load the .npz file and convert to pickle format
    npz_data = np.load(init_weights_file)
    # Convert to dictionary format expected by architecture
    stats_dict = {
        "train_x_mean": float(npz_data['train_x_mean']),
        "train_x_std": float(npz_data['train_x_std']),
        "train_y_mean": float(npz_data['train_y_mean']),
        "train_y_std": float(npz_data['train_y_std'])
    }
    
    # Save as pickle file
    pickle_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/dust_filaments_statistics.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(stats_dict, f)
    
    print(f"Weight initialization stats loaded:")
    print(f"  train_y_mean: {stats_dict['train_y_mean']:.6f}")
    print(f"  train_y_std: {stats_dict['train_y_std']:.6f}")
    print(f"  train_x_mean: {stats_dict['train_x_mean']:.6f}")
    print(f"  train_x_std: {stats_dict['train_x_std']:.6f}")
    
    # Organize the data
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42
    )
    
    # Train the model
    train_losses, val_losses = train_model(
        image_dict, 
        config,
        num_epochs=200,
        batch_size=config["batch_size"],
        max_grad_norm=1.0,
        init_weights_stats=pickle_file
    )
    
    # Create output directory
    output_dir = "experiment_diffusion/results_dustfilaments_diffusion"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save results plot
    plot_results(train_losses, val_losses, output_dir)
    
    # Print and save training summary
    print_training_summary(train_losses, val_losses, output_dir)

if __name__ == "__main__":
    main() 