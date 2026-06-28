import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pixell
from pixell import enmap, curvedsky, utils
import math
import healpy as hp
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
import pickle
import psutil
import os
import sys
from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data

plt.rcParams['text.usetex'] = False

def filter_patch(image, ell_cutoff=200, filter_dir="low_ell", pix_size=2.0):
    """
    Remove small-scale structure by filtering out spherical harmonic modes ell > ell_cutoff.
    
    Parameters:
        image (2D array): Input 256x256 pixel patch
        ell_cutoff (int): ell cutoff
        filter_dir (str): "low_ell" or "high_ell" to determine which scales to keep
        pix_size (float): Pixel size in arcminutes
        
    Returns:
        filtered_image (2D array): Filtered image
    """
    N = image.shape[0]  # Assume square patch (256x256)
    ell_scale_factor = 2.0 * np.pi
    
    # 2D Fourier Transform of the image
    image_fft = np.fft.fft2(image)  # Forward FFT
    image_fft_shifted = np.fft.fftshift(image_fft)  # Shift zero frequency to center
    
    # Create a 2D ell coordinate system using NumPy
    ones = np.ones(N)
    inds = (np.arange(N) + 0.5 - N / 2.0) / (N - 1.0)
    kX = np.outer(ones, inds) / (pix_size / 60.0 * np.pi / 180.0)
    kY = np.transpose(kX)

    K = np.sqrt(kX**2.0 + kY**2.0)
    ell_grid = K * ell_scale_factor

    # lower modes are masked out
    if filter_dir in ["high_ell", "small_scale"]:
        filter_mask = (ell_grid > ell_cutoff)

    # higher modes are masked out
    elif filter_dir in ["low_ell", "large_scale"]:
        filter_mask = (ell_grid < ell_cutoff)
    else:
        raise ValueError(f"Invalid filter_dir: {filter_dir}. Must be one of ['low_ell', 'high_ell', 'large_scale', 'small_scale']")

    # Apply filter
    filtered_fft = image_fft_shifted * filter_mask

    # Inverse Fourier Transform
    filtered_fft = np.fft.ifftshift(filtered_fft)  # Shift back
    filtered_image = np.fft.ifft2(filtered_fft).real  # Convert back to real space

    return filtered_image

def generate_map_pair(seed, ell_cutoff, nside, lmax=1000):
    # Define box parameters
    res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
    width_degrees = res_arcmin/60 * 256/2
    pix_size = res_arcmin
    box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
    shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

    # Design power spectrum and draw rand map in patch
    np.random.seed(seed)
    ells = np.arange(lmax)[2:]  # Start from ell=2 to avoid monopole and dipole
    powerspectrum = 1/ells**2
    myrandmap = curvedsky.rand_map(shape, wcs, powerspectrum)

    # Initial filter and modulation
    rand_ss = filter_patch(myrandmap, ell_cutoff, "high_ell", pix_size)
    rand_ls = filter_patch(myrandmap, ell_cutoff, "low_ell", pix_size)
    
    # Normalize large-scale component before modulation
    ls_norm = np.sqrt(np.mean(rand_ls**2))
    if ls_norm == 0:
        raise ValueError("Large-scale component has zero variance")
    mod_ss = (rand_ss * rand_ls) * (1/ls_norm)

    # Combine map
    map_final = mod_ss + rand_ls

    # Final filter (to ensure clean scale cut)
    rand_ss_new = filter_patch(map_final, ell_cutoff, "high_ell", pix_size)
    rand_ls_new = filter_patch(map_final, ell_cutoff, "low_ell", pix_size)
    
    return rand_ss_new, rand_ls_new

def calculate_dataset_statistics(num_samples=1000, ell_cutoff=200, nside=2048, lmax=1000, toy_model="scale_mod"):
    """Calculate global mean and std from a large sample of generated data"""
    print("Calculating dataset statistics...")
    all_input_data = []
    all_target_data = []
    
    # Generate a large sample of data
    for i in tqdm(range(num_samples)):
        small_map, large_map = generate_map_pair(i, ell_cutoff, nside, lmax)
        all_input_data.append(small_map)  # Always store input data
        all_target_data.append(large_map)  # Always store target data
    
    # Calculate statistics for both input and target
    all_input_data = np.array(all_input_data)
    all_target_data = np.array(all_target_data)
    
    input_mean = np.mean(all_input_data)
    input_std = np.std(all_input_data)
    target_mean = np.mean(all_target_data)
    target_std = np.std(all_target_data)
    
    print(f"Input statistics - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
    print(f"Target statistics - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    
    return input_mean, input_std, target_mean, target_std

def get_global_statistics(config):
    """Get global statistics for all experiments"""
    # Define stats file path in the specified directory
    stats_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model"
    os.makedirs(stats_dir, exist_ok=True)
    stats_file = os.path.join(stats_dir, f"stats_{config['toy_model']}.npz")
    
    # Try to load existing statistics
    if os.path.exists(stats_file):
        print(f"Loading existing statistics from {stats_file}")
        stats = np.load(stats_file)
        return (stats['input_mean'], stats['input_std'], 
                stats['target_mean'], stats['target_std'])
    
    # If statistics don't exist, compute them
    print(f"Computing new global statistics...")
    # Use a large number of samples to ensure stable statistics
    num_samples = 10000  # Fixed large number for all experiments
    input_mean, input_std, target_mean, target_std = calculate_dataset_statistics(
        num_samples=num_samples,
        ell_cutoff=config.get("ell_cutoff", 200),
        nside=config.get("nside", 2048),
        lmax=config.get("lmax", 1000),
        toy_model=config["toy_model"]
    )
    
    # Save statistics
    np.savez(stats_file, 
             input_mean=input_mean, 
             input_std=input_std,
             target_mean=target_mean,
             target_std=target_std,
             num_samples=num_samples)
    print(f"Saved statistics to {stats_file}")
    
    return input_mean, input_std, target_mean, target_std

class SimpleDataset(Dataset):
    def __init__(self, 
                 num_samples=100, 
                 ell_cutoff=200, 
                 nside=2048, 
                 lmax=1000, 
                 normalize=True, 
                 toy_model="scale_mod",
                 input_mean=None,
                 input_std=None,
                 target_mean=None,
                 target_std=None,
                 seeds=None,
                 dataset_type=None,
                 image_dict=None):
        
        self.num_samples = num_samples
        self.ell_cutoff = ell_cutoff
        self.nside = nside
        self.lmax = lmax
        self.normalize = normalize
        self.toy_model = toy_model

        # Only used for d12_scaling
        self.dataset_type = dataset_type 
        self.image_dict = image_dict 
        
        if toy_model not in ["scale_mod", "simple_scaling", "d12_scaling", "d12"]:
            raise ValueError("toy_model must be either 'scale_mod' or 'simple_scaling' or 'd12_scaling' or 'd12'")
        
        # Use provided seeds or generate new ones
        if num_samples is not None:
            self.seeds = seeds if seeds is not None else [np.random.randint(0, 1000000) for _ in range(num_samples)]
        else:
            self.seeds = None
        
        # Set global statistics if provided
        self.input_mean = input_mean
        self.input_std = input_std
        self.target_mean = target_mean
        self.target_std = target_std
    
    def __len__(self):
        if self.toy_model == "d12_scaling" or self.toy_model == "d12":
            # For d12_scaling, we multiply the length by 4 to account for rotations
            return len(self.image_dict[self.dataset_type]['target']) * 4
        else:
            return self.num_samples
    
    def _normalize(self, x, mean, std):
        """Apply z-score normalization to the input using provided statistics"""
        if mean is not None and std is not None:
            # Use global statistics
            return (x - mean) / (std + 1e-8)
        else:
            # Use per-sample statistics
            mean = x.mean()
            std = x.std()
            if std == 0:
                raise ValueError("Cannot normalize: standard deviation is zero")
            return (x - mean) / (std + 1e-8)
    
    def __getitem__(self, idx):
        if self.toy_model == "scale_mod":
            # Set the random seed for pixell
            np.random.seed(self.seeds[idx])
        
            # Generate small scale and large scale maps
            small_map, large_map = generate_map_pair(
                                    self.seeds[idx], 
                                    self.ell_cutoff, 
                                    self.nside,     
                                    self.lmax
                                )
            
            # Convert to torch tensor and add channel dimension
            x = torch.from_numpy(small_map).float()[None]  # [1, H, W]

            # Target is large-scale map
            y = torch.from_numpy(large_map).float()[None]  # [1, H, W]
        
        elif self.toy_model == "simple_scaling":
            # Set the random seed for pixell
            np.random.seed(self.seeds[idx])
        
            # Generate small scale and large scale maps
            small_map, large_map = generate_map_pair(
                                    self.seeds[idx], 
                                    self.ell_cutoff, 
                                    self.nside,     
                                    self.lmax
                                )
            
            # Convert to torch tensor and add channel dimension
            x = torch.from_numpy(small_map).float()[None]  # [1, H, W]

            # Target is just 2 times the input
            y = 2 * x

        elif self.toy_model == "d12_scaling":
            # Calculate the base index and rotation index
            base_idx = idx // 4
            rotation_idx = idx % 4
            
            # Get the base image
            x = self.image_dict[self.dataset_type]['target'][base_idx].float()
            
            # Apply rotation based on rotation_idx
            if rotation_idx == 0:  # 0 degrees (original)
                x = x
            elif rotation_idx == 1:  # 90 degrees
                x = torch.rot90(x, k=1, dims=[1, 2])
            elif rotation_idx == 2:  # 180 degrees
                x = torch.rot90(x, k=2, dims=[1, 2])
            elif rotation_idx == 3:  # 270 degrees
                x = torch.rot90(x, k=3, dims=[1, 2])
            
            # Target is 2 times the input
            y = x * 2
        
        elif self.toy_model == "d12":

            # Calculate the base index and rotation index
            base_idx = idx // 4
            rotation_idx = idx % 4
            
            # Get the base image
            x = self.image_dict[self.dataset_type]['input'][base_idx].float()
            y = self.image_dict[self.dataset_type]['target'][base_idx].float()

            # Apply rotation based on rotation_idx
            if rotation_idx == 0:  # 0 degrees (original)
                x = x
                y = y
            elif rotation_idx == 1:  # 90 degrees
                x = torch.rot90(x, k=1, dims=[1, 2])
                y = torch.rot90(y, k=1, dims=[1, 2])
            elif rotation_idx == 2:  # 180 degrees
                x = torch.rot90(x, k=2, dims=[1, 2])
                y = torch.rot90(y, k=2, dims=[1, 2])
            elif rotation_idx == 3:  # 270 degrees
                x = torch.rot90(x, k=3, dims=[1, 2])
                y = torch.rot90(y, k=3, dims=[1, 2])
        
        # Apply z-score normalization separately to input and target
        if self.normalize:
            # Normalize input
            if self.input_mean is not None and self.input_std is not None:
                x = (x - self.input_mean) / (self.input_std + 1e-8)
            else:
                x = (x - x.mean()) / (x.std() + 1e-8)
            
            # Normalize target
            if self.target_mean is not None and self.target_std is not None:
                y = (y - self.target_mean) / (self.target_std + 1e-8)
            else:
                y = (y - y.mean()) / (y.std() + 1e-8)
        
        # Reset the random seed to avoid affecting other operations
        np.random.seed()
        
        return x, y

def get_gpu_memory_usage():
    """Get current GPU memory usage in MB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0

def get_system_memory_usage():
    """Get current system memory usage in MB"""
    return psutil.Process().memory_info().rss / 1024**2

def train_model(train_size, val_size, config, num_epochs=100, 
                batch_size=32, max_grad_norm=1.0, image_dict=None,
                init_weights_stats=None):
    """Train the model with the given configuration"""
    # Create output directory for this toy model
    output_dir = f"experiment_{train_size}/"+f"results_{config['toy_model']}_128_aug"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get global statistics if normalization is enabled
    input_mean = None
    input_std = None
    target_mean = None
    target_std = None
    if config.get("normalize", True):
        print("\nComputing/Loading normalization statistics...")
        input_mean, input_std, target_mean, target_std = get_global_statistics(config)
        print(f"Input normalization - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
        print(f"Target normalization - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    else:
        print("\nNormalization is disabled")
    
    # Generate and save seeds for reproducibility
    seeds_file = f'seeds_{train_size}.npz'
    if os.path.exists(seeds_file):
        print(f"Loading existing seeds from {seeds_file}")
        seeds_data = np.load(seeds_file)
        train_seeds = seeds_data['train_seeds']
        val_seeds = seeds_data['val_seeds']
    else:
        print(f"Generating new seeds for training size {train_size}")
        train_seeds = [np.random.randint(0, 1000000) for _ in range(train_size)]
        val_seeds = [np.random.randint(0, 1000000) for _ in range(val_size)]
        np.savez(seeds_file, train_seeds=train_seeds, val_seeds=val_seeds)
        print(f"Saved seeds to {seeds_file}")
    
    # Create datasets with same statistics for both train and validation
    train_dataset = SimpleDataset(
        num_samples=train_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        seeds=train_seeds,
        dataset_type="train",
        image_dict=image_dict
    )
    val_dataset = SimpleDataset(
        num_samples=val_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,  # Use same statistics as training
        input_std=input_std,    # Use same statistics as training
        target_mean=target_mean,  # Use same statistics as training
        target_std=target_std,    # Use same statistics as training
        seeds=val_seeds,
        dataset_type="valid",
        image_dict=image_dict
    )
    
    # Print sample statistics to verify normalization
    if config.get("normalize", True):
        print("\nVerifying normalization on sample data:")
        train_sample = train_dataset[0]
        val_sample = val_dataset[0]
        print("Training sample:")
        print(f"Input - Mean: {train_sample[0].mean():.6f}, Std: {train_sample[0].std():.6f}")
        print(f"Target - Mean: {train_sample[1].mean():.6f}, Std: {train_sample[1].std():.6f}")
        print("Validation sample:")
        print(f"Input - Mean: {val_sample[0].mean():.6f}, Std: {val_sample[0].std():.6f}")
        print(f"Target - Mean: {val_sample[1].mean():.6f}, Std: {val_sample[1].std():.6f}")
    
    # Create data loaders with same batch size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Print dataset sizes and batch counts for debugging
    print(f"\nDataset sizes:")
    print(f"Train dataset size: {len(train_dataset)}, batches: {len(train_loader)}")
    print(f"Val dataset size: {len(val_dataset)}, batches: {len(val_loader)}")
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = architecture.UNET(
        config["in_channels"],
        config["out_channels"],
        config["feature_dims"],
        config["negative_slope"], 
         mean_init=init_weights_stats,
    ).to(device)
    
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
    
    # Initialize training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    start_epoch = 0
    
    # Check for existing checkpoints
    checkpoint_files = [f for f in os.listdir(output_dir) if f.startswith('checkpoint_') and f.endswith(f'_{train_size}.pt')]
    if checkpoint_files:
        # # Sort by epoch number
        # checkpoint_files.sort(key=lambda x: int(x.split('_')[1]))
        # latest_checkpoint = checkpoint_files[-1]
        # checkpoint_path = os.path.join(output_dir, latest_checkpoint)
        # print(f"\nFound existing checkpoint: {latest_checkpoint}")
        # print("Loading checkpoint to resume training...")
        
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
            optimizer.zero_grad()
            pred = model(x)

            loss = F.mse_loss(pred, y)
            # print("train loss", loss)
            # print("train pred mean", pred.mean())
            # breakpoint()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            batch_train_losses.append(loss.item())
        avg_train_loss = np.mean(batch_train_losses)
        train_losses.append(avg_train_loss)
        print("avg train loss", avg_train_loss)
        
        # Validation phase
        model.eval()
        batch_val_losses = []
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                #print("val y mean", y.mean())
                pred = model(x)
                #print("val pred mean", pred.mean())
                loss = F.mse_loss(pred, y)
                #print("val loss", loss) 
                #breakpoint()
                batch_val_losses.append(loss.item())
        
        avg_val_loss = np.mean(batch_val_losses)
        val_losses.append(avg_val_loss)
        
        # Print batch statistics for debugging
        if epoch == 0:
            print("\nFirst epoch batch statistics:")
            print(f"Train - Mean: {avg_train_loss:.6f}, Std: {np.std(batch_train_losses):.6f}")
            print(f"Val - Mean: {avg_val_loss:.6f}, Std: {np.std(batch_val_losses):.6f}")
            print("\nSample validation batch:")
            print(f"Input shape: {x.shape}, Target shape: {y.shape}")
            print(f"Input stats - Mean: {x.mean().item():.6f}, Std: {x.std().item():.6f}")
            print(f"Target stats - Mean: {y.mean().item():.6f}, Std: {y.std().item():.6f}")
            print(f"Prediction stats - Mean: {pred.mean().item():.6f}, Std: {pred.std().item():.6f}")
        
        # Update best validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Save losses to file
        losses_path = os.path.join(output_dir, f'losses_{train_size}.txt')
        with open(losses_path, 'w') as f:
            f.write("epoch,train_loss,val_loss,min_val_loss,lr,gpu_mem,sys_mem,time_per_epoch\n")
            for i in range(len(train_losses)):
                f.write(f"{i+1},{train_losses[i]:.6f},{val_losses[i]:.6f},{min(val_losses[:i+1]):.6f}\n")
        
        # Save model checkpoint after each epoch
        checkpoint_path = os.path.join(output_dir, f'checkpoint_{train_size}.pt')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': avg_val_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'config': config,
            'train_seeds': train_seeds,
            'val_seeds': val_seeds
        }, checkpoint_path)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Best Val Loss: {best_val_loss:.6f}")
    
    # Save final model at the end of training
    final_model_path = os.path.join(output_dir, f'best_model_{train_size}.pt')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': avg_val_loss,
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'config': config,
        'train_seeds': train_seeds,
        'val_seeds': val_seeds
    }, final_model_path)
    print(f"Final model saved to {final_model_path} with validation loss: {avg_val_loss:.6f} (Best: {best_val_loss:.6f})")
    
    return train_losses, val_losses

def plot_results(train_sizes, all_train_losses, all_val_losses, output_dir):
    """Plot training and validation losses for different dataset sizes"""
    plt.figure(figsize=(15, 10))
    
    # Plot training and validation losses for each size
    for i, size in enumerate(train_sizes):
        plt.subplot(2, 1, 1)
        plt.plot(all_train_losses[i], label=f'Train (size={size})')
        plt.plot(all_val_losses[i], label=f'Val (size={size})')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Losses')
        plt.legend()
        plt.grid(True)
    
    # Plot final validation loss vs dataset size
    plt.subplot(2, 1, 2)
    final_val_losses = [losses[-1] for losses in all_val_losses]
    plt.plot(train_sizes, final_val_losses, 'o-')
    plt.xlabel('Training Set Size')
    plt.ylabel('Final Validation Loss')
    plt.title('Final Validation Loss vs Dataset Size')
    plt.grid(True)
    plt.xscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'))
    plt.close()

def print_training_summary(train_sizes, all_train_losses, all_val_losses, output_dir):
    """Print a summary of training results for a single training size"""
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    
    # Get the single training size and its losses
    train_size = train_sizes[0]
    train_losses = all_train_losses[0]
    val_losses = all_val_losses[0]
    
    # Find best epoch and loss
    best_epoch = np.argmin(val_losses) + 1  # +1 because epochs are 1-indexed
    best_val_loss = min(val_losses)
    best_train_loss = train_losses[best_epoch - 1]
    overfitting_gap = best_train_loss - best_val_loss
    
    # Print results
    print(f"\nTraining size: {train_size}")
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
    summary_path = os.path.join(output_dir, f'training_summary_{train_size}.txt')
    with open(summary_path, 'w') as f:
        f.write("TRAINING SUMMARY\n")
        f.write("="*50 + "\n\n")
        f.write(f"Training size: {train_size}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Training loss at best epoch: {best_train_loss:.6f}\n")
        f.write(f"Validation loss at best epoch: {best_val_loss:.6f}\n")
        f.write(f"Overfitting gap: {overfitting_gap:.6f}\n\n")
        f.write(f"Final training loss: {final_train_loss:.6f}\n")
        f.write(f"Final validation loss: {final_val_loss:.6f}\n")
        f.write("="*50 + "\n")
    
    print(f"\nSummary saved to {summary_path}")
    print("="*50 + "\n")

def main(image_dict=None, init_weights_stats=None):
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Get train_size from command line argument
    if len(sys.argv) != 2:
        print("Usage: python unet_overfitting_test.py <train_size>")
        sys.exit(1)
    
    try:
        train_size = int(sys.argv[1])
    except ValueError:
        print("Error: train_size must be an integer")
        sys.exit(1)
    
    # Model parameters
    config = {
        "batch_size": 32,
        "learning_rate": 5e-3,
        "weight_decay": 1e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "d12",
        "normalize": False
    }
    
    # Create experiment directory
    experiment_dir = f"experiment_{train_size}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create output directory inside experiment directory
    output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}_128_aug")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set validation size to 20% of training size
    val_size = train_size // 5
    
    print(f"\nStarting training with:")
    print(f"Train size: {train_size}")
    print(f"Val size: {val_size}")
    print(f"Output directory: {output_dir}")
    
    # Train the model
    train_losses, val_losses = train_model(
        train_size, 
        val_size, 
        config,
        num_epochs=200,
        batch_size=config["batch_size"],
        max_grad_norm=1.0,
        image_dict=image_dict,
        init_weights_stats=init_weights_stats
    )
    
    # Save results plot
    plot_results([train_size], [train_losses], [val_losses], output_dir)
    
    # Print and save training summary
    print_training_summary([train_size], [train_losses], [val_losses], output_dir)

if __name__ == "__main__":
    XY_dataset = pickle.load(open(f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl", "rb"))
    freq_names = ['220.0 GHz']
    image_dict = data.organize_data_4(freq_names, XY_dataset, train_ratio=0.8)

    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_no_norm/d12_220_fg_only_200_cutoff_train_stats.pkl"
    # with open(init_weights_file, 'rb') as f:
    #     init_weights_stats = pickle.load(f)
    # print(init_weights_stats['train_y_mean'])
    # breakpoint()
    main(image_dict, init_weights_stats=init_weights_file) 