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
from sklearn.model_selection import train_test_split

# =============================================================================
# SCRIPT USAGE GUIDE - DEEPER NETWORK VERSION WITH SPATIAL CORRELATION LOSS
# =============================================================================
# This script trains a deeper U-Net model (6 layers) with an additional
# spatial correlation loss term to explicitly enforce high correlation between
# predicted and target foregrounds.
#
# USAGE:
# 1. For DustFilaments (uses pre-loaded data):
#    python unet_with_correlation_loss.py
#    - No command line arguments needed
#    - Uses full dataset with train/val split determined by data
#    - File naming: checkpoint_epoch_1_800_100.pt (for 800 train + 100 val samples)
#
# 2. Resume from best model (DustFilaments):
#    python unet_with_correlation_loss.py --resume-best
#    - Resumes from best_model_800_100.pt (model with lowest validation loss)
#
# LOSS FUNCTION:
# - Combined loss = MSE_loss + lambda * (1 - spatial_correlation)
# - lambda (correlation_weight) controls the importance of correlation term
# - Default lambda = 0.1 (tunable hyperparameter)
#
# OUTPUT:
# - Models saved in: experiment_<size>/results_<toy_model>_deeper_corr_loss/
# - Checkpoints: checkpoint_<size>.pt (replaced each epoch)
# - Best model: best_model_<size>.pt (only when improved)
# - Final model: final_model_<size>.pt (end of training)
# - Training curves: training_curves.png
# - Summary: training_summary_<size>.txt
# =============================================================================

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

def spatial_correlation_loss(pred, target):
    """
    Compute the spatial correlation loss between predicted and target patches.
    
    This loss encourages high Pearson correlation coefficient between predictions
    and targets. Returns 1 - correlation, so minimizing this maximizes correlation.
    
    Parameters:
        pred (torch.Tensor): Predicted patches, shape (B, C, H, W)
        target (torch.Tensor): Target patches, shape (B, C, H, W)
        
    Returns:
        torch.Tensor: Scalar loss value (1 - mean_correlation across batch)
    """
    # Flatten spatial dimensions for each sample in the batch
    # Shape: (B, C*H*W)
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    # Center the data (subtract mean for each sample)
    pred_centered = pred_flat - pred_flat.mean(dim=1, keepdim=True)
    target_centered = target_flat - target_flat.mean(dim=1, keepdim=True)
    
    # Compute correlation for each sample in the batch
    # Numerator: covariance
    covariance = (pred_centered * target_centered).sum(dim=1)
    
    # Denominator: product of standard deviations
    pred_std = torch.sqrt((pred_centered ** 2).sum(dim=1) + 1e-8)
    target_std = torch.sqrt((target_centered ** 2).sum(dim=1) + 1e-8)
    
    # Pearson correlation coefficient for each sample
    correlation = covariance / (pred_std * target_std + 1e-8)
    
    # Average correlation across the batch
    mean_correlation = correlation.mean()
    
    # Return 1 - correlation so that minimizing this maximizes correlation
    # Clamp to ensure correlation is in valid range [-1, 1]
    return 1.0 - mean_correlation.clamp(-1.0, 1.0)

def combined_loss(pred, target, mse_weight=1.0, correlation_weight=0.1):
    """
    Combined loss function with MSE and spatial correlation terms.
    
    Parameters:
        pred (torch.Tensor): Predicted patches, shape (B, C, H, W)
        target (torch.Tensor): Target patches, shape (B, C, H, W)
        mse_weight (float): Weight for MSE loss term (default: 1.0)
        correlation_weight (float): Weight for correlation loss term (default: 0.1)
        
    Returns:
        tuple: (total_loss, mse_loss, corr_loss, correlation_value)
    """
    # MSE loss
    mse_loss = F.mse_loss(pred, target)
    
    # Spatial correlation loss
    corr_loss = spatial_correlation_loss(pred, target)
    
    # Combined loss
    total_loss = mse_weight * mse_loss + correlation_weight * corr_loss
    
    # Calculate actual correlation value for logging (not the loss)
    correlation_value = 1.0 - corr_loss.item()
    
    return total_loss, mse_loss, corr_loss, correlation_value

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
        target_data = target_data.unsqueeze(1)  # (N, H, W) -> (N, 1, H, W)
    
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

        # Only used for d12_scaling and DustFilaments
        self.dataset_type = dataset_type 
        self.image_dict = image_dict 
        
        if toy_model not in ["scale_mod", "simple_scaling", "d12_scaling", "DustFilaments"]:
            raise ValueError("toy_model must be either 'scale_mod' or 'simple_scaling' or 'd12_scaling' or 'DustFilaments'")
        
        # Use provided seeds or generate new ones (only for synthetic data models)
        if toy_model in ["scale_mod", "simple_scaling"] and num_samples is not None:
            self.seeds = seeds if seeds is not None else [np.random.randint(0, 1000000) for _ in range(num_samples)]
        else:
            self.seeds = None
        
        # Set global statistics if provided
        self.input_mean = input_mean
        self.input_std = input_std
        self.target_mean = target_mean
        self.target_std = target_std
    
    def __len__(self):
        if self.toy_model == "d12_scaling":
            return len(self.image_dict[self.dataset_type]['target'])
        elif self.toy_model == "DustFilaments":
            return len(self.image_dict[self.dataset_type]['input'])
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
            # Input = d12 large-scale patches. Target = 2 times input 
            x = self.image_dict[self.dataset_type]['target'][idx].float()
            y = x*2

        elif self.toy_model == "DustFilaments":
            # Input  = DustFilaments small-scale patches. 
            # Target = DustFilaments large-scale patches
            x = self.image_dict[self.dataset_type]['input'][idx]
            y = self.image_dict[self.dataset_type]['target'][idx]

        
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
                init_weights_stats=None, resume_from_best=False,
                correlation_weight=0.1):
    """Train the model with the given configuration"""
    # Create output directory for this toy model with correlation loss
    output_dir = f"experiment_{train_size}/"+f"results_{config['toy_model']}_deeper_corr_loss"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save hyperparameters
    hyperparams_file = os.path.join(output_dir, 'hyperparameters.txt')
    with open(hyperparams_file, 'w') as f:
        f.write("=== HYPERPARAMETERS ===\n")
        f.write(f"correlation_weight (lambda): {correlation_weight}\n")
        f.write(f"mse_weight: 1.0\n")
        f.write(f"learning_rate: {config['learning_rate']}\n")
        f.write(f"weight_decay: {config['weight_decay']}\n")
        f.write(f"batch_size: {batch_size}\n")
        f.write(f"max_grad_norm: {max_grad_norm}\n")
        f.write("======================\n")
    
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
    
    # Generate and save seeds for reproducibility (only for synthetic data models)
    seeds_file = f'seeds_{train_size}.npz'
    train_seeds = None
    val_seeds = None
    
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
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
        num_samples=train_size if config["toy_model"] in ["scale_mod", "simple_scaling"] else None,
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
        num_samples=val_size if config["toy_model"] in ["scale_mod", "simple_scaling"] else None,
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
    train_mse_losses = []
    train_corr_losses = []
    train_correlations = []
    val_mse_losses = []
    val_corr_losses = []
    val_correlations = []
    best_val_loss = float('inf')
    start_epoch = 0
    
    # Determine file size identifier for naming
    if config["toy_model"] == "DustFilaments":
        file_size_id = f"{len(train_dataset)}_{len(val_dataset)}"
    else:
        file_size_id = str(train_size)
    
    # Check for existing checkpoint (only one checkpoint file is kept)
    checkpoint_path = os.path.join(output_dir, f'checkpoint_{file_size_id}.pt')
    best_model_path = os.path.join(output_dir, f'best_model_{file_size_id}.pt')
    
    if resume_from_best and os.path.exists(best_model_path):
        print(f"\nResuming from best model: {best_model_path}")
        print("Loading best model checkpoint...")
        
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint['best_val_loss']
        
        print(f"Resuming training from epoch {start_epoch}")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print("Note: Training history will start fresh from this point")
        
    elif os.path.exists(checkpoint_path):
        print(f"\nFound existing checkpoint: {checkpoint_path}")
        print("Loading checkpoint to resume training...")
        
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        train_losses = checkpoint['train_losses']
        val_losses = checkpoint['val_losses']
        train_mse_losses = checkpoint.get('train_mse_losses', [])
        train_corr_losses = checkpoint.get('train_corr_losses', [])
        train_correlations = checkpoint.get('train_correlations', [])
        val_mse_losses = checkpoint.get('val_mse_losses', [])
        val_corr_losses = checkpoint.get('val_corr_losses', [])
        val_correlations = checkpoint.get('val_correlations', [])
        best_val_loss = checkpoint['best_val_loss']
        
        print(f"Resuming training from epoch {start_epoch}")
        print(f"Previous best validation loss: {best_val_loss:.6f}")
    
    # Training loop
    for epoch in range(start_epoch, num_epochs):
        # Training phase
        model.train()
        batch_train_losses = []
        batch_train_mse = []
        batch_train_corr = []
        batch_train_corr_vals = []

        batch_idx = 0
        for x, y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False):
            batch_idx += 1
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)

            # Compute combined loss
            loss, mse_loss, corr_loss, corr_val = combined_loss(
                pred, y, 
                mse_weight=1.0, 
                correlation_weight=correlation_weight
            )
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            batch_train_losses.append(loss.item())
            batch_train_mse.append(mse_loss.item())
            batch_train_corr.append(corr_loss.item())
            batch_train_corr_vals.append(corr_val)
            
            # Update tqdm postfix with current loss (only for first few batches to avoid spam)
            if batch_idx <= 5:
                tqdm.write(f"Batch {batch_idx} - Total: {loss.item():.6f}, MSE: {mse_loss.item():.6f}, Corr: {corr_val:.4f}")
        
        avg_train_loss = np.mean(batch_train_losses)
        avg_train_mse = np.mean(batch_train_mse)
        avg_train_corr = np.mean(batch_train_corr)
        avg_train_corr_val = np.mean(batch_train_corr_vals)
        
        train_losses.append(avg_train_loss)
        train_mse_losses.append(avg_train_mse)
        train_corr_losses.append(avg_train_corr)
        train_correlations.append(avg_train_corr_val)
        
        print(f"Epoch {epoch+1} Train - Total: {avg_train_loss:.6f}, MSE: {avg_train_mse:.6f}, Correlation: {avg_train_corr_val:.4f}")
        
        # Validation phase
        model.eval()
        batch_val_losses = []
        batch_val_mse = []
        batch_val_corr = []
        batch_val_corr_vals = []
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                
                # Compute combined loss
                loss, mse_loss, corr_loss, corr_val = combined_loss(
                    pred, y,
                    mse_weight=1.0,
                    correlation_weight=correlation_weight
                )
                
                batch_val_losses.append(loss.item())
                batch_val_mse.append(mse_loss.item())
                batch_val_corr.append(corr_loss.item())
                batch_val_corr_vals.append(corr_val)
        
        avg_val_loss = np.mean(batch_val_losses)
        avg_val_mse = np.mean(batch_val_mse)
        avg_val_corr = np.mean(batch_val_corr)
        avg_val_corr_val = np.mean(batch_val_corr_vals)
        
        val_losses.append(avg_val_loss)
        val_mse_losses.append(avg_val_mse)
        val_corr_losses.append(avg_val_corr)
        val_correlations.append(avg_val_corr_val)
        
        # Update best validation loss and save best model if improved
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Save best model (only model state, no optimizer state to save memory)
            best_model_path = os.path.join(output_dir, f'best_model_{file_size_id}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
                'config': config,
                'correlation_weight': correlation_weight
            }, best_model_path)
            print(f"New best model saved with validation loss: {avg_val_loss:.6f}, Correlation: {avg_val_corr_val:.4f}")
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Save losses to file
        losses_path = os.path.join(output_dir, f'losses_{file_size_id}.txt')
        with open(losses_path, 'w') as f:
            f.write("epoch,train_loss,val_loss,train_mse,val_mse,train_corr_loss,val_corr_loss,train_correlation,val_correlation,min_val_loss\n")
            for i in range(len(train_losses)):
                f.write(f"{i+1},{train_losses[i]:.6f},{val_losses[i]:.6f},"
                       f"{train_mse_losses[i]:.6f},{val_mse_losses[i]:.6f},"
                       f"{train_corr_losses[i]:.6f},{val_corr_losses[i]:.6f},"
                       f"{train_correlations[i]:.6f},{val_correlations[i]:.6f},"
                       f"{min(val_losses[:i+1]):.6f}\n")
        
        # Save single checkpoint file (replaces previous checkpoint)
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': avg_val_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_mse_losses': train_mse_losses,
            'train_corr_losses': train_corr_losses,
            'train_correlations': train_correlations,
            'val_mse_losses': val_mse_losses,
            'val_corr_losses': val_corr_losses,
            'val_correlations': val_correlations,
            'config': config,
            'train_seeds': train_seeds,
            'val_seeds': val_seeds,
            'correlation_weight': correlation_weight
        }, checkpoint_path)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Best Val Loss: {best_val_loss:.6f}, "
              f"Val Correlation: {avg_val_corr_val:.4f}")
    
    # Save final model at the end of training
    final_model_path = os.path.join(output_dir, f'final_model_{file_size_id}.pt')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': avg_val_loss,
        'best_val_loss': best_val_loss,
        'config': config,
        'correlation_weight': correlation_weight
    }, final_model_path)
    print(f"Final model saved to {final_model_path} with validation loss: {avg_val_loss:.6f} (Best: {best_val_loss:.6f})")
    
    return train_losses, val_losses, train_correlations, val_correlations

def plot_results(train_sizes, all_train_losses, all_val_losses, all_train_corr, all_val_corr, output_dir):
    """Plot training and validation losses and correlations for different dataset sizes"""
    plt.figure(figsize=(15, 15))
    
    # Plot training and validation losses
    for i, size in enumerate(train_sizes):
        plt.subplot(3, 1, 1)
        plt.plot(all_train_losses[i], label=f'Train Loss (size={size})', alpha=0.7)
        plt.plot(all_val_losses[i], label=f'Val Loss (size={size})', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Combined Loss')
        plt.title('Training and Validation Losses')
        plt.legend()
        plt.grid(True)
    
    # Plot correlations
    for i, size in enumerate(train_sizes):
        plt.subplot(3, 1, 2)
        plt.plot(all_train_corr[i], label=f'Train Corr (size={size})', alpha=0.7)
        plt.plot(all_val_corr[i], label=f'Val Corr (size={size})', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Spatial Correlation')
        plt.title('Training and Validation Spatial Correlations')
        plt.legend()
        plt.grid(True)
    
    # Plot final validation loss vs dataset size
    plt.subplot(3, 1, 3)
    final_val_losses = [losses[-1] for losses in all_val_losses]
    final_val_corrs = [corrs[-1] for corrs in all_val_corr]
    
    ax1 = plt.gca()
    color = 'tab:blue'
    ax1.set_xlabel('Training Set Size')
    ax1.set_ylabel('Final Validation Loss', color=color)
    ax1.plot(train_sizes, final_val_losses, 'o-', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)
    ax1.set_xscale('log')
    
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Final Validation Correlation', color=color)
    ax2.plot(train_sizes, final_val_corrs, 's-', color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('Final Validation Metrics vs Dataset Size')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    plt.close()

def print_training_summary(train_sizes, all_train_losses, all_val_losses, all_val_corr, output_dir):
    """Print a summary of training results for a single training size"""
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    
    # Get the single training size and its losses
    train_size = train_sizes[0]
    train_losses = all_train_losses[0]
    val_losses = all_val_losses[0]
    val_corrs = all_val_corr[0]
    
    # Find best epoch and loss
    best_epoch = np.argmin(val_losses) + 1  # +1 because epochs are 1-indexed
    best_val_loss = min(val_losses)
    best_train_loss = train_losses[best_epoch - 1]
    best_val_corr = val_corrs[best_epoch - 1]
    overfitting_gap = best_train_loss - best_val_loss
    
    # Print results
    if train_size == "full_dataset":
        print(f"\nDataset: Full dataset")
    else:
        print(f"\nTraining size: {train_size}")
    print(f"Best epoch: {best_epoch}")
    print(f"Training loss at best epoch: {best_train_loss:.6f}")
    print(f"Validation loss at best epoch: {best_val_loss:.6f}")
    print(f"Validation correlation at best epoch: {best_val_corr:.6f}")
    print(f"Overfitting gap: {overfitting_gap:.6f}")
    
    # Calculate final losses
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    final_val_corr = val_corrs[-1]
    print(f"\nFinal training loss: {final_train_loss:.6f}")
    print(f"Final validation loss: {final_val_loss:.6f}")
    print(f"Final validation correlation: {final_val_corr:.6f}")
    
    # Save summary to file
    summary_path = os.path.join(output_dir, f'training_summary_{train_size}.txt')
    with open(summary_path, 'w') as f:
        f.write("TRAINING SUMMARY (WITH SPATIAL CORRELATION LOSS)\n")
        f.write("="*50 + "\n\n")
        if train_size == "full_dataset":
            f.write(f"Dataset: Full dataset\n")
        else:
            f.write(f"Training size: {train_size}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Training loss at best epoch: {best_train_loss:.6f}\n")
        f.write(f"Validation loss at best epoch: {best_val_loss:.6f}\n")
        f.write(f"Validation correlation at best epoch: {best_val_corr:.6f}\n")
        f.write(f"Overfitting gap: {overfitting_gap:.6f}\n\n")
        f.write(f"Final training loss: {final_train_loss:.6f}\n")
        f.write(f"Final validation loss: {final_val_loss:.6f}\n")
        f.write(f"Final validation correlation: {final_val_corr:.6f}\n")
        f.write("="*50 + "\n")
    
    print(f"\nSummary saved to {summary_path}")
    print("="*50 + "\n")

def main(image_dict=None, init_weights_stats=None, correlation_weight=0.1):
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
        "feature_dims": [32, 64, 128, 256, 512, 1024],  # Deeper network with 6 layers
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "DustFilaments",
        "normalize": False
    }
    
    # Parse command line arguments
    resume_from_best = False
    
    # Get train_size from command line argument (only required for synthetic data models)
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        if len(sys.argv) < 2:
            print("Usage: python unet_with_correlation_loss.py <train_size> [--resume-best] [--corr-weight <value>]")
            sys.exit(1)
        
        try:
            train_size = int(sys.argv[1])
        except ValueError:
            print("Error: train_size must be an integer")
            sys.exit(1)
        
        # Check for optional arguments
        for i, arg in enumerate(sys.argv[2:], start=2):
            if arg == "--resume-best":
                resume_from_best = True
            elif arg == "--corr-weight" and i + 1 < len(sys.argv):
                correlation_weight = float(sys.argv[i + 1])
    else:
        # For DustFilaments, train_size is not used for dataset size
        train_size = "full_dataset"
        
        # Check for optional arguments
        for i, arg in enumerate(sys.argv[1:], start=1):
            if arg == "--resume-best":
                resume_from_best = True
            elif arg == "--corr-weight" and i + 1 < len(sys.argv):
                correlation_weight = float(sys.argv[i + 1])
    
    print(f"\n{'='*60}")
    print(f"TRAINING WITH SPATIAL CORRELATION LOSS")
    print(f"{'='*60}")
    print(f"Correlation weight (lambda): {correlation_weight}")
    print(f"{'='*60}\n")
    
    # Create experiment directory
    experiment_dir = f"experiment_{train_size}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create output directory inside experiment directory
    output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}_deeper_corr_loss")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set validation size (only used for synthetic data models)
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        val_size = train_size // 5
    else:
        val_size = "full_dataset"
    
    print(f"\nStarting training with:")
    print(f"Toy model: {config['toy_model']}")
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        print(f"Train size: {train_size}")
        print(f"Val size: {val_size}")
    else:
        print(f"Using full dataset (train/val split determined by data)")
    if resume_from_best:
        print(f"Resume mode: From best model")
    print(f"Output directory: {output_dir}")
    
    # Train the model
    train_losses, val_losses, train_corrs, val_corrs = train_model(
        train_size, 
        val_size, 
        config,
        num_epochs=200,
        batch_size=config["batch_size"],
        max_grad_norm=1.0,
        image_dict=image_dict,
        init_weights_stats=init_weights_stats,
        resume_from_best=resume_from_best,
        correlation_weight=correlation_weight
    )
    
    # Save results plot
    plot_results([train_size], [train_losses], [val_losses], [train_corrs], [val_corrs], output_dir)
    
    # Print and save training summary
    print_training_summary([train_size], [train_losses], [val_losses], [val_corrs], output_dir)

if __name__ == "__main__":
    # Load DustFilaments data
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_global_pixel_statistics.npz"
    
    # Load the .npz file and convert to pickle format
    npz_data = np.load(init_weights_file)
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
    
    print("init_weights_stats['train_y_mean']", stats_dict['train_y_mean'])

    # Load data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)

    # Organize the data
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42
    )

    # Default correlation weight (can be overridden by command line)
    correlation_weight = 0.1
    
    # Check for --corr-weight argument
    for i, arg in enumerate(sys.argv):
        if arg == "--corr-weight" and i + 1 < len(sys.argv):
            correlation_weight = float(sys.argv[i + 1])
            break
    
    main(image_dict, init_weights_stats=pickle_file, correlation_weight=correlation_weight)

