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
# SCRIPT USAGE GUIDE - DEEPER NETWORK VERSION
# =============================================================================
# This script trains a deeper U-Net model (6 layers) for different toy model configurations.
#
# USAGE:
# 1. For DustFilaments (uses pre-loaded data):
#    python unet.py
#    - No command line arguments needed
#    - Uses full dataset with train/val split determined by data
#    - File naming: checkpoint_epoch_1_800_100.pt (for 800 train + 100 val samples)
#
# 2. For synthetic models (scale_mod, simple_scaling):
#    python unet.py <train_size>
#    - Requires train_size as command line argument
#    - Generates synthetic data on-the-fly
#    - File naming: checkpoint_epoch_1_1000.pt (for train_size=1000)
#
# 3. Resume from best model (DustFilaments):
#    python unet.py --resume-best
#    - Resumes from best_model_800_100.pt (model with lowest validation loss)
#    - Training history starts fresh from that point
#
# 4. Resume from best model (synthetic models):
#    python unet.py <train_size> --resume-best
#    - Resumes from best_model_<train_size>.pt
#
# CONFIGURATIONS:
# - "DustFilaments": Maps small-scale dust filaments to large-scale features
# - "scale_mod": Maps small-scale to large-scale synthetic features
# - "simple_scaling": Simple 2x scaling of synthetic input maps
# - "d12_scaling": Uses pre-processed d12 dataset (similar to DustFilaments)
#
# NETWORK ARCHITECTURE:
# - Deeper network with 6 layers: [32, 64, 128, 256, 512, 1024]
# - Compared to original 5-layer network: [32, 64, 128, 256, 512]
#
# OUTPUT:
# - Models saved in: experiment_<size>/results_<toy_model>_deeper/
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

# Import GroupNorm architecture
sys.path.append("/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/transfer_learning")
from groupnorm_experiment import UNET_GroupNorm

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

def calculate_dataset_statistics(num_samples=1000, ell_cutoff=200, nside=1024, lmax=1000, toy_model="scale_mod"):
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
        nside=config.get("nside", 1024),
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
                 nside=1024, 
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
        
        # Note: Statistics are kept for compatibility but not used for normalization
        # since data is now normalized upfront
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
            #print(x.shape)
            #print(y/x)
            #breakpoint()

        elif self.toy_model == "DustFilaments":
            # Input  = DustFilaments small-scale patches. 
            # Target = DustFilaments large-scale patches
            x = self.image_dict[self.dataset_type]['input'][idx]
            y = self.image_dict[self.dataset_type]['target'][idx]

        # Note: Normalization is now done upfront before creating the dataset
        # Data is already normalized when it reaches this point
        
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
                pretrained_model_path=None, transfer_learning=False,
                freeze_encoder=False, freeze_decoder=False, output_dir=None,
                use_patch_norm=False, use_group_norm=False):
    """Train the model with the given configuration
    
    Args:
        pretrained_model_path (str): Path to pre-trained model for transfer learning
        transfer_learning (bool): Whether to use transfer learning
        freeze_encoder (bool): Whether to freeze encoder layers during transfer learning
        freeze_decoder (bool): Whether to freeze decoder layers during transfer learning
    """
    # Use provided output_dir or create default one
    if output_dir is None:
        output_dir = f"experiment_{train_size}/"+f"results_{config['toy_model']}"
        if transfer_learning:
            output_dir += "_transfer"
            
            # Add experiment-specific suffixes for different configurations
            experiment_suffix = []
            if freeze_encoder:
                experiment_suffix.append("freeze_enc")
            if freeze_decoder:
                experiment_suffix.append("freeze_dec")
            if use_patch_norm:
                experiment_suffix.append("patch_norm")
            else:
                experiment_suffix.append("global_norm")
            if use_group_norm:
                experiment_suffix.append("group_norm")
            else:
                experiment_suffix.append("batch_norm")
                
            if experiment_suffix:
                output_dir += "_" + "_".join(experiment_suffix)
                
    os.makedirs(output_dir, exist_ok=True)
    
    # Note: Normalization is now done upfront before creating datasets
    # Statistics are not needed here since data is already normalized
    print("\nData normalization is handled upfront before dataset creation")
    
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
    
    # Create datasets (data is already normalized upfront)
    train_dataset = SimpleDataset(
        num_samples=train_size if config["toy_model"] in ["scale_mod", "simple_scaling"] else None,
        toy_model=config["toy_model"],
        normalize=config["normalize"],  # Keep for compatibility but not used
        input_mean=None,  # Not used since data is normalized upfront
        input_std=None,
        target_mean=None,
        target_std=None,
        seeds=train_seeds,
        dataset_type="train",
        image_dict=image_dict
    )
    val_dataset = SimpleDataset(
        num_samples=val_size if config["toy_model"] in ["scale_mod", "simple_scaling"] else None,
        toy_model=config["toy_model"],
        normalize=config["normalize"],  # Keep for compatibility but not used
        input_mean=None,  # Not used since data is normalized upfront
        input_std=None,
        target_mean=None,
        target_std=None,
        seeds=val_seeds,
        dataset_type="valid",
        image_dict=image_dict
    )
    
    # Print sample statistics to verify data is already normalized
    print("\nVerifying data is already normalized:")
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
    
    if use_group_norm:
        model = UNET_GroupNorm(
            config["in_channels"],
            config["out_channels"],
            config["feature_dims"],
            config["negative_slope"], 
            mean_init=init_weights_stats,
            num_groups=8  # Default to 8 groups
        ).to(device)
        print("Using GroupNorm U-Net architecture")
    else:
        model = architecture.UNET(
            config["in_channels"],
            config["out_channels"],
            config["feature_dims"],
            config["negative_slope"], 
             mean_init=init_weights_stats,
        ).to(device)
        print("Using BatchNorm U-Net architecture")
    
    # Load pre-trained weights for transfer learning
    if transfer_learning and pretrained_model_path:
        print(f"\nLoading pre-trained model from: {pretrained_model_path}")
        if os.path.exists(pretrained_model_path):
            checkpoint = torch.load(pretrained_model_path, map_location=device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Load the pre-trained weights
            model.load_state_dict(state_dict)
            print("Successfully loaded pre-trained weights")
            
            # Freeze layers if specified
            if freeze_encoder or freeze_decoder:
                print("Freezing specified layers for transfer learning...")
                for name, param in model.named_parameters():
                    if freeze_encoder and 'encoder' in name:
                        param.requires_grad = False
                        print(f"Frozen encoder layer: {name}")
                    elif freeze_decoder and 'decoder' in name:
                        param.requires_grad = False
                        print(f"Frozen decoder layer: {name}")
                        
                # Add progressive unfreezing logic
                print("Note: Consider progressive unfreezing after initial epochs")
        else:
            print(f"Warning: Pre-trained model not found at {pretrained_model_path}")
            print("Starting with random initialization")
    
    # Initialize optimizer (only for trainable parameters)
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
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
        best_val_loss = checkpoint['best_val_loss']
        
        print(f"Resuming training from epoch {start_epoch}")
        print(f"Previous best validation loss: {best_val_loss:.6f}")
    
    # Training loop
    for epoch in range(start_epoch, num_epochs):
        # Training phase
        model.train()
        batch_train_losses = []

        batch_idx = 0
        for x, y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False):
            batch_idx += 1
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)

            loss = F.mse_loss(pred, y)
            
            # Check if predicted mean at initial epoch is close to target mean (since biases are set to 0)
            if epoch == 0 and batch_idx == 1:
                print("\n=================== First Epoch ========================")
                print(f"train pred mean: {pred.mean().item():.6f}")
                print(f"target y mean: {y.mean().item():.6f}")
                print(f"train pred mean/y mean: {pred.mean().item()/y.mean().item():.6f}")
                print("========================================================")
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            batch_train_losses.append(loss.item())
            
            # Update tqdm postfix with current loss (only for first few batches to avoid spam)
            if batch_idx <= 5:
                tqdm.write(f"Batch {batch_idx} loss: {loss.item():.6f}")
        
        avg_train_loss = np.mean(batch_train_losses)
        train_losses.append(avg_train_loss)
        print(f"Epoch {epoch+1} avg train loss: {avg_train_loss:.6f}")
        
        # Validation phase
        model.eval()
        batch_val_losses = []
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = F.mse_loss(pred, y)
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
                'transfer_learning': transfer_learning,
                'pretrained_model_path': pretrained_model_path
            }, best_model_path)
            print(f"New best model saved with validation loss: {avg_val_loss:.6f}")
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Save losses to file
        losses_path = os.path.join(output_dir, f'losses_{file_size_id}.txt')
        with open(losses_path, 'w') as f:
            f.write("epoch,train_loss,val_loss,min_val_loss,lr,gpu_mem,sys_mem,time_per_epoch\n")
            for i in range(len(train_losses)):
                f.write(f"{i+1},{train_losses[i]:.6f},{val_losses[i]:.6f},{min(val_losses[:i+1]):.6f}\n")
        
        # Save single checkpoint file (replaces previous checkpoint)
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
            'val_seeds': val_seeds,
            'transfer_learning': transfer_learning,
            'pretrained_model_path': pretrained_model_path
        }, checkpoint_path)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Best Val Loss: {best_val_loss:.6f}")
    
    # Save final model at the end of training (only if it's not already the best)
    final_model_path = os.path.join(output_dir, f'final_model_{file_size_id}.pt')
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': avg_val_loss,
        'best_val_loss': best_val_loss,
        'config': config,
        'transfer_learning': transfer_learning,
        'pretrained_model_path': pretrained_model_path
    }, final_model_path)
    print(f"Final model saved to {final_model_path} with validation loss: {avg_val_loss:.6f} (Best: {best_val_loss:.6f})")
    
    return train_losses, val_losses

def train_transfer_learning(train_size, val_size, config, pretrained_model_path,
                           num_epochs=50, batch_size=32, max_grad_norm=1.0, 
                           image_dict=None, init_weights_stats=None,
                           freeze_encoder=False, freeze_decoder=False,
                           learning_rate_factor=0.1, output_dir=None, use_patch_norm=False, use_group_norm=False):
    """Train the model using transfer learning from a pre-trained model
    
    Args:
        pretrained_model_path (str): Path to the pre-trained model
        freeze_encoder (bool): Whether to freeze encoder layers
        freeze_decoder (bool): Whether to freeze decoder layers  
        learning_rate_factor (float): Factor to multiply learning rate by for transfer learning
    """
    print(f"\n=== TRANSFER LEARNING TRAINING ===")
    print(f"Pre-trained model: {pretrained_model_path}")
    print(f"Freeze encoder: {freeze_encoder}")
    print(f"Freeze decoder: {freeze_decoder}")
    print(f"Learning rate factor: {learning_rate_factor}")
    
    # Adjust learning rate for transfer learning
    original_lr = config["learning_rate"]
    config["learning_rate"] = original_lr * learning_rate_factor
    print(f"Adjusted learning rate: {original_lr} -> {config['learning_rate']}")
    
    # Train with transfer learning
    train_losses, val_losses = train_model(
        train_size=train_size,
        val_size=val_size,
        config=config,
        num_epochs=num_epochs,
        batch_size=batch_size,
        max_grad_norm=max_grad_norm,
        image_dict=image_dict,
        init_weights_stats=init_weights_stats,
        resume_from_best=False,
        pretrained_model_path=pretrained_model_path,
        transfer_learning=True,
        freeze_encoder=freeze_encoder,
        freeze_decoder=freeze_decoder,
        output_dir=output_dir,
        use_patch_norm=use_patch_norm,
        use_group_norm=use_group_norm
    )
    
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
    if train_size == "full_dataset":
        print(f"\nDataset: Full dataset")
    else:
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
        if train_size == "full_dataset":
            f.write(f"Dataset: Full dataset\n")
        else:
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

def main_transfer_learning(pretrained_model_path, image_dict=None, init_weights_stats=None):
    """Main function for transfer learning from a pre-trained model"""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Model parameters for transfer learning
    config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024, 2048],  # Deeper network with 6 layers
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "DustFilaments",
        "normalize": False
    }
    
    # Parse command line arguments for transfer learning
    if len(sys.argv) < 2:
        print("Usage: python unet.py --transfer <pretrained_model_path> [--freeze-encoder] [--freeze-decoder] [--lr-factor <factor>]")
        sys.exit(1)
    
    # Check for transfer learning flag
    if sys.argv[1] != "--transfer":
        print("For transfer learning, use: python unet.py --transfer <pretrained_model_path>")
        sys.exit(1)
    
    pretrained_model_path = sys.argv[2]
    
    # Parse additional transfer learning options
    freeze_encoder = "--freeze-encoder" in sys.argv
    freeze_decoder = "--freeze-decoder" in sys.argv
    use_patch_norm_flag = "--patch-norm" in sys.argv
    use_group_norm_flag = "--group-norm" in sys.argv
    
    # Parse learning rate factor
    lr_factor = 0.1  # Default
    if "--lr-factor" in sys.argv:
        lr_factor_idx = sys.argv.index("--lr-factor")
        if lr_factor_idx + 1 < len(sys.argv):
            try:
                lr_factor = float(sys.argv[lr_factor_idx + 1])
            except ValueError:
                print("Error: lr-factor must be a float")
                sys.exit(1)
    
    # For DustFilaments, use full dataset
    train_size = "full_dataset"
    val_size = "full_dataset"
    
    # Create experiment directory
    experiment_dir = f"experiment_{train_size}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create output directory inside experiment directory
    output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}_transfer")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nStarting transfer learning with:")
    print(f"Pre-trained model: {pretrained_model_path}")
    print(f"Toy model: {config['toy_model']}")
    print(f"Freeze encoder: {freeze_encoder}")
    print(f"Freeze decoder: {freeze_decoder}")
    print(f"Learning rate factor: {lr_factor}")
    print(f"Output directory: {output_dir}")
    
    # Determine experimental options
    use_patch_norm = "--patch-norm" in sys.argv
    use_group_norm = "--group-norm" in sys.argv
    
    # Train the model with transfer learning
    train_losses, val_losses = train_transfer_learning(
        train_size=train_size,
        val_size=val_size,
        config=config,
        pretrained_model_path=pretrained_model_path,
        num_epochs=100,  # Fewer epochs for transfer learning
        batch_size=config["batch_size"],
        max_grad_norm=1.0,
        image_dict=image_dict,
        init_weights_stats=init_weights_stats,
        freeze_encoder=freeze_encoder,
        freeze_decoder=freeze_decoder,
        learning_rate_factor=lr_factor,
        output_dir=output_dir,
        use_patch_norm=use_patch_norm,
        use_group_norm=use_group_norm
    )
    
    # Save results plot
    plot_results([train_size], [train_losses], [val_losses], output_dir)
    
    # Print and save training summary
    print_training_summary([train_size], [train_losses], [val_losses], output_dir)

def main(image_dict=None, init_weights_stats=None):
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Check if this is a transfer learning run
    if len(sys.argv) > 1 and sys.argv[1] == "--transfer":
        if len(sys.argv) < 3:
            print("Usage: python unet.py --transfer <pretrained_model_path>")
            sys.exit(1)
        pretrained_model_path = sys.argv[2]
        main_transfer_learning(pretrained_model_path, image_dict, init_weights_stats)
        return
    
    # Model parameters
    config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024, 2048],  # Deeper network with 7 layers
        # "feature_dims": [32, 64, 128, 256],  # Alternative for 128x128 inputs (shallower network)
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "DustFilaments",  # Changed from "d12_scaling" to "DustFilaments"
        "normalize": True  # Data is normalized upfront, this flag is kept for compatibility
    }
    
    # Parse command line arguments
    resume_from_best = False
    use_group_norm_pretrain = "--group-norm" in sys.argv
    
    # Get train_size from command line argument (only required for synthetic data models)
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        if len(sys.argv) < 2:
            print("Usage: python unet.py <train_size> [--resume-best] [--group-norm]")
            sys.exit(1)
        
        try:
            # Find the first argument that's a number (skip flags)
            train_size = None
            for arg in sys.argv[1:]:
                if not arg.startswith('--'):
                    train_size = int(arg)
                    break
            if train_size is None:
                raise ValueError("No train_size provided")
        except ValueError:
            print("Error: train_size must be an integer")
            sys.exit(1)
        
        # Check for --resume-best flag
        if "--resume-best" in sys.argv:
            resume_from_best = True
    else:
        # For DustFilaments and d12_scaling, train_size is not used for dataset size
        # but we still need it for directory naming - use a placeholder
        train_size = "full_dataset"
        
        # Check for --resume-best flag
        if "--resume-best" in sys.argv:
            resume_from_best = True
    
    # Create experiment directory
    experiment_dir = f"experiment_{train_size}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create output directory inside experiment directory
    # Use separate folder for normalized pre-training and GroupNorm experiments
    if config["normalize"]:
        if use_group_norm_pretrain:
            output_dir = os.path.join(experiment_dir, "pretrain_normalized_group_norm")
        else:
            output_dir = os.path.join(experiment_dir, "pretrain_normalized")
    else:
        if use_group_norm_pretrain:
            output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}_group_norm")
        else:
            output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set validation size (only used for synthetic data models)
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        val_size = train_size // 5
    else:
        val_size = "full_dataset"  # Placeholder for non-synthetic models
    
    print(f"\nStarting training with:")
    print(f"Toy model: {config['toy_model']}")
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        print(f"Train size: {train_size}")
        print(f"Val size: {val_size}")
    else:
        print(f"Using full dataset (train/val split determined by data)")
    if resume_from_best:
        print(f"Resume mode: From best model")
    print(f"Normalization: {'Enabled' if config['normalize'] else 'Disabled'}")
    print(f"Architecture: {'GroupNorm U-Net' if use_group_norm_pretrain else 'BatchNorm U-Net'}")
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
        init_weights_stats=init_weights_stats,
        resume_from_best=resume_from_best,
        output_dir=output_dir,
        use_group_norm=use_group_norm_pretrain
    )
    
    # Save results plot
    plot_results([train_size], [train_losses], [val_losses], output_dir)
    
    # Print and save training summary
    print_training_summary([train_size], [train_losses], [val_losses], output_dir)

def plot_pixel_distributions(image_dict, save_dir="./"):
    """
    Plot histograms of pixel value distributions for normalized input and target data
    across train, valid, and test datasets.
    
    Args:
        image_dict: Dictionary containing train/valid/test splits with input/target data
        save_dir: Directory to save the plots
    """
    # Create figure with subplots
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('Pixel Value Distributions After Normalization', fontsize=16, fontweight='bold')
    
    # Color scheme: salmon for small-scales (input), skyblue for large-scales (target)
    input_color = 'salmon'
    target_color = 'skyblue'
    alpha = 0.7
    
    datasets = ['train', 'valid', 'test']
    
    for i, dataset in enumerate(datasets):
        # Get normalized data
        input_data = image_dict[dataset]['input'].numpy().flatten()
        target_data = image_dict[dataset]['target'].numpy().flatten()
        
        # Plot input distribution (small-scales - salmon)
        axes[i, 0].hist(input_data, bins=100, alpha=alpha, 
                       color=input_color, density=True, edgecolor='black', linewidth=0.5)
        axes[i, 0].set_title(f'{dataset.capitalize()} Set - Small-Scale (Input) Distribution')
        axes[i, 0].set_xlabel('Normalized Pixel Values')
        axes[i, 0].set_ylabel('Density')
        axes[i, 0].grid(True, alpha=0.3)
        
        # Add statistics text
        mean_input = np.mean(input_data)
        std_input = np.std(input_data)
        axes[i, 0].text(0.02, 0.98, f'Mean: {mean_input:.4f}\nStd: {std_input:.4f}', 
                       transform=axes[i, 0].transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Plot target distribution (large-scales - skyblue)
        axes[i, 1].hist(target_data, bins=100, alpha=alpha, 
                       color=target_color, density=True, edgecolor='black', linewidth=0.5)
        axes[i, 1].set_title(f'{dataset.capitalize()} Set - Large-Scale (Target) Distribution')
        axes[i, 1].set_xlabel('Normalized Pixel Values')
        axes[i, 1].set_ylabel('Density')
        axes[i, 1].grid(True, alpha=0.3)
        
        # Add statistics text
        mean_target = np.mean(target_data)
        std_target = np.std(target_data)
        axes[i, 1].text(0.02, 0.98, f'Mean: {mean_target:.4f}\nStd: {std_target:.4f}', 
                       transform=axes[i, 1].transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Add standard normal reference for train set
        if dataset == 'train':
            x_range = np.linspace(-4, 4, 1000)
            standard_normal = (1/np.sqrt(2*np.pi)) * np.exp(-0.5 * x_range**2)
            axes[i, 0].plot(x_range, standard_normal, 'r--', linewidth=2, 
                          label='Standard Normal', alpha=0.8)
            axes[i, 1].plot(x_range, standard_normal, 'r--', linewidth=2, 
                          label='Standard Normal', alpha=0.8)
            axes[i, 0].legend()
            axes[i, 1].legend()
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/pixel_distributions_normalized.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*80)
    print("PIXEL DISTRIBUTION SUMMARY STATISTICS")
    print("="*80)
    
    for dataset in datasets:
        input_data = image_dict[dataset]['input'].numpy().flatten()
        target_data = image_dict[dataset]['target'].numpy().flatten()
        
        print(f"\n{dataset.upper()} SET:")
        print(f"  Small-Scale (Input)  - Mean: {np.mean(input_data):8.4f}, Std: {np.std(input_data):8.4f}, "
              f"Min: {np.min(input_data):8.4f}, Max: {np.max(input_data):8.4f}")
        print(f"  Large-Scale (Target) - Mean: {np.mean(target_data):8.4f}, Std: {np.std(target_data):8.4f}, "
              f"Min: {np.min(target_data):8.4f}, Max: {np.max(target_data):8.4f}")
    
    print("="*80)

def compute_dataset_statistics(image_dict, dataset_name):
    """
    Compute and save train dataset statistics for normalization.
    
    Args:
        image_dict: Dictionary containing train/valid/test splits
        dataset_name: Name of the dataset (for file naming and logging)
    
    Returns:
        tuple: (train_input_mean, train_input_std, train_target_mean, train_target_std, train_stats_file)
    """
    print("\n" + "="*80)
    print(f"STEP 2: Computing global pixel statistics from {dataset_name.upper()} TRAIN SET ONLY")
    print("="*80)
    
    # Extract train data for computing statistics
    train_input = image_dict['train']['input'].numpy()
    train_target = image_dict['train']['target'].numpy()
    
    # Flatten all train patches to get all pixels
    train_input_flat = train_input.flatten()
    train_target_flat = train_target.flatten()
    
    # Compute global statistics from train set only
    train_input_mean = np.mean(train_input_flat)
    train_input_std = np.std(train_input_flat)
    train_target_mean = np.mean(train_target_flat)
    train_target_std = np.std(train_target_flat)
    
    print(f"Train input statistics - Mean: {train_input_mean:.6f}, Std: {train_input_std:.6f}")
    print(f"Train target statistics - Mean: {train_target_mean:.6f}, Std: {train_target_std:.6f}")
    print(f"Train input pixels: {len(train_input_flat):,}")
    print(f"Train target pixels: {len(train_target_flat):,}")
    
    # Create statistics dictionary in the same format as the existing file
    train_stats_dict = {
        "train_x_mean": float(train_input_mean),
        "train_x_std": float(train_input_std),
        "train_y_mean": float(train_target_mean),
        "train_y_std": float(train_target_std)
    }
    
    # Save train-only statistics to appropriate file
    if dataset_name.lower() == "pysm_d12":
        train_stats_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_train_only_pixel_statistics.pkl"
    else:
        train_stats_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/train_only_pixel_statistics.pkl"
    
    with open(train_stats_file, 'wb') as f:
        pickle.dump(train_stats_dict, f)
    print(f"Saved {dataset_name} train-only statistics to: {train_stats_file}")
    
    return train_input_mean, train_input_std, train_target_mean, train_target_std, train_stats_file

def patch_normalize(patches):
    """
    Normalize each patch individually to have zero mean and unit variance.
    This addresses the dynamic range differences between datasets.
    
    Args:
        patches: numpy array of shape (N, H, W)
    
    Returns:
        normalized_patches: numpy array of same shape
    """
    normalized_patches = np.zeros_like(patches)
    
    for i in range(patches.shape[0]):
        patch = patches[i]
        
        # Compute patch-level statistics
        patch_mean = np.mean(patch)
        patch_std = np.std(patch)
        
        # Normalize this patch
        if patch_std > 1e-8:  # Avoid division by zero
            normalized_patches[i] = (patch - patch_mean) / patch_std
        else:
            normalized_patches[i] = patch - patch_mean
            
    return normalized_patches

def normalize_datasets(image_dict, train_input_mean, train_input_std, train_target_mean, train_target_std, dataset_name, use_patch_normalization=False):
    """
    Normalize all datasets using train statistics or patch-level normalization.
    
    Args:
        image_dict: Dictionary containing train/valid/test splits
        train_input_mean, train_input_std: Train input statistics (used for global normalization)
        train_target_mean, train_target_std: Train target statistics (used for global normalization)
        dataset_name: Name of the dataset (for logging)
        use_patch_normalization: If True, use patch-level normalization instead of global
    """
    print("\n" + "="*80)
    if use_patch_normalization:
        print(f"STEP 3: Normalizing all {dataset_name} datasets using PATCH-LEVEL NORMALIZATION")
        print("This addresses dynamic range differences found in the analysis!")
    else:
        print(f"STEP 3: Normalizing all {dataset_name} datasets using GLOBAL TRAIN STATISTICS")
    print("="*80)
    
    normalization_type = "patch-level" if use_patch_normalization else "global"
    print(f"Normalizing {dataset_name} train, valid, and test sets using {normalization_type} normalization...")
    
    # Normalize all datasets
    for split_name in ['train', 'valid', 'test']:
        print(f"\nNormalizing {split_name} set...")
        
        # Get the data
        input_data = image_dict[split_name]['input'].numpy()
        target_data = image_dict[split_name]['target'].numpy()
        
        if use_patch_normalization:
            # Patch-level normalization - each patch gets normalized individually
            normalized_input = patch_normalize(input_data)
            normalized_target = patch_normalize(target_data)
        else:
            # Global normalization using train statistics
            normalized_input = (input_data - train_input_mean) / (train_input_std + 1e-8)
            normalized_target = (target_data - train_target_mean) / (train_target_std + 1e-8)
        
        # Convert back to tensors and update the image_dict
        image_dict[split_name]['input'] = torch.from_numpy(normalized_input).float()
        image_dict[split_name]['target'] = torch.from_numpy(normalized_target).float()
        
        # Compute statistics for verification
        flat_input = normalized_input.flatten()
        flat_target = normalized_target.flatten()
        
        print(f"  {split_name} input after normalization - Mean: {np.mean(flat_input):.6f}, Std: {np.std(flat_input):.6f}")
        print(f"  {split_name} target after normalization - Mean: {np.mean(flat_target):.6f}, Std: {np.std(flat_target):.6f}")
        
        if use_patch_normalization:
            # Additional statistics for patch normalization
            input_patch_means = np.array([np.mean(normalized_input[i]) for i in range(normalized_input.shape[0])])
            input_patch_stds = np.array([np.std(normalized_input[i]) for i in range(normalized_input.shape[0])])
            print(f"  {split_name} input patch statistics - Mean of means: {np.mean(input_patch_means):.6f}, Std of stds: {np.std(input_patch_stds):.6f}")

def plot_combined_distributions(image_dict, save_dir="./"):
    """
    Plot combined histograms showing all three datasets on the same plots
    for easier comparison of distributions.
    """
    # Create figure with two subplots (input and target)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Normalized Pixel Value Distributions - All Datasets', fontsize=16, fontweight='bold')
    
    # Colors for datasets, keeping salmon/skyblue theme with different intensities
    colors = {'train': 'darkred', 'valid': 'darkorange', 'test': 'darkgreen'}
    datasets = ['train', 'valid', 'test']
    
    # Plot small-scale (input) distributions - salmon theme
    ax1.set_facecolor('#fff5f5')  # Very light salmon background
    for dataset in datasets:
        input_data = image_dict[dataset]['input'].numpy().flatten()
        ax1.hist(input_data, bins=100, alpha=0.6, color=colors[dataset], 
                density=True, label=f'{dataset.capitalize()} (μ={np.mean(input_data):.3f}, σ={np.std(input_data):.3f})',
                edgecolor='black', linewidth=0.5)
    
    ax1.set_title('Small-Scale (Input) Data Distributions', color='salmon', fontweight='bold')
    ax1.set_xlabel('Normalized Pixel Values')
    ax1.set_ylabel('Density')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add standard normal reference
    x_range = np.linspace(-4, 4, 1000)
    standard_normal = (1/np.sqrt(2*np.pi)) * np.exp(-0.5 * x_range**2)
    ax1.plot(x_range, standard_normal, 'r--', linewidth=2, label='Standard Normal', alpha=0.8)
    
    # Plot large-scale (target) distributions - skyblue theme
    ax2.set_facecolor('#f0f8ff')  # Very light skyblue background
    for dataset in datasets:
        target_data = image_dict[dataset]['target'].numpy().flatten()
        ax2.hist(target_data, bins=100, alpha=0.6, color=colors[dataset], 
                density=True, label=f'{dataset.capitalize()} (μ={np.mean(target_data):.3f}, σ={np.std(target_data):.3f})',
                edgecolor='black', linewidth=0.5)
    
    ax2.set_title('Large-Scale (Target) Data Distributions', color='skyblue', fontweight='bold')
    ax2.set_xlabel('Normalized Pixel Values')
    ax2.set_ylabel('Density')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add standard normal reference
    ax2.plot(x_range, standard_normal, 'r--', linewidth=2, label='Standard Normal', alpha=0.8)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/combined_pixel_distributions_normalized.png', dpi=300, bbox_inches='tight')
    plt.show()
    
if __name__ == "__main__":
    # Check if this is transfer learning mode
    is_transfer_learning = len(sys.argv) > 1 and sys.argv[1] == "--transfer"
    
    if is_transfer_learning:
        # Load pysm_d12 data for transfer learning
        print("\n" + "="*80)
        print("LOADING PYSM_D12 DATA FOR TRANSFER LEARNING")
        print("="*80)
        
        small_patches_Bmode = np.load("/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_small.npy")
        large_patches_Bmode = np.load("/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_large.npy")
        
        print(f"Raw pysm_d12 data shapes: Input={small_patches_Bmode.shape}, Target={large_patches_Bmode.shape}")
        print(f"Raw input stats - Mean: {np.mean(small_patches_Bmode):.6f}, Std: {np.std(small_patches_Bmode):.6f}")
        print(f"Raw target stats - Mean: {np.mean(large_patches_Bmode):.6f}, Std: {np.std(large_patches_Bmode):.6f}")
        
        # First, organize the data into train/valid/test splits WITHOUT normalization
        print("\n" + "="*80)
        print("STEP 1: Splitting pysm_d12 data into train/valid/test sets")
        print("="*80)
        
        image_dict = organize_numpy_arrays(
            input_data=small_patches_Bmode,
            target_data=large_patches_Bmode,
            train_ratio=0.8,
            val_ratio=0.1, 
            test_ratio=0.1,
            random_state=42
        )
    else:
        # Load DustFilaments data for pre-training
        print("\n" + "="*80)
        print("LOADING DUSTFILAMENTS DATA FOR PRE-TRAINING")
        print("="*80)
        
        #XY_dataset = pickle.load(open(f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl", "rb"))
        #freq_names = ['220.0 GHz']
        #image_dict = data.organize_data_4(freq_names, XY_dataset, train_ratio=0.8)

        #init_weights_file = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/d12_220_dust_only_200_cutoff_train_stats_simple_scaling.pkl"
        # with open(init_weights_file, 'rb') as f:
        #     init_weights_stats = pickle.load(f)
        # print(init_weights_stats['train_y_mean'])
        # breakpoint()

        # Load your DustFilaments data (replace with your actual data loading)
        input_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_patches/concatenated_all_patches_small.npy"  # Shape: (N, 128, 128)
        target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"  # Shape: (N, 128, 128)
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
        
        print("init_weights_stats['train_y_mean']", stats_dict['train_y_mean'])

        # Load the raw data
        input_patches = np.load(input_file)
        target_patches = np.load(target_file)
        
        print(f"Raw DustFilaments data shapes: Input={input_patches.shape}, Target={target_patches.shape}")
        print(f"Raw input stats - Mean: {np.mean(input_patches):.6f}, Std: {np.std(input_patches):.6f}")
        print(f"Raw target stats - Mean: {np.mean(target_patches):.6f}, Std: {np.std(target_patches):.6f}")
        
        # First, organize the data into train/valid/test splits WITHOUT normalization
        print("\n" + "="*80)
        print("STEP 1: Splitting DustFilaments data into train/valid/test sets")
        print("="*80)
        
        image_dict = organize_numpy_arrays(
            input_data=input_patches,
            target_data=target_patches,
            train_ratio=0.8,
            val_ratio=0.1, 
            test_ratio=0.1,
            random_state=42
        )
    
    # Determine dataset name based on mode
    dataset_name = "pysm_d12" if is_transfer_learning else "DustFilaments"
    
    # Compute dataset statistics using the refactored function
    train_input_mean, train_input_std, train_target_mean, train_target_std, train_stats_file = compute_dataset_statistics(
        image_dict, dataset_name
    )
    
    normalize_enabled = True  # Set this to True to enable normalization
    
    # Initialize pickle_file variable to avoid scope issues
    pickle_file = None
    
    if normalize_enabled:
        # Determine normalization strategy
        if is_transfer_learning:
            # Check if patch normalization flag was specified
            use_patch_norm = "--patch-norm" in sys.argv
            if use_patch_norm:
                print("Using PATCH-LEVEL normalization for transfer learning (--patch-norm flag detected)")
            else:
                print("Using GLOBAL normalization for transfer learning (use --patch-norm for patch-level)")
        else:
            # Always use global normalization for pre-training
            use_patch_norm = False
            print("Using GLOBAL normalization for pre-training")
        
        # Normalize datasets using the refactored function
        normalize_datasets(image_dict, train_input_mean, train_input_std, train_target_mean, train_target_std, dataset_name, use_patch_normalization=use_patch_norm)
        
        print("\n" + "="*80)
        print("STEP 4: Verification of normalization")
        print("="*80)
        
        # Verify train set follows standard normal distribution
        train_input_norm = image_dict['train']['input'].numpy().flatten()
        train_target_norm = image_dict['train']['target'].numpy().flatten()
        
        print("TRAIN SET (should follow standard normal distribution):")
        print(f"  Input - Mean: {np.mean(train_input_norm):.6f}, Std: {np.std(train_input_norm):.6f}")
        print(f"  Target - Mean: {np.mean(train_target_norm):.6f}, Std: {np.std(train_target_norm):.6f}")
        
        # Check valid and test sets (will not necessarily follow standard normal)
        for split_name in ['valid', 'test']:
            split_input_norm = image_dict[split_name]['input'].numpy().flatten()
            split_target_norm = image_dict[split_name]['target'].numpy().flatten()
            
            print(f"\n{split_name.upper()} SET (normalized with train stats, may deviate from standard normal):")
            print(f"  Input - Mean: {np.mean(split_input_norm):.6f}, Std: {np.std(split_input_norm):.6f}")
            print(f"  Target - Mean: {np.mean(split_target_norm):.6f}, Std: {np.std(split_target_norm):.6f}")
        
        # Set weight initialization to None since data is already normalized
        pickle_file = None
        print("\nNormalization enabled - weight initialization disabled")
        print("="*80)
        
        # Generate histograms of pixel value distributions
        print("\n" + "="*80)
        print(f"STEP 5: Generating {dataset_name} pixel distribution histograms")
        print("="*80)
        plot_pixel_distributions(image_dict, save_dir="/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/transfer_learning")
        plot_combined_distributions(image_dict, save_dir="/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/transfer_learning")
        
    else:
        print("\nNormalization disabled - using raw data")
        # Use weight initialization when normalization is disabled
        pickle_file = train_stats_file
        print("Weight initialization enabled")

    main(image_dict, init_weights_stats=pickle_file) 