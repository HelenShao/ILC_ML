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
from scipy.ndimage import gaussian_filter

# =============================================================================
# SCRIPT USAGE GUIDE - ILC FOREGROUND RECONSTRUCTION VERSION
# =============================================================================
# This script trains a deeper U-Net model (6 layers) with ILC foreground reconstruction.
# The model now takes 5 input channels:
# - Channel 1: Small-scale foreground patches (original input)
# - Channels 2-5: ILC foreground reconstructions from 4 frequency bands
#
# KEY MODIFICATIONS FROM ORIGINAL:
# 1. Added ILC foreground reconstruction pipeline using 4 frequency bands
# 2. Modified data loading to include frequency data files
# 3. Added CMB realization generation (placeholder function)
# 4. Modified input channels from 1 to 5
# 5. Updated data organization to concatenate ILC reconstructions with input patches
# =============================================================================
#
# USAGE:
# 1. For DustFilaments with ILC (uses pre-loaded data):
#    python unet_ilc.py
#    - No command line arguments needed
#    - Uses full dataset with train/val split determined by data
#    - File naming: checkpoint_epoch_1_800_100.pt (for 800 train + 100 val samples)
#
# 2. For synthetic models (scale_mod, simple_scaling):
#    python unet_ilc.py <train_size>
#    - Requires train_size as command line argument
#    - Generates synthetic data on-the-fly
#    - File naming: checkpoint_epoch_1_1000.pt (for train_size=1000)
#
# 3. Resume from best model (DustFilaments):
#    python unet_ilc.py --resume-best
#    - Resumes from best_model_800_100.pt (model with lowest validation loss)
#    - Training history starts fresh from that point
#
# 4. Resume from best model (synthetic models):
#    python unet_ilc.py <train_size> --resume-best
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
# - Input channels: 5 (1 small-scale + 4 ILC foreground reconstructions)
# - Output channels: 1 (large-scale features)
#
# OUTPUT:
# - Models saved in: experiment_<size>/results_<toy_model>_ilc/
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

def generate_cmb_realizations(num_realizations, patch_size=128, seed=42):
    """
    Generate random CMB realizations for ILC foreground reconstruction using CAMB power spectrum.
    
    Parameters:
        num_realizations (int): Number of CMB realizations to generate
        patch_size (int): Size of each patch (default: 128x128)
        seed (int): Random seed for reproducibility
        
    Returns:
        cmb_realizations (np.ndarray): Array of shape (num_realizations, patch_size, patch_size)
    """
    print(f"Generating {num_realizations} CMB realizations using CAMB power spectrum...")
    
    # Use the same parameters as in cmb_draw_test.py
    nside = 1024
    res_arcmin = int(hp.nside2resol(nside, arcmin=True))  # nside resolution in arcminutes
    stamp_size_pixels = patch_size  # Use the provided patch_size
    pix_size = res_arcmin
    
    print(f"Using parameters: nside={nside}, res_arcmin={res_arcmin}, stamp_size_pixels={stamp_size_pixels}")
    
    # Load CAMB power spectrum
    theory_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"
    lmax = 1000  # Maximum ell value
    
    try:
        ell, DlTT, DlEE, DlBB, DlTE = np.loadtxt(theory_file, usecols=(0,1,2,3,4), unpack=True)
        ell, DlTT, DlEE, DlBB, DlTE = ell[:lmax+1], DlTT[:lmax+1], DlEE[:lmax+1], DlBB[:lmax+1], DlTE[:lmax+1]
        cl_scaling = ell * (ell + 1) / (2 * np.pi)
        
        # Compute C_ell values
        cl_tt = DlTT / cl_scaling
        cl_ee = DlEE / cl_scaling
        cl_bb = DlBB / cl_scaling
        cl_te = DlTE / cl_scaling
        
        # Set the first two elements of each array to 0
        cl_tt[0] = 0.0
        cl_ee[0] = 0.0
        cl_bb[0] = 0.0
        cl_te[0] = 0.0
        
        print(f"Loaded CAMB power spectrum with lmax={lmax}")
        
    except FileNotFoundError:
        print(f"Warning: CAMB theory file not found at {theory_file}")
        print("Falling back to simple power spectrum")
        # Fallback to simple power spectrum if CAMB file not found
        ell = np.arange(2, lmax+1)
        cl_tt = 1 / ell**2
        cl_bb = 1 / ell**2
    
    def generate_rand_map(res_arcmin, theory_cl, stamp_size_pixels, seed):
        """Generate a single random CMB map using pixell"""
        # Define box parameters
        width_degrees = res_arcmin/60 * stamp_size_pixels/2
        pix_size = res_arcmin
        box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
        shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

        # Design power spectrum and draw rand map in patch
        np.random.seed(seed)
        rand_map = curvedsky.rand_map(shape, wcs, theory_cl)
        return rand_map
    
    # Generate CMB realizations
    cmb_realizations = np.zeros((num_realizations, patch_size, patch_size))
    
    for i in tqdm(range(num_realizations), desc="Generating CMB realizations"):
        # Use different seed for each realization
        current_seed = seed + i
        cmb_patch = generate_rand_map(res_arcmin, cl_tt, stamp_size_pixels, current_seed)
        cmb_realizations[i] = cmb_patch
    
    print(f"Generated {num_realizations} CMB realizations with shape {cmb_realizations.shape}")
    print(f"CMB statistics - Mean: {np.mean(cmb_realizations):.6f}, Std: {np.std(cmb_realizations):.6f}")
    
    return cmb_realizations

def compute_ilc_foreground_reconstruction(freq_data, cmb_realizations, freq_weights=None):
    """
    Compute ILC foreground reconstruction using data from multiple frequencies.
    
    Parameters:
        freq_data (dict): Dictionary with frequency data
            Keys: frequency names (e.g., '95GHz', '145GHz', '220GHz', '270GHz')
            Values: numpy arrays of shape (N, H, W) for each frequency
        cmb_realizations (np.ndarray): CMB realizations of shape (N, H, W)
        freq_weights (np.ndarray, optional): Pre-computed ILC weights for each frequency
            If None, weights will be computed automatically
            
    Returns:
        ilc_reconstructions (np.ndarray): ILC foreground reconstructions of shape (N, H, W)
        freq_weights (np.ndarray): ILC weights used for reconstruction
    """
    # Placeholder function - replace with actual ILC implementation
    print("Computing ILC foreground reconstruction...")
    
    # Get number of samples and patch dimensions
    num_samples = list(freq_data.values())[0].shape[0]
    patch_height, patch_width = list(freq_data.values())[0].shape[1:]
    
    # For now, implement a simple ILC-like reconstruction
    # In practice, this should use proper ILC formalism with covariance matrices
    
    if freq_weights is None:
        # Simple equal weighting for now (replace with proper ILC weights)
        num_freqs = len(freq_data)
        freq_weights = np.ones(num_freqs) / num_freqs
        print(f"Using equal weights: {freq_weights}")
    
    # Stack frequency data
    freq_names = list(freq_data.keys())
    stacked_data = np.stack([freq_data[freq] for freq in freq_names], axis=1)  # (N, num_freqs, H, W)
    
    # Apply ILC weights
    ilc_reconstructions = np.zeros((num_samples, patch_height, patch_width))
    for i in range(num_freqs):
        ilc_reconstructions += freq_weights[i] * stacked_data[:, i, :, :]
    
    print(f"ILC reconstruction shape: {ilc_reconstructions.shape}")
    return ilc_reconstructions, freq_weights 

# def generate_map_pair(seed, ell_cutoff, nside, lmax=1000):
#     # Define box parameters
#     res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
#     width_degrees = res_arcmin/60 * 256/2
#     pix_size = res_arcmin
#     box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
#     shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

#     # Design power spectrum and draw rand map in patch
#     np.random.seed(seed)
#     ells = np.arange(lmax)[2:]  # Start from ell=2 to avoid monopole and dipole
#     powerspectrum = 1/ells**2
#     myrandmap = curvedsky.rand_map(shape, wcs, powerspectrum)

#     # Initial filter and modulation
#     rand_ss = filter_patch(myrandmap, ell_cutoff, "high_ell", pix_size)
#     rand_ls = filter_patch(myrandmap, ell_cutoff, "low_ell", pix_size)
    
#     # Normalize large-scale component before modulation
#     ls_norm = np.sqrt(np.mean(rand_ls**2))
#     if ls_norm == 0:
#         raise ValueError("Large-scale component has zero variance")
#     mod_ss = (rand_ss * rand_ls) * (1/ls_norm)

#     # Combine map
#     map_final = mod_ss + rand_ls

#     # Final filter (to ensure clean scale cut)
#     rand_ss_new = filter_patch(map_final, ell_cutoff, "high_ell", pix_size)
#     rand_ls_new = filter_patch(map_final, ell_cutoff, "low_ell", pix_size)
    
#     return rand_ss_new, rand_ls_new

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

def organize_numpy_arrays(input_data, target_data, ilc_data=None, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, 
                         random_state=42, shuffle=True):
    """
    Organizes input, target, and ILC data numpy arrays into a dictionary structure
    suitable for SimpleDataset with 5-channel input.
    
    Args:
        input_data (np.ndarray): Small-scale input patches with shape (N, H, W) or (N, C, H, W)
        target_data (np.ndarray): Target patches with shape (N, H, W) or (N, C, H, W)
        ilc_data (np.ndarray, optional): ILC foreground reconstructions with shape (N, H, W)
            If provided, will be concatenated with input_data to create 5-channel input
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
            where input tensors have 5 channels if ilc_data is provided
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
    
    # If ILC data is provided, concatenate it with input_data to create 5-channel input
    if ilc_data is not None:
        if not isinstance(ilc_data, torch.Tensor):
            ilc_data = torch.from_numpy(ilc_data).float()
        
        # Ensure ILC data has correct shape (N, H, W)
        if ilc_data.dim() == 3:
            # ILC data should already be (N, H, W), no need to add channel dimension
            pass
        elif ilc_data.dim() == 4:
            # If ILC data already has channel dimension, squeeze it
            ilc_data = ilc_data.squeeze(1)
        
        # Concatenate input_data (N, 1, H, W) with ILC data (N, H, W) along channel dimension
        # First, add channel dimension to ILC data: (N, H, W) -> (N, 1, H, W)
        ilc_data = ilc_data.unsqueeze(1)
        
        # Concatenate along channel dimension: (N, 1, H, W) + (N, 1, H, W) = (N, 2, H, W)
        # For 4 ILC channels, this becomes (N, 5, H, W)
        input_data = torch.cat([input_data, ilc_data], dim=1)
        print(f"Concatenated input data with ILC: {input_data.shape}")
    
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
            #print(x.shape)
            #print(y/x)
            #breakpoint()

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
                init_weights_stats=None, resume_from_best=False):
    """Train the model with the given configuration"""
    # Create output directory for this toy model
    output_dir = f"experiment_{train_size}/"+f"results_{config['toy_model']}"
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
                print(f"target y mean: {stats_dict['train_y_mean']:.6f}")
                print(f"train pred mean/y mean: {pred.mean().item()/stats_dict['train_y_mean']:.6f}")
                print("========================================================")
                breakpoint()
            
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
                'config': config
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
            'val_seeds': val_seeds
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
        'config': config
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

def main(image_dict=None, init_weights_stats=None):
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
        "in_channels": 5,  # 1 small-scale + 4 ILC foreground reconstructions
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024],  # Deeper network with 6 layers
        # "feature_dims": [32, 64, 128, 256],  # Alternative for 128x128 inputs (shallower network)
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "DustFilaments",  # Changed from "d12_scaling" to "DustFilaments"
        "normalize": False
    }
    
    # Parse command line arguments
    resume_from_best = False
    
    # Get train_size from command line argument (only required for synthetic data models)
    if config["toy_model"] in ["scale_mod", "simple_scaling"]:
        if len(sys.argv) < 2:
            print("Usage: python unet.py <train_size> [--resume-best]")
            sys.exit(1)
        
        try:
            train_size = int(sys.argv[1])
        except ValueError:
            print("Error: train_size must be an integer")
            sys.exit(1)
        
        # Check for --resume-best flag
        if len(sys.argv) > 2 and sys.argv[2] == "--resume-best":
            resume_from_best = True
    else:
        # For DustFilaments and d12_scaling, train_size is not used for dataset size
        # but we still need it for directory naming - use a placeholder
        train_size = "full_dataset"
        
        # Check for --resume-best flag
        if len(sys.argv) > 1 and sys.argv[1] == "--resume-best":
            resume_from_best = True
    
    # Create experiment directory
    experiment_dir = f"experiment_{train_size}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create output directory inside experiment directory
    output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}_ilc")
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
        resume_from_best=resume_from_best
    )
    
    # Save results plot
    plot_results([train_size], [train_losses], [val_losses], output_dir)
    
    # Print and save training summary
    print_training_summary([train_size], [train_losses], [val_losses], output_dir)

if __name__ == "__main__":
    #XY_dataset = pickle.load(open(f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl", "rb"))
    #freq_names = ['220.0 GHz']
    #image_dict = data.organize_data_4(freq_names, XY_dataset, train_ratio=0.8)

    #init_weights_file = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/d12_220_dust_only_200_cutoff_train_stats_simple_scaling.pkl"
    # with open(init_weights_file, 'rb') as f:
    #     init_weights_stats = pickle.load(f)
    # print(init_weights_stats['train_y_mean'])
    # breakpoint()

    # Load your DustFilaments data (replace with your actual data loading)
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"  # Shape: (N, 128, 128)
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"  # Shape: (N, 128, 128)
    init_weights_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_global_pixel_statistics.npz"
    
    # Load the 4 frequency data files for ILC foreground reconstruction
    freq_95_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq95.npy"
    freq_145_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq145.npy"
    freq_220_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_freq220.npy"
    freq_270_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"  # 270 GHz data
    
    print("Loading frequency data files...")
    freq_95_data = np.load(freq_95_file)  # Shape: (N, 128, 128)
    freq_145_data = np.load(freq_145_file)  # Shape: (N, 128, 128)
    freq_220_data = np.load(freq_220_file)  # Shape: (N, 128, 128)
    freq_270_data = np.load(freq_270_file)  # Shape: (N, 128, 128)
    
    print(f"Frequency data shapes:")
    print(f"  95 GHz: {freq_95_data.shape}")
    print(f"  145 GHz: {freq_145_data.shape}")
    print(f"  220 GHz: {freq_220_data.shape}")
    print(f"  270 GHz: {freq_270_data.shape}")
    
    # Create frequency data dictionary
    freq_data = {
        '95GHz': freq_95_data,
        '145GHz': freq_145_data,
        '220GHz': freq_220_data,
        '270GHz': freq_270_data
    }
    
    # Generate CMB realizations for ILC reconstruction using CAMB power spectrum
    num_patches = freq_95_data.shape[0]
    print(f"\nGenerating {num_patches} CMB realizations using CAMB power spectrum...")
    cmb_realizations = generate_cmb_realizations(num_patches, patch_size=128, seed=42)
    
    # Compute ILC foreground reconstruction
    print("\nComputing ILC foreground reconstruction...")
    ilc_reconstructions, freq_weights = compute_ilc_foreground_reconstruction(
        freq_data, cmb_realizations
    )
    
    print(f"ILC reconstruction completed. Shape: {ilc_reconstructions.shape}")
    print(f"Frequency weights used: {freq_weights}")
    
    # Note: The ILC reconstructions will be concatenated with the small-scale input patches
    # to create a 5-channel input: [small_scale, ilc_95, ilc_145, ilc_220, ilc_270]
    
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

    # For demonstration, create dummy data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)

    # Organize the data with ILC reconstructions as additional input channels
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        ilc_data=ilc_reconstructions,  # Add ILC reconstructions as additional channels
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42
    )

    main(image_dict, init_weights_stats=pickle_file) 