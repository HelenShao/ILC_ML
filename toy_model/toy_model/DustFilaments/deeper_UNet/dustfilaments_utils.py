import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os
from scipy.stats import pearsonr
from mpl_toolkits.axes_grid1 import ImageGrid, make_axes_locatable
from tqdm import tqdm
import argparse
import torch.nn.functional as F
import sys
import pickle
import healpy as hp

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data
from cmb_tools_main import calculate_2d_spectrum

plt.rcParams['text.usetex'] = False

def load_model_and_config(model_path):
    """Load model and configuration from checkpoint"""
    try:
        checkpoint = torch.load(model_path)
        config = checkpoint['config']
        
        # Initialize model with saved configuration
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = architecture.UNET(
            config["in_channels"],
            config["out_channels"],
            config["feature_dims"],
            config["negative_slope"]
        ).to(device)
        
        # Load saved weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, config
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def organize_numpy_arrays(input_data, target_data, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, 
                         random_state=42, shuffle=True):
    """
    Organizes input and target numpy arrays into a dictionary structure
    suitable for SimpleDataset.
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

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, 
                 toy_model="DustFilaments",
                 normalize=False,
                 dataset_type=None,
                 image_dict=None):
        
        self.toy_model = toy_model
        self.normalize = normalize
        self.dataset_type = dataset_type 
        self.image_dict = image_dict 
    
    def __len__(self):
        return len(self.image_dict[self.dataset_type]['input'])
    
    def __getitem__(self, idx):
        # Input = DustFilaments small-scale patches. 
        # Target = DustFilaments large-scale patches
        x = self.image_dict[self.dataset_type]['input'][idx]
        y = self.image_dict[self.dataset_type]['target'][idx]
        
        # Apply normalization if enabled
        if self.normalize:
            x = (x - x.mean()) / (x.std() + 1e-8)
            y = (y - y.mean()) / (y.std() + 1e-8)
        
        return x, y

class SubsampledDataset(torch.utils.data.Dataset):
    """Dataset that subsamples from a larger dataset"""
    def __init__(self, original_dataset, subsample_size, random_seed=42):
        self.original_dataset = original_dataset
        self.subsample_size = min(subsample_size, len(original_dataset))
        
        # Create random indices for subsampling
        np.random.seed(random_seed)
        self.indices = np.random.choice(len(original_dataset), self.subsample_size, replace=False)
        
    def __len__(self):
        return self.subsample_size
    
    def __getitem__(self, idx):
        return self.original_dataset[self.indices[idx]]

def calculate_single_metrics(pred, target):
    """Calculate MSE and correlation for a single prediction"""
    # Handle NaN and inf values
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Calculate MSE
    mse = np.mean((pred - target) ** 2)
    
    # Calculate correlation coefficient using numpy
    try:
        corr = np.corrcoef(pred.flatten(), target.flatten())[0, 1]
    except Exception as e:
        print(f"Error calculating correlation: {e}")
        corr = 0.0
    
    return mse, corr

def calculate_metrics(model, dataloader, device, 
                    delta_ell=50, 
                    ell_cutoff=200, 
                    nside=1024, 
                    stamp_size_pixels=128,
                    dataset_split=None,
                    output_dir='experiment_full_dataset/results_DustFilaments',
                    force_recompute=False):
    """Calculate MSE,correlation coefficient, and mean cross spectrum with error handling"""
    
    # Check if we can load pre-computed cross spectrum data
    mean_cross_spectrum = None
    std_cross_spectrum = None
    lower_percentile = None
    upper_percentile = None
    
    if dataset_split is not None and not force_recompute:
        # Determine the correct split name for file naming
        if dataset_split == 'val':
            split_suffix = '_val'
        else:
            split_suffix = f'_{dataset_split}'
        
        # Check if cross spectrum files exist
        mean_file = os.path.join(output_dir, f'mean_cross_spectrum{split_suffix}.txt')
        std_file = os.path.join(output_dir, f'std_cross_spectrum{split_suffix}.txt')
        lower_file = os.path.join(output_dir, f'lower_percentile_band{split_suffix}.txt')
        upper_file = os.path.join(output_dir, f'upper_percentile_band{split_suffix}.txt')
        
        if os.path.exists(mean_file) and os.path.exists(std_file):
            print(f"Loading pre-computed cross spectrum data for {dataset_split} dataset...")
            try:
                mean_cross_spectrum = np.loadtxt(mean_file)
                std_cross_spectrum = np.loadtxt(std_file)
                
                # Try to load percentile bands if they exist
                if os.path.exists(lower_file) and os.path.exists(upper_file):
                    lower_percentile = np.loadtxt(lower_file)
                    upper_percentile = np.loadtxt(upper_file)
                    print(f"Successfully loaded cross spectrum data and percentile bands from files")
                else:
                    print(f"Successfully loaded cross spectrum data from files (no percentile bands found)")
                
            except Exception as e:
                print(f"Error loading cross spectrum files: {e}")
                print("Will recompute cross spectrum data...")
                mean_cross_spectrum = None
                std_cross_spectrum = None
                lower_percentile = None
                upper_percentile = None
    
    model.eval()
    all_mse = []
    all_corr = []
    normalized_cross_ps_list = []
    res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes
    
    # Only compute cross spectrum if we don't have pre-computed data
    if mean_cross_spectrum is None or std_cross_spectrum is None:
        print("Computing cross spectrum data...")
        with torch.no_grad():
            for x, y in tqdm(dataloader, desc="Calculating metrics"):
                x = x.to(device)
                y = y.to(device)
                
                # Get prediction
                pred = model(x)
                
                # Handle NaN and inf values
                pred_np = pred.cpu().numpy()
                target_np = y.cpu().numpy()
                
                pred_np = np.nan_to_num(pred_np, nan=0.0, posinf=0.0, neginf=0.0)
                target_np = np.nan_to_num(target_np, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Calculate MSE
                mse = np.mean((pred_np - target_np) ** 2)
                
                # Calculate correlation coefficient using numpy
                try:
                    corr = np.corrcoef(pred_np.flatten(), target_np.flatten())[0, 1]
                except Exception as e:
                    print(f"Error calculating correlation: {e}")
                    corr = 0.0
                
                all_mse.append(mse)
                all_corr.append(corr)

                # Cov 2 - Ensure we're working with 2D arrays
                pred_2d = np.squeeze(pred_np)
                target_2d = np.squeeze(target_np)
                
                ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred_2d, 
                                                        target_2d, 
                                                        delta_ell=delta_ell, 
                                                        ell_max=ell_cutoff,
                                                        pix_size=res_arcmin, 
                                                        N=stamp_size_pixels, 
                                                        lib_mode='NumPy'
                                                        )
                ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred_2d, 
                                                        pred_2d, 
                                                        delta_ell=delta_ell, 
                                                        ell_max=ell_cutoff,
                                                        pix_size=res_arcmin, 
                                                        N=stamp_size_pixels, 
                                                        lib_mode='NumPy'
                                                        )
                ell_array_cmb, cl_true_true = calculate_2d_spectrum(target_2d, 
                                                        target_2d, 
                                                        delta_ell=delta_ell, 
                                                        ell_max=ell_cutoff,
                                                        pix_size=res_arcmin, 
                                                        N=stamp_size_pixels, 
                                                        lib_mode='NumPy'
                                                        )
                normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
                normalized_cross_ps_list.append(normalized_cross_ps)

        # Calculate mean cross-spectrum and percentile bands
        corr2 = np.mean(normalized_cross_ps_list)
        mean_cross_spectrum = np.mean(normalized_cross_ps_list, axis=0)
        # Use 16th and 84th percentiles (equivalent to ±1σ for normal distributions)
        lower_percentile = np.percentile(normalized_cross_ps_list, 16, axis=0)
        upper_percentile = np.percentile(normalized_cross_ps_list, 84, axis=0)
        # Keep std for backward compatibility, but use percentiles for bands
        std_cross_spectrum = np.std(normalized_cross_ps_list, axis=0)
    else:
        # We have pre-computed data, but still need to calculate MSE and correlation
        print("Using pre-computed cross spectrum data, calculating MSE and correlation...")
        with torch.no_grad():
            for x, y in tqdm(dataloader, desc="Calculating MSE and correlation"):
                x = x.to(device)
                y = y.to(device)
                
                # Get prediction
                pred = model(x)
                
                # Handle NaN and inf values
                pred_np = pred.cpu().numpy()
                target_np = y.cpu().numpy()
                
                pred_np = np.nan_to_num(pred_np, nan=0.0, posinf=0.0, neginf=0.0)
                target_np = np.nan_to_num(target_np, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Calculate MSE
                mse = np.mean((pred_np - target_np) ** 2)
                
                # Calculate correlation coefficient using numpy
                try:
                    corr = np.corrcoef(pred_np.flatten(), target_np.flatten())[0, 1]
                except Exception as e:
                    print(f"Error calculating correlation: {e}")
                    corr = 0.0
                
                all_mse.append(mse)
                all_corr.append(corr)
        
        # Calculate mean correlation across ell (for compatibility)
        corr2 = np.mean(mean_cross_spectrum)
        
        # If we don't have percentile bands, set them to None
        if lower_percentile is None:
            lower_percentile = None
        if upper_percentile is None:
            upper_percentile = None
    
    return {
        'mse': np.mean(all_mse),
        'spatial correlation': np.mean(all_corr),
        'mean cross-spectrum (across ell)': corr2,
        'mean cross-spectrum (across patches)': mean_cross_spectrum,
        'std cross-spectrum (across patches)': std_cross_spectrum,
        'lower_percentile_band': lower_percentile,
        'upper_percentile_band': upper_percentile
    } 