"""
Usage: 
python visualize_dustfilaments.py --model_path [model_path] --num_samples [num_samples] --subsample_size [subsample_size] --vis_dir [vis_dir]
"""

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

# Add directories to the system path for imports and vars
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
sys.path.append("/scratch/gpfs/hshao/projectron/")
sys.path.append("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq")
sys.path.append("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq/eval_model")
#warnings.filterwarnings("ignore")

# Pixell and related reprojection tools
import pixell.enmap as enmap
import pixell.utils as utils
import pixell.curvedsky as curvedsky
import pixell.enplot as enplot
import pixell.reproject as reproject
import reprojection.reprojector as reprojector

# Custom imports for CMB/pk analysis tools
import sys, os
from common_imports import *
from cmb_tools_main import *
from functions import *

plt.rcParams['text.usetex'] = False

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Visualize DustFilaments model predictions')
    parser.add_argument('--num_samples', type=int, default=10,
                      help='Number of samples to visualize')
    parser.add_argument('--model_path', type=str, default=None,
                      help='Path to the trained model checkpoint')
    parser.add_argument('--subsample_size', type=int, default=2000,
                      help='Number of samples to subsample from each dataset for metrics and visualization')
    parser.add_argument('--visualize_all', action='store_true',
                      help='Visualize all samples instead of just the first num_samples')
    parser.add_argument('--vis_dir', type=str, default=None,
                      help='Directory to save visualizations. If not provided, uses default location')
    parser.add_argument('--saliency_plot', action='store_true', default=False,
                      help='Enable saliency plot overlay (default: False)')
    return parser.parse_args()

def load_model_and_config(model_path):
    """Load model and configuration from checkpoint"""
    try:
        checkpoint = torch.load(model_path)
        
        # Handle different checkpoint formats
        if 'config' in checkpoint:
            config = checkpoint['config']
        elif 'hyperparameters' in checkpoint:
            # Map hyperparameters to the expected config format
            hyperparams = checkpoint['hyperparameters']
            base_channels = hyperparams.get('base_channels', 64)
            n_layers = hyperparams.get('n_layers', 5)
            
            # Construct feature_dims list based on base_channels and n_layers
            feature_dims = [base_channels * (2**i) for i in range(n_layers)]
            
            config = {
                'in_channels': 1,  # Default for DustFilaments
                'out_channels': 1,  # Default for DustFilaments
                'feature_dims': feature_dims,  # List of feature dimensions
                'negative_slope': hyperparams.get('negative_slope', 0.1),
                'normalize': False,  # Default value
                # Include original hyperparameters for reference
                'original_hyperparameters': hyperparams
            }
        else:
            raise KeyError("Neither 'config' nor 'hyperparameters' found in checkpoint")
        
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

def calculate_metrics(model, dataloader, device, 
                    delta_ell=50, 
                    ell_cutoff=200, 
                    nside=1024, 
                    stamp_size_pixels=128):
    """Calculate MSE,correlation coefficient, and mean cross spectrum with error handling"""
    model.eval()
    all_mse = []
    all_corr = []
    normalized_cross_ps_list = []
    res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes
    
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

    # Calculate mean cross-spectrum
    corr2 = np.mean(normalized_cross_ps_list)
    mean_cross_spectrum = np.mean(normalized_cross_ps_list, axis=0)
    
    return {
        'mse': np.mean(all_mse),
        'spatial correlation': np.mean(all_corr),
        'mean cross-spectrum (across ell)': corr2,
        'mean cross-spectrum (across patches)': mean_cross_spectrum
    }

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

def visualize_predictions(model, dataloader, device, output_dir, split, num_samples=None, visualize_all=False, saliency_plot=True, delta_ell=50, ell_cutoff=200, nside=1024, stamp_size_pixels=128, mean_cross_spectrum=None):

    res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes, fiona's paper: 0.9 arcmin per pixel
    cov_1, cov_2 = [], []
    normalized_cross_ps_list = []

    """Visualize model predictions with error handling and saliency maps"""
    model.eval()
    
    # Determine how many samples to visualize
    if visualize_all:
        num_to_visualize = len(dataloader)
    else:
        num_to_visualize = min(num_samples or 10, len(dataloader))
    
    print(f"Visualizing {num_to_visualize} samples from {split} set...")
    
    for i, (x, y) in enumerate(tqdm(dataloader, desc="Processing patches")):
        if i >= num_to_visualize:
            break
            
        x = x.to(device)
        y = y.to(device)
        
        #try:
        # First compute prediction without gradients
        with torch.no_grad():
            pred = model(x)
        
        # Compute saliency map only if requested
        saliency = None
        if saliency_plot:
            x.requires_grad_(True)
            pred_grad = model(x)
            pred_grad.mean().backward()
            saliency = x.grad.abs().cpu().numpy()[0, 0]
            
            # Normalize saliency map
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        
        # Get data for visualization
        input_data = x[0, 0].detach().cpu().numpy()
        pred_data = pred[0, 0].cpu().numpy()
        target_data = y[0, 0].cpu().numpy()
        
        # Calculate metrics for this prediction
        mse, corr = calculate_single_metrics(pred_data, target_data)
        cov_1.append(corr)

            # Power spectrum analysis - Ensure we're working with 2D arrays
            pred_data_2d = np.squeeze(pred_data)
            target_data_2d = np.squeeze(target_data)
            
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred_data_2d, 
                                                    target_data_2d, 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                    )
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred_data_2d, 
                                                    pred_data_2d, 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                    )

            ell_array_cmb, cl_true_true = calculate_2d_spectrum(target_data_2d, 
                                                    target_data_2d, 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                    )
            normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
            normalized_cross_ps_list.append(normalized_cross_ps)
            corr2 = np.mean(normalized_cross_ps)
            cov_2.append(corr2)

            # Now compute the correlation and cross-spectrum between the current patch and every other patch in fg_large
            normalized_cross_ps_other_list = []
            cov1_other_list = []

            # Use dataloader for efficient iteration
            for batch_idx, (x_other, y_other) in enumerate(tqdm(dataloader, desc="Processing patches")):
                if batch_idx == i:  # Skip current sample (since batch_size=1)
                    continue
                    
                x_other = x_other.to(device)
                y_other = y_other.to(device)
                
                with torch.no_grad():
                    pred_other = model(x_other)
                
                # Process the single sample in the batch (batch_size=1)
                pred_other_data = pred_other[0, 0].cpu().numpy()
                target_data_other = y_other[0, 0].cpu().numpy()

                # Spatial correlation
                _, corr1_other = calculate_single_metrics(pred_data, target_data_other)
                cov1_other_list.append(corr1_other)

                # Cross-spectrum - Ensure we're working with 2D arrays
                target_data_other_2d = np.squeeze(target_data_other)
                
                ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred_data_2d, 
                                                target_data_other_2d, 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                                )
                ell_array_cmb, cl_true_true = calculate_2d_spectrum(target_data_other_2d, 
                                                target_data_other_2d, 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                                )

                ell_array_cmb, cl_pred_pred_other = calculate_2d_spectrum(pred_data_2d, 
                                                pred_data_2d, 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                                )

                normalized_cross_ps_other = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred_other)
                normalized_cross_ps_other_list.append(normalized_cross_ps_other)
            
            # Ignore NaN values when calculating top_X
            cov1_other_list = np.array(cov1_other_list)
            top_X = np.nanpercentile(cov1_other_list, 84)  # Use np.nanpercentile to ignore NaNs

            # Create figure with conditional grid based on saliency_plot
            if saliency_plot:
                fig, axs = plt.subplots(1, 6, figsize=(36, 6), gridspec_kw={'width_ratios': [1, 1, 1, 1, 1.2, 1.2]})
                
                # Plot input
                ax = axs[0]
                im = ax.imshow(input_data, cmap='RdYlBu')
                ax.set_title('Input (Small-scale)')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                
                # Plot input with saliency overlay
                ax = axs[1]
                im_base = ax.imshow(input_data, cmap='RdYlBu')
                ax.set_title('Input with Saliency Overlay')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im_base, cax=cax)
                
                # Overlay the saliency map with transparency
                ax.imshow(saliency, cmap='hot', alpha=0.5)
                
                # Plot prediction
                ax = axs[2]
                im = ax.imshow(pred_data, cmap='RdYlBu')
                ax.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                
                # Plot target
                ax = axs[3]
                im = ax.imshow(target_data, cmap='RdYlBu')
                ax.set_title('Target (Large-scale)')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                
                # Set the same extent for all plots
                extent = [0, input_data.shape[1], 0, input_data.shape[0]]
                for ax in [axs[0], axs[1], axs[2], axs[3]]:
                    ax.set_xlim(extent[0], extent[1])
                    ax.set_ylim(extent[2], extent[3])
                
                ##### Plot the normalized cross power spectrum
                ax = axs[4]
                ax.axhline(0, color="red")
                
                # Mean cross-corr curve
                if mean_cross_spectrum is None:
                    raise ValueError("mean_cross_spectrum is not provided")

                ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
                ax.set_xscale('linear')  
                ax.set_yscale('linear')  
                ax.set_xlabel(r'$\ell$ (Multipole)')
                ax.set_ylabel(r'$\tilde{C}_\ell^{True,Pred}$')
                ax.set_title('Normalized Cross Power Spectrum')
                
                            # Plot every other cross-corr spectra
            normalized_cross_ps_other_array = np.array(normalized_cross_ps_other_list)

            # Use np.nanmean and np.nanstd to ignore NaNs
            mean_curve = np.nanmean(normalized_cross_ps_other_array, axis=0)
            std_curve = np.nanstd(normalized_cross_ps_other_array, axis=0)
            
            # Plot the mean and standard deviation
            ax.plot(ell_array_cmb, mean_curve, color='gold', linewidth=2)
            ax.fill_between(ell_array_cmb, mean_curve - std_curve, mean_curve + std_curve, color='gold', alpha=0.3)

            # Patch in question
            ax.plot(ell_array_cmb, normalized_cross_ps, marker='o', linestyle='-', color='b')

            ##### Histogram of correlation values
            ax = axs[5]
            n, bins, patches = ax.hist(cov1_other_list, bins=30, alpha=0.7, color='lightblue', label='Correlation values')
            for patch in patches:
                patch.set_edgecolor('black')  
    
            # Define darker colors for the vertical line
            vert_line_color = 'green' if corr >= top_X else '#B22222'
            ax.axvline(corr, color=vert_line_color, linestyle='dashed', linewidth=2, label=f'Corr ({corr:.2f}, {top_X:.2f})')
    
            # Title color based on whether the correlation is in the top 10%
            title_color = "green" if corr >= top_X else "red"
            #ax.set_title(f'Correlation Histogram for Patch ({i},{j})', color=title_color)
    
            ax.set_xlabel('Correlation coefficient')
            ax.set_ylabel('Frequency')
            ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8)
            else:
                # Create figure without saliency plot (5 columns: input, prediction, target, power spectrum, histogram)
                fig, axs = plt.subplots(1, 5, figsize=(30, 6), gridspec_kw={'width_ratios': [1, 1, 1, 1.2, 1.2]})
                
                # Plot input
                ax = axs[0]
                im = ax.imshow(input_data, cmap='RdYlBu')
                ax.set_title('Input (Small-scale)')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                
                # Plot prediction
                ax = axs[1]
                im = ax.imshow(pred_data, cmap='RdYlBu')
                ax.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                
                # Plot target
                ax = axs[2]
                im = ax.imshow(target_data, cmap='RdYlBu')
                ax.set_title('Target (Large-scale)')
                ax.set_xticks([])
                ax.set_yticks([])
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                
                # Set the same extent for all plots
                extent = [0, input_data.shape[1], 0, input_data.shape[0]]
                for ax in [axs[0], axs[1], axs[2]]:
                    ax.set_xlim(extent[0], extent[1])
                    ax.set_ylim(extent[2], extent[3])
                
                ##### Plot the normalized cross power spectrum
                ax = axs[3]
                ax.axhline(0, color="red")
                
                # Mean cross-corr curve
                if mean_cross_spectrum is None:
                    raise ValueError("mean_cross_spectrum is not provided")

                ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
                ax.set_xscale('linear')  
                ax.set_yscale('linear')  
                ax.set_xlabel(r'$\ell$ (Multipole)')
                ax.set_ylabel(r'$\tilde{C}_\ell^{True,Pred}$')
                ax.set_title('Normalized Cross Power Spectrum')
                
                # Plot every other cross-corr spectra
                normalized_cross_ps_other_array = np.array(normalized_cross_ps_other_list)

                # Use np.nanmean and np.nanstd to ignore NaNs
                mean_curve = np.nanmean(normalized_cross_ps_other_array, axis=0)
                std_curve = np.nanstd(normalized_cross_ps_other_array, axis=0)
                
                # Plot the mean and standard deviation
                ax.plot(ell_array_cmb, mean_curve, color='gold', linewidth=2)
                ax.fill_between(ell_array_cmb, mean_curve - std_curve, mean_curve + std_curve, color='gold', alpha=0.3)

                # Patch in question
                ax.plot(ell_array_cmb, normalized_cross_ps, marker='o', linestyle='-', color='b')

                ##### Histogram of correlation values
                ax = axs[4]
                n, bins, patches = ax.hist(cov1_other_list, bins=30, alpha=0.7, color='lightblue', label='Correlation values')
                for patch in patches:
                    patch.set_edgecolor('black')  

                # Define darker colors for the vertical line
                vert_line_color = 'green' if corr >= top_X else '#B22222'
                ax.axvline(corr, color=vert_line_color, linestyle='dashed', linewidth=2, label=f'Corr ({corr:.2f}, {top_X:.2f})')

                # Title color based on whether the correlation is in the top 10%
                title_color = "green" if corr >= top_X else "red"
                #ax.set_title(f'Correlation Histogram for Patch ({i},{j})', color=title_color)

                ax.set_xlabel('Correlation coefficient')
                ax.set_ylabel('Frequency')
                ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}.png'), bbox_inches='tight')
            plt.close()
            
        # except Exception as e:
        #     print(f"Error processing sample {i}: {e}")
        #     continue
    
    # Calculate metrics for the entire dataset
    metrics = calculate_metrics(model, dataloader, device, 
                              delta_ell=delta_ell, 
                              ell_cutoff=ell_cutoff, 
                              nside=nside, 
                              stamp_size_pixels=stamp_size_pixels)
    
    # Print metrics
    print(f"\nMetrics for {split} set:")
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"Spatial Correlation: {metrics['spatial correlation']:.6f}")
    
    return metrics['mse'], metrics['spatial correlation']

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Define experiment directory
    experiment_dir = "experiment_full_dataset"
    
    # Load DustFilaments data
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    
    print(f"Loading DustFilaments data...")
    print(f"Input file: {input_file}")
    print(f"Target file: {target_file}")
    
    # Load the data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)
    
    print(f"Input patches shape: {input_patches.shape}")
    print(f"Target patches shape: {target_patches.shape}")
    
    # Organize the data
    image_dict = organize_numpy_arrays(
        input_data=input_patches,
        target_data=target_patches,
        train_ratio=0.8,
        val_ratio=0.1, 
        test_ratio=0.1,
        random_state=42
    )
    
    # Determine model path
    if args.model_path:
        model_path = args.model_path
    else:
        # Default model path based on experiment structure
        experiment_dir = "experiment_full_dataset"
        model_path = os.path.join(experiment_dir, "results_DustFilaments/best_model_153600_19200.pt")
    
    print(f"Loading model from: {model_path}")
    print(f"File exists: {os.path.exists(model_path)}")
    
    # Load model and config
    model, config = load_model_and_config(model_path)
    print(f"Model config: {config}")
    
    # Create datasets
    print("Creating datasets...")
    
    train_dataset = SimpleDataset(
        toy_model="DustFilaments",
        normalize=config.get("normalize", False),
        dataset_type="train",
        image_dict=image_dict
    )
    val_dataset = SimpleDataset(
        toy_model="DustFilaments",
        normalize=config.get("normalize", False),
        dataset_type="valid",
        image_dict=image_dict
    )
    test_dataset = SimpleDataset(
        toy_model="DustFilaments",
        normalize=config.get("normalize", False),
        dataset_type="test",
        image_dict=image_dict
    )
    
    print(f"Dataset lengths - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create subsampled datasets for metrics and visualization
    print(f"Creating subsampled datasets with {args.subsample_size} samples each...")
    train_subsampled = SubsampledDataset(train_dataset, args.subsample_size, random_seed=42)
    val_subsampled = SubsampledDataset(val_dataset, args.subsample_size, random_seed=43)
    test_subsampled = SubsampledDataset(test_dataset, args.subsample_size, random_seed=44)
    
    print(f"Subsampled dataset lengths - Train: {len(train_subsampled)}, Val: {len(val_subsampled)}, Test: {len(test_subsampled)}")
    
    # Create data loaders
    train_loader = DataLoader(train_subsampled, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_subsampled, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_subsampled, batch_size=1, shuffle=False)

    # Calculate and save metrics
    metrics = {
        'train': calculate_metrics(model, train_loader, device, 
                                 delta_ell=50, ell_cutoff=200, nside=1024, 
                                 stamp_size_pixels=128),
        'val': calculate_metrics(model, val_loader, device, 
                               delta_ell=50, ell_cutoff=200, nside=1024, 
                               stamp_size_pixels=128),
        'test': calculate_metrics(model, test_loader, device, 
                                delta_ell=50, ell_cutoff=200, nside=1024, 
                                stamp_size_pixels=128)
    }
    mean_cross_spectrum_train = metrics['train']['mean cross-spectrum (across patches)']
    mean_cross_spectrum_val = metrics['val']['mean cross-spectrum (across patches)']
    mean_cross_spectrum_test = metrics['test']['mean cross-spectrum (across patches)']
    
    # Save metrics to file
    metrics_file = os.path.join(experiment_dir, 'results_DustFilaments/metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Metrics for DustFilaments model\n")
        f.write("="*50 + "\n\n")
        f.write("Model Configuration:\n")
        f.write(f"Normalization: {config.get('normalize', False)}\n")
        f.write(f"In channels: {config['in_channels']}\n")
        f.write(f"Out channels: {config['out_channels']}\n")
        f.write(f"Feature dims: {config['feature_dims']}\n")
        f.write(f"Negative slope: {config['negative_slope']}\n\n")
        f.write(f"Subsampling Configuration:\n")
        f.write(f"Subsample size per dataset: {args.subsample_size}\n")
        f.write(f"Total samples used for metrics: {args.subsample_size * 3}\n\n")
        
        for split in ['train', 'val', 'test']:
            f.write(f"{split.upper()} SET METRICS (based on {args.subsample_size} samples):\n")
            f.write(f"MSE: {metrics[split]['mse']:.6f}\n")
            f.write(f"Spatial Correlation: {metrics[split]['spatial correlation']:.6f}\n")
            f.write(f"Mean Cross-Spectrum (across ell): {metrics[split]['mean cross-spectrum (across ell)']:.6f}\n\n")
            f.write(f"Mean Cross-Spectrum (across patches): {np.mean(metrics[split]['mean cross-spectrum (across patches)']):.6f}\n")
    
    print(f"\nMetrics saved to {metrics_file}")
    
    # Create visualization directory
    if args.vis_dir:
        vis_dir = args.vis_dir
    else:
        vis_dir = os.path.join(experiment_dir, 'results_DustFilaments/visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions for each dataset
    print("\nVisualizing training set predictions...")
    visualize_predictions(model, train_loader, device, vis_dir, 'train', num_samples=args.num_samples, visualize_all=args.visualize_all, saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_train)
    
    print("\nVisualizing validation set predictions...")
    visualize_predictions(model, val_loader, device, vis_dir, 'val', num_samples=args.num_samples, visualize_all=args.visualize_all, saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_val)
    
    print("\nVisualizing test set predictions...")
    visualize_predictions(model, test_loader, device, vis_dir, 'test', num_samples=args.num_samples, visualize_all=args.visualize_all, saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_test)
    
    print(f"\nVisualizations saved to {vis_dir}")
    
    # Print summary
    print("\nResults Summary:")
    print("="*50)
    print("\nModel Configuration:")
    print(f"Normalization: {config.get('normalize', False)}")
    print(f"In channels: {config['in_channels']}")
    print(f"Out channels: {config['out_channels']}")
    print(f"Feature dims: {config['feature_dims']}")
    print(f"Negative slope: {config['negative_slope']}")
    print(f"\nSubsampling Configuration:")
    print(f"Subsample size per dataset: {args.subsample_size}")
    print(f"Total samples used for metrics: {args.subsample_size * 3}")
    print("\nMetrics (based on subsampled datasets):")
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} SET:")
        print(f"MSE: {metrics[split]['mse']:.6f}")
        print(f"Spatial Correlation: {metrics[split]['spatial correlation']:.6f}")
        print(f"Mean Cross-Spectrum (across ell): {metrics[split]['mean cross-spectrum (across ell)']:.6f}")
        print(f"Mean Cross-Spectrum (across patches): {np.mean(metrics[split]['mean cross-spectrum (across patches)']):.6f}")

if __name__ == "__main__":
    main() 