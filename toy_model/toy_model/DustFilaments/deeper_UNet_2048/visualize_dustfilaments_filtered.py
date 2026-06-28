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

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Visualize DustFilaments model predictions with correlation filtering')
    parser.add_argument('--model_path', type=str, default=None,
                      help='Path to the trained model checkpoint')
    parser.add_argument('--correlation_threshold', type=float, default=0.75,
                      help='Minimum correlation coefficient to save visualization')
    parser.add_argument('--save_metrics', action='store_true',
                      help='Save detailed metrics to file')
    parser.add_argument('--saliency_plot', action='store_true', default=False,
                      help='Enable saliency plot overlay (default: False)')
    parser.add_argument('--delta_ell', type=int, default=50,
                      help='Delta ell for power spectrum calculation')
    parser.add_argument('--ell_cutoff', type=int, default=200,
                      help='Ell cutoff for power spectrum calculation')
    parser.add_argument('--nside', type=int, default=1024,
                      help='Nside for power spectrum calculation')
    parser.add_argument('--stamp_size_pixels', type=int, default=128,
                      help='Stamp size in pixels for power spectrum calculation')
    parser.add_argument('--dataset_split', type=str, choices=['train', 'val', 'test', 'all'], default='all',
                      help='Which dataset split to process: train, val, test, or all (default: all)')
    return parser.parse_args()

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

def visualize_predictions_filtered(model, dataloader, device, output_dir, split, correlation_threshold=0.75, saliency_plot=False, delta_ell=50, ell_cutoff=200, nside=1024, stamp_size_pixels=128, mean_cross_spectrum=None):
    """Visualize model predictions only if correlation is above threshold"""
    res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes
    
    model.eval()
    
    print(f"Processing all samples from {split} set...")
    print(f"Only saving visualizations with correlation > {correlation_threshold}")
    
    # First pass: collect all predictions and targets to avoid recomputation
    print("First pass: collecting all predictions and targets...")
    all_predictions = []
    all_targets = []
    all_inputs = []
    all_saliencies = []
    
    for i, (x, y) in enumerate(tqdm(dataloader, desc="Collecting predictions")):
        x = x.to(device)
        y = y.to(device)
        
        # Get prediction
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
        
        # Store data
        all_predictions.append(pred[0, 0].cpu().numpy())
        all_targets.append(y[0, 0].cpu().numpy())
        all_inputs.append(x[0, 0].detach().cpu().numpy())
        all_saliencies.append(saliency)
    
    # Convert to numpy arrays for easier processing
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_inputs = np.array(all_inputs)
    
    # Second pass: calculate correlations and identify patches to visualize
    print("Second pass: calculating correlations and identifying patches to visualize...")
    patches_to_visualize = []
    
    for i in tqdm(range(len(all_predictions)), desc="Calculating correlations"):
        pred_data = all_predictions[i]
        target_data = all_targets[i]
        
        # Calculate metrics for this prediction
        mse, corr = calculate_single_metrics(pred_data, target_data)
        
        # Only proceed if correlation is above threshold
        if corr > correlation_threshold:
            patches_to_visualize.append({
                'index': i,
                'pred_data': pred_data,
                'target_data': target_data,
                'input_data': all_inputs[i],
                'saliency': all_saliencies[i],
                'mse': mse,
                'corr': corr
            })
    
    print(f"Found {len(patches_to_visualize)} patches with correlation > {correlation_threshold}")
    
    # Third pass: visualize only the selected patches
    print("Third pass: visualizing selected patches...")
    saved_count = 0
    
    for patch_info in tqdm(patches_to_visualize, desc="Visualizing patches"):
        i = patch_info['index']
        pred_data = patch_info['pred_data']
        target_data = patch_info['target_data']
        input_data = patch_info['input_data']
        saliency = patch_info['saliency']
        mse = patch_info['mse']
        corr = patch_info['corr']
        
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

        # Calculate correlations with all other patches
        cov1_other_list = []
        normalized_cross_ps_other_list = []
        
        # Use pre-computed predictions and targets
        for j in range(len(all_predictions)):
            if j == i:  # Skip current sample
                continue
                
            pred_other_data = all_predictions[j]
            target_other_data = all_targets[j]
            
            # Calculate correlation between current prediction and other target
            try:
                corr_other = np.corrcoef(pred_data.flatten(), target_other_data.flatten())[0, 1]
            except Exception as e:
                corr_other = 0.0
            
            cov1_other_list.append(corr_other)
            
            # Calculate cross power spectrum - Ensure we're working with 2D arrays
            pred_other_data_2d = np.squeeze(pred_other_data)
            target_other_data_2d = np.squeeze(target_other_data)
            
            ell_array_cmb, cl_pred_X_true_other = calculate_2d_spectrum(pred_data_2d, 
                                                        target_other_data_2d, 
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
            ell_array_cmb, cl_true_true_other = calculate_2d_spectrum(target_other_data_2d, 
                                                        target_other_data_2d, 
                                                        delta_ell=delta_ell, 
                                                        ell_max=ell_cutoff,
                                                        pix_size=res_arcmin, 
                                                        N=stamp_size_pixels, 
                                                        lib_mode='NumPy'
                                                        )
            normalized_cross_ps_other = cl_pred_X_true_other / np.sqrt(cl_true_true_other*cl_pred_pred_other)
            normalized_cross_ps_other_list.append(normalized_cross_ps_other)
        
        # Calculate top 16% threshold
        top_X = np.nanpercentile(cov1_other_list, 84)
        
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
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}_corr_{corr:.3f}.png'), bbox_inches='tight')
            plt.close()
            
            saved_count += 1
        else:
            # Create figure without saliency plot (5 columns: input, power spectrum, histogram)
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
            plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}_corr_{corr:.3f}.png'), bbox_inches='tight')
            plt.close()
            
            saved_count += 1
    
    total_count = len(all_predictions)
    print(f"Saved {saved_count} visualizations out of {total_count} total samples")
    print(f"Correlation threshold: {correlation_threshold}")
    print(f"Percentage saved: {saved_count/total_count*100:.2f}%")
    
    return saved_count, total_count

def main():
    TEST = False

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
        model_path = os.path.join(experiment_dir, "results_DustFilaments/best_model_51200_6400.pt")
    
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
    
    # Create data loaders for full datasets
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Calculate and save metrics
    if TEST == False:
        metrics = {}
        mean_cross_spectrum_train = None
        mean_cross_spectrum_val = None
        mean_cross_spectrum_test = None
        
        # Calculate metrics only for requested dataset split(s)
        if args.dataset_split in ['train', 'all']:
            print("Calculating metrics for training set...")
            metrics['train'] = calculate_metrics(model, train_loader, device, 
                                            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                                            stamp_size_pixels=args.stamp_size_pixels)
            mean_cross_spectrum_train = metrics['train']['mean cross-spectrum (across patches)']
        
        if args.dataset_split in ['val', 'all']:
            print("Calculating metrics for validation set...")
            metrics['val'] = calculate_metrics(model, val_loader, device, 
                                        delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                                        stamp_size_pixels=args.stamp_size_pixels)
            mean_cross_spectrum_val = metrics['val']['mean cross-spectrum (across patches)']
        
        if args.dataset_split in ['test', 'all']:
            print("Calculating metrics for test set...")
            metrics['test'] = calculate_metrics(model, test_loader, device, 
                                            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                                            stamp_size_pixels=args.stamp_size_pixels)
            mean_cross_spectrum_test = metrics['test']['mean cross-spectrum (across patches)']
    else:
        print("TEST: Using dummy mean cross-spectrum")
        mean_cross_spectrum_train = [0.7, 0.2, 0.3, 0.4]
        mean_cross_spectrum_val = [0.7, 0.2, 0.3, 0.4]
        mean_cross_spectrum_test = [0.7, 0.2, 0.3, 0.4]

    # Create visualization directory
    vis_dir = os.path.join(experiment_dir, 'results_DustFilaments/visualizations_filtered')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions with filtering
    print(f"\nVisualizing predictions with correlation threshold > {args.correlation_threshold}...")
    print(f"Processing dataset split: {args.dataset_split}")
    
    # Initialize counters
    train_saved, train_total = 0, 0
    val_saved, val_total = 0, 0
    test_saved, test_total = 0, 0
    
    # Process training set if requested
    if args.dataset_split in ['train', 'all']:
        print("\nVisualizing training set predictions...")
        train_saved, train_total = visualize_predictions_filtered(
            model, train_loader, device, vis_dir, 'train', args.correlation_threshold, 
            saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_train,
            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
            stamp_size_pixels=args.stamp_size_pixels
        )
    
    # Process validation set if requested
    if args.dataset_split in ['val', 'all']:
        print("\nVisualizing validation set predictions...")
        val_saved, val_total = visualize_predictions_filtered(
            model, val_loader, device, vis_dir, 'val', args.correlation_threshold,
            saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_val,
            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
            stamp_size_pixels=args.stamp_size_pixels
        )
    
    # Process test set if requested
    if args.dataset_split in ['test', 'all']:
        print("\nVisualizing test set predictions...")
        test_saved, test_total = visualize_predictions_filtered(
            model, test_loader, device, vis_dir, 'test', args.correlation_threshold,
            saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_test,
            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
            stamp_size_pixels=args.stamp_size_pixels
        )
    
    print(f"\nVisualizations saved to {vis_dir}")
    
    # Save detailed metrics if requested
    if args.save_metrics and TEST == False:
        metrics_file = os.path.join(experiment_dir, f'results_DustFilaments/detailed_metrics_filtered_{args.dataset_split}.txt')
        with open(metrics_file, 'w') as f:
            f.write(f"Detailed Metrics for DustFilaments model (Filtered)\n")
            f.write("="*60 + "\n\n")
            f.write("Model Configuration:\n")
            f.write(f"Normalization: {config.get('normalize', False)}\n")
            f.write(f"In channels: {config['in_channels']}\n")
            f.write(f"Out channels: {config['out_channels']}\n")
            f.write(f"Feature dims: {config['feature_dims']}\n")
            f.write(f"Negative slope: {config['negative_slope']}\n\n")
            f.write(f"Visualization Configuration:\n")
            f.write(f"Correlation threshold: {args.correlation_threshold}\n")
            f.write(f"Saliency plot: {args.saliency_plot}\n")
            f.write(f"Dataset split: {args.dataset_split}\n")
            f.write(f"Delta ell: {args.delta_ell}\n")
            f.write(f"Ell cutoff: {args.ell_cutoff}\n")
            f.write(f"Nside: {args.nside}\n")
            f.write(f"Stamp size pixels: {args.stamp_size_pixels}\n\n")
            
            # Only write metrics for processed splits
            for split in ['train', 'val', 'test']:
                if split in metrics:
                    f.write(f"{split.upper()} SET METRICS:\n")
                    f.write(f"MSE: {metrics[split]['mse']:.6f}\n")
                    f.write(f"Spatial Correlation: {metrics[split]['spatial correlation']:.6f}\n")
                    f.write(f"Mean Cross-Spectrum (across ell): {metrics[split]['mean cross-spectrum (across ell)']:.6f}\n")
                    f.write(f"Mean Cross-Spectrum (across patches): {np.mean(metrics[split]['mean cross-spectrum (across patches)']):.6f}\n\n")
        
        print(f"\nDetailed metrics saved to {metrics_file}")
    
    # Print final summary
    print("\nFinal Summary:")
    print("="*50)
    print(f"Correlation threshold: {args.correlation_threshold}")
    print(f"Saliency plot: {args.saliency_plot}")
    print(f"Dataset split processed: {args.dataset_split}")
    
    if args.dataset_split in ['train', 'all']:
        print(f"Train: {train_saved}/{train_total} visualizations saved ({train_saved/train_total*100:.2f}%)")
    if args.dataset_split in ['val', 'all']:
        print(f"Validation: {val_saved}/{val_total} visualizations saved ({val_saved/val_total*100:.2f}%)")
    if args.dataset_split in ['test', 'all']:
        print(f"Test: {test_saved}/{test_total} visualizations saved ({test_saved/test_total*100:.2f}%)")
    
    total_saved = train_saved + val_saved + test_saved
    total_processed = train_total + val_total + test_total
    if total_processed > 0:
        print(f"Total saved: {total_saved}/{total_processed} ({total_saved/total_processed*100:.2f}%)")

if __name__ == "__main__":
    main() 