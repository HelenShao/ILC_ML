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

# Import shared utilities
from dustfilaments_utils import (
    load_model_and_config, 
    organize_numpy_arrays, 
    SimpleDataset, 
    SubsampledDataset, 
    calculate_single_metrics, 
    calculate_metrics
)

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
    parser.add_argument('--inverted_color', action='store_true', default=False,
                      help='Use inverted color scheme for black background presentations (default: False)')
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
    parser.add_argument('--metrics_only', action='store_true',
                      help='Only calculate and save metrics, skip visualization (default: False)')
    return parser.parse_args()



def calculate_single_metrics_extended(pred, target):
    """Calculate MSE, correlation, and target squared mean for a single prediction"""
    # Handle NaN and inf values
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Calculate MSE
    mse = np.mean((pred - target) ** 2)
    
    # Calculate mean squared pixel value for target
    target_squared_mean = np.mean(target ** 2)
    
    # Calculate correlation coefficient using numpy
    try:
        corr = np.corrcoef(pred.flatten(), target.flatten())[0, 1]
    except Exception as e:
        print(f"Error calculating correlation: {e}")
        corr = 0.0
    
    return mse, corr, target_squared_mean

def calculate_metrics_extended(model, dataloader, device, 
                    delta_ell=50, 
                    ell_cutoff=200, 
                    nside=1024, 
                    stamp_size_pixels=128,
                    dataset_split=None,
                    output_dir='experiment_full_dataset/results_DustFilaments',
                    force_recompute=False):
    """Calculate MSE, correlation coefficient, mean cross spectrum, and target squared mean with error handling"""
    
    # Check if we can load pre-computed cross spectrum data
    mean_cross_spectrum = None
    std_cross_spectrum = None
    
    if dataset_split is not None and not force_recompute:
        # Determine the correct split name for file naming
        if dataset_split == 'val':
            split_suffix = '_val'
        else:
            split_suffix = f'_{dataset_split}'
        
        # Check if cross spectrum files exist
        mean_file = os.path.join(output_dir, f'mean_cross_spectrum{split_suffix}.txt')
        std_file = os.path.join(output_dir, f'std_cross_spectrum{split_suffix}.txt')
        
        if os.path.exists(mean_file) and os.path.exists(std_file):
            print(f"Loading pre-computed cross spectrum data for {dataset_split} dataset...")
            try:
                mean_cross_spectrum = np.loadtxt(mean_file)
                std_cross_spectrum = np.loadtxt(std_file)
                print(f"Successfully loaded cross spectrum data from files")
            except Exception as e:
                print(f"Error loading cross spectrum files: {e}")
                print("Will recompute cross spectrum data...")
                mean_cross_spectrum = None
                std_cross_spectrum = None
    
    model.eval()
    all_mse = []
    all_corr = []
    all_target_squared_mean = []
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
                
                # Calculate mean squared pixel value for target
                target_squared_mean = np.mean(target_np ** 2)
                difference = target_squared_mean - mse
                print(f"Target squared mean: {target_squared_mean:.6f}, MSE: {mse:.6f}, Difference: {difference:.6f}")
                
                # Calculate correlation coefficient using numpy
                try:
                    corr = np.corrcoef(pred_np.flatten(), target_np.flatten())[0, 1]
                except Exception as e:
                    print(f"Error calculating correlation: {e}")
                    corr = 0.0
                
                all_mse.append(mse)
                all_corr.append(corr)
                all_target_squared_mean.append(target_squared_mean)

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

        # Calculate mean cross-spectrum and standard deviation
        corr2 = np.mean(normalized_cross_ps_list)
        mean_cross_spectrum = np.mean(normalized_cross_ps_list, axis=0)
        std_cross_spectrum = np.std(normalized_cross_ps_list, axis=0)
    else:
        # We have pre-computed data, but still need to calculate MSE, correlation, and target squared mean
        print("Using pre-computed cross spectrum data, calculating MSE, correlation, and target squared mean...")
        with torch.no_grad():
            for x, y in tqdm(dataloader, desc="Calculating MSE, correlation, and target squared mean"):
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
                
                # Calculate mean squared pixel value for target
                target_squared_mean = np.mean(target_np ** 2)
                difference = target_squared_mean - mse
                print(f"Target squared mean: {target_squared_mean:.6f}, MSE: {mse:.6f}, Difference: {difference:.6f}")
                
                # Calculate correlation coefficient using numpy
                try:
                    corr = np.corrcoef(pred_np.flatten(), target_np.flatten())[0, 1]
                except Exception as e:
                    print(f"Error calculating correlation: {e}")
                    corr = 0.0
                
                all_mse.append(mse)
                all_corr.append(corr)
                all_target_squared_mean.append(target_squared_mean)
        
        # Calculate mean correlation across ell (for compatibility)
        corr2 = np.mean(mean_cross_spectrum)
    
    return {
        'mse': np.mean(all_mse),
        'spatial correlation': np.mean(all_corr),
        'mean cross-spectrum (across ell)': corr2,
        'mean cross-spectrum (across patches)': mean_cross_spectrum,
        'std cross-spectrum (across patches)': std_cross_spectrum,
        'all_mse': all_mse,
        'all_target_squared_mean': all_target_squared_mean
    }

def visualize_predictions_filtered(model, dataloader, device, output_dir, split, correlation_threshold=0.75, saliency_plot=False, inverted_color=False, delta_ell=50, ell_cutoff=200, nside=1024, stamp_size_pixels=128, mean_cross_spectrum=None, std_cross_spectrum=None):
    """Visualize model predictions only if correlation is above threshold"""
    res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes
    
    # Set up color scheme for inverted mode
    if inverted_color:
        # Colors that will look good when inverted (for black background presentations)
        # When inverted: white backgrounds become black, colors get inverted
        cmap_main = 'viridis'  # Good contrast on dark backgrounds
        cmap_saliency = 'plasma'  # Bright colors for saliency
        hist_color = '#FFA500'  # Orange - will become blue when inverted
        line_colors = {
            'mean_curve': '#0000FF',  # Blue - will become gold/yellow when inverted
            'patch_curve': '#808080',  # Gray - will remain gray when inverted
            'zero_line': '#00FFFF',  # Cyan - will become red when inverted
            'corr_line': '#FF00FF'  # Magenta - will become green when inverted
        }
        text_color = 'black'  # Will become white when inverted
        edge_color = 'black'  # Will become white when inverted
    else:
        # Standard colors for light background
        cmap_main = 'RdYlBu'
        cmap_saliency = 'hot'
        hist_color = 'lightblue'
        line_colors = {
            'mean_curve': 'gold',
            'patch_curve': 'b',
            'zero_line': 'red',
            'corr_line': 'green'
        }
        text_color = 'black'
        edge_color = 'black'
    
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
        mse, corr, target_squared_mean = calculate_single_metrics_extended(pred_data, target_data)
        
        # Only proceed if correlation is above threshold
        if corr > correlation_threshold:
            patches_to_visualize.append({
                'index': i,
                'pred_data': pred_data,
                'target_data': target_data,
                'input_data': all_inputs[i],
                'saliency': all_saliencies[i],
                'mse': mse,
                'corr': corr,
                'target_squared_mean': target_squared_mean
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
        target_squared_mean = patch_info['target_squared_mean']
        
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
            
            # # Set figure background color for inverted mode
            # if inverted_color:
            #     fig.patch.set_facecolor('white')
            #     for ax in axs:
            #         ax.set_facecolor('white')
            
            # Plot input
            ax = axs[0]
            im = ax.imshow(input_data, cmap=cmap_main)
            ax.set_title('Input (Small-scale)', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            # if inverted_color:
            #     cax.set_facecolor('black')
            plt.colorbar(im, cax=cax)
            
            # Plot input with saliency overlay
            ax = axs[1]
            im_base = ax.imshow(input_data, cmap=cmap_main)
            ax.set_title('Input with Saliency Overlay', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if inverted_color:
                cax.set_facecolor('white')
            plt.colorbar(im_base, cax=cax)
            
            # Overlay the saliency map with transparency
            ax.imshow(saliency, cmap=cmap_saliency, alpha=0.5)
            
            # Plot prediction
            ax = axs[2]
            im = ax.imshow(pred_data, cmap=cmap_main)
            ax.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if inverted_color:
                cax.set_facecolor('white')
            plt.colorbar(im, cax=cax)
            
            # Plot target
            ax = axs[3]
            im = ax.imshow(target_data, cmap=cmap_main)
            ax.set_title(f'Target (Large-scale)\nSquared Mean: {target_squared_mean:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if inverted_color:
                cax.set_facecolor('white')
            plt.colorbar(im, cax=cax)
            
            # Set the same extent for all plots
            extent = [0, input_data.shape[1], 0, input_data.shape[0]]
            for ax in [axs[0], axs[1], axs[2], axs[3]]:
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
            
            ##### Plot the normalized cross power spectrum
            ax = axs[4]
            ax.axhline(0, color=line_colors['zero_line'])
            
            # Mean cross-corr curve with 1-sigma bands
            if mean_cross_spectrum is None:
                raise ValueError("mean_cross_spectrum is not provided")

            ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
            
            # Add 1-sigma standard deviation bands if available
            if std_cross_spectrum is not None:
                ax.fill_between(ell_array_cmb, 
                              mean_cross_spectrum - std_cross_spectrum, 
                              mean_cross_spectrum + std_cross_spectrum, 
                              color='gray', alpha=0.3, label='1σ bands')
            ax.set_xscale('linear')  
            ax.set_yscale('linear')  
            ax.set_xlabel(r'$\ell$ (Multipole)', color=text_color)
            ax.set_ylabel(r'$\tilde{C}_\ell^{True,Pred}$', color=text_color)
            ax.set_title('Normalized Cross Power Spectrum', color=text_color)
            
            # Set tick colors for inverted mode
            if inverted_color:
                ax.tick_params(colors=text_color)
                ax.spines['bottom'].set_color(text_color)
                ax.spines['top'].set_color(text_color)
                ax.spines['left'].set_color(text_color)
                ax.spines['right'].set_color(text_color)
            
            # Plot every other cross-corr spectra
            normalized_cross_ps_other_array = np.array(normalized_cross_ps_other_list)
            
            # Use np.nanmean and np.nanstd to ignore NaNs
            mean_curve = np.nanmean(normalized_cross_ps_other_array, axis=0)
            std_curve = np.nanstd(normalized_cross_ps_other_array, axis=0)
            
            # Plot the mean and standard deviation
            ax.plot(ell_array_cmb, mean_curve, color=line_colors['mean_curve'], linewidth=2)
            ax.fill_between(ell_array_cmb, mean_curve - std_curve, mean_curve + std_curve, color=line_colors['mean_curve'], alpha=0.3)

            # Patch in question
            ax.plot(ell_array_cmb, normalized_cross_ps, marker='o', linestyle='-', color=line_colors['patch_curve'])

            ##### Histogram of correlation values
            ax = axs[5]
            n, bins, patches = ax.hist(cov1_other_list, bins=30, alpha=0.7, color=hist_color, label='Correlation values')
            for patch in patches:
                patch.set_edgecolor(edge_color)  
    
            # Define colors for the vertical line
            if inverted_color:
                # For inverted mode: green if corr >= top_X, red otherwise
                vert_line_color = line_colors['corr_line'] if corr >= top_X else '#00FFFF'
            else:
                # For standard mode: green if corr >= top_X, red otherwise
                vert_line_color = line_colors['corr_line'] if corr >= top_X else '#B22222'
            ax.axvline(corr, color=vert_line_color, linestyle='dashed', linewidth=2, label=f'Corr ({corr:.2f}, {top_X:.2f})')
    
            # Set colors for inverted mode
            ax.set_xlabel('Correlation coefficient', color=text_color)
            ax.set_ylabel('Frequency', color=text_color)
            if inverted_color:
                ax.tick_params(colors=text_color)
                ax.spines['bottom'].set_color(text_color)
                ax.spines['top'].set_color(text_color)
                ax.spines['left'].set_color(text_color)
                ax.spines['right'].set_color(text_color)
                legend = ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8, edgecolor=text_color)
                legend.get_texts()[0].set_color(text_color)
                legend.get_texts()[1].set_color(text_color)
            else:
                ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8)
            
            plt.tight_layout()
            # Add _invert suffix to filename when using inverted colors
            filename_suffix = '_invert' if inverted_color else ''
            plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}_corr_{corr:.3f}{filename_suffix}.png'), bbox_inches='tight')
            plt.close()
            
            saved_count += 1
        else:
            # Create figure without saliency plot (5 columns: input, power spectrum, histogram)
            fig, axs = plt.subplots(1, 5, figsize=(30, 6), gridspec_kw={'width_ratios': [1, 1, 1, 1.2, 1.2]})
            
            # Set figure background color for inverted mode
            if inverted_color:
                fig.patch.set_facecolor('white')
                for ax in axs:
                    ax.set_facecolor('white')
            
            # Plot input
            ax = axs[0]
            im = ax.imshow(input_data, cmap=cmap_main)
            ax.set_title('Input (Small-scale)', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if inverted_color:
                cax.set_facecolor('white')
            plt.colorbar(im, cax=cax)
            
            # Plot prediction
            ax = axs[1]
            im = ax.imshow(pred_data, cmap=cmap_main)
            ax.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if inverted_color:
                cax.set_facecolor('white')
            plt.colorbar(im, cax=cax)
            
            # Plot target
            ax = axs[2]
            im = ax.imshow(target_data, cmap=cmap_main)
            ax.set_title(f'Target (Large-scale)\nSquared Mean: {target_squared_mean:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if inverted_color:
                cax.set_facecolor('white')
            plt.colorbar(im, cax=cax)
            
            # Set the same extent for all plots
            extent = [0, input_data.shape[1], 0, input_data.shape[0]]
            for ax in [axs[0], axs[1], axs[2]]:
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
            
            ##### Plot the normalized cross power spectrum
            ax = axs[3]
            ax.axhline(0, color=line_colors['zero_line'])
            
            # Mean cross-corr curve with 1-sigma bands
            if mean_cross_spectrum is None:
                raise ValueError("mean_cross_spectrum is not provided")

            ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
            
            # Add 1-sigma standard deviation bands if available
            if std_cross_spectrum is not None:
                ax.fill_between(ell_array_cmb, 
                              mean_cross_spectrum - std_cross_spectrum, 
                              mean_cross_spectrum + std_cross_spectrum, 
                              color='gray', alpha=0.3, label='1σ bands')
            ax.set_xscale('linear')  
            ax.set_yscale('linear')  
            ax.set_xlabel(r'$\ell$ (Multipole)', color=text_color)
            ax.set_ylabel(r'$\tilde{C}_\ell^{True,Pred}$', color=text_color)
            ax.set_title('Normalized Cross Power Spectrum', color=text_color)
            
            # Set tick colors for inverted mode
            if inverted_color:
                ax.tick_params(colors=text_color)
                ax.spines['bottom'].set_color(text_color)
                ax.spines['top'].set_color(text_color)
                ax.spines['left'].set_color(text_color)
                ax.spines['right'].set_color(text_color)
            
            # Plot every other cross-corr spectra
            normalized_cross_ps_other_array = np.array(normalized_cross_ps_other_list)

            # Use np.nanmean and np.nanstd to ignore NaNs
            mean_curve = np.nanmean(normalized_cross_ps_other_array, axis=0)
            std_curve = np.nanstd(normalized_cross_ps_other_array, axis=0)
            
            # Plot the mean and standard deviation
            ax.plot(ell_array_cmb, mean_curve, color=line_colors['mean_curve'], linewidth=2)
            ax.fill_between(ell_array_cmb, mean_curve - std_curve, mean_curve + std_curve, color=line_colors['mean_curve'], alpha=0.3)

            # Patch in question
            ax.plot(ell_array_cmb, normalized_cross_ps, marker='o', linestyle='-', color=line_colors['patch_curve'])

            ##### Histogram of correlation values
            ax = axs[4]
            n, bins, patches = ax.hist(cov1_other_list, bins=30, alpha=0.7, color=hist_color, label='Correlation values')
            for patch in patches:
                patch.set_edgecolor(edge_color)  

            # Define colors for the vertical line
            if inverted_color:
                # For inverted mode: green if corr >= top_X, red otherwise
                vert_line_color = line_colors['corr_line'] if corr >= top_X else '#00FFFF'
            else:
                # For standard mode: green if corr >= top_X, red otherwise
                vert_line_color = line_colors['corr_line'] if corr >= top_X else '#B22222'
            ax.axvline(corr, color=vert_line_color, linestyle='dashed', linewidth=2, label=f'Corr ({corr:.2f}, {top_X:.2f})')

            # Set colors for inverted mode
            ax.set_xlabel('Correlation coefficient', color=text_color)
            ax.set_ylabel('Frequency', color=text_color)
            if inverted_color:
                ax.tick_params(colors=text_color)
                ax.spines['bottom'].set_color(text_color)
                ax.spines['top'].set_color(text_color)
                ax.spines['left'].set_color(text_color)
                ax.spines['right'].set_color(text_color)
                legend = ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8, edgecolor=text_color)
                legend.get_texts()[0].set_color(text_color)
                legend.get_texts()[1].set_color(text_color)
            else:
                ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8)
        
            plt.tight_layout()
            # Add _invert suffix to filename when using inverted colors
            filename_suffix = '_invert' if inverted_color else ''
            plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}_corr_{corr:.3f}{filename_suffix}.png'), bbox_inches='tight')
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

    # DEBUG: Add detailed data inspection
    print(f"\n=== DEBUG: Visualization Script Data Inspection ===")
    print(f"Input data first 5x5 pixels of first patch:")
    print(input_patches[0, :5, :5])
    print(f"Target data first 5x5 pixels of first patch:")
    print(target_patches[0, :5, :5])
    print(f"Input data min/max: {input_patches.min():.6f}/{input_patches.max():.6f}")
    print(f"Target data min/max: {target_patches.min():.6f}/{target_patches.max():.6f}")
    print(f"Input data mean/std: {input_patches.mean():.6f}/{input_patches.std():.6f}")
    print(f"Target data mean/std: {target_patches.mean():.6f}/{target_patches.std():.6f}")
    print(f"==================================================\n")
    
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
            metrics['train'] = calculate_metrics_extended(model, train_loader, device, 
                                            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                                            stamp_size_pixels=args.stamp_size_pixels, dataset_split='train')
            mean_cross_spectrum_train = metrics['train']['mean cross-spectrum (across patches)']
            std_cross_spectrum_train = metrics['train']['std cross-spectrum (across patches)']
            
            # Count patches where target squared mean < MSE
            train_target_smaller_count = sum(1 for target_sq, mse in zip(metrics['train']['all_target_squared_mean'], metrics['train']['all_mse']) if target_sq < mse)
            train_total_patches = len(metrics['train']['all_target_squared_mean'])
            print(f"Training set: {train_target_smaller_count}/{train_total_patches} patches where target squared mean < MSE ({train_target_smaller_count/train_total_patches*100:.2f}%)")
            
            # Save target squared mean vs MSE data for training set
            train_data_file = os.path.join(experiment_dir, f'results_DustFilaments/target_squared_vs_mse_train.txt')
            with open(train_data_file, 'w') as f:
                f.write("# Target_Squared_Mean MSE\n")
                f.write(f"# Total patches: {train_total_patches}\n")
                f.write(f"# Patches where target squared mean < MSE: {train_target_smaller_count} ({train_target_smaller_count/train_total_patches*100:.2f}%)\n")
                for target_sq, mse in zip(metrics['train']['all_target_squared_mean'], metrics['train']['all_mse']):
                    f.write(f"{target_sq:.6f} {mse:.6f}\n")
            print(f"Training set data saved to: {train_data_file}")
        
        if args.dataset_split in ['val', 'all']:
            print("Calculating metrics for validation set...")
            metrics['val'] = calculate_metrics_extended(model, val_loader, device, 
                                        delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                                        stamp_size_pixels=args.stamp_size_pixels, dataset_split='val')
            mean_cross_spectrum_val = metrics['val']['mean cross-spectrum (across patches)']
            std_cross_spectrum_val = metrics['val']['std cross-spectrum (across patches)']
            
            # Count patches where target squared mean < MSE
            val_target_smaller_count = sum(1 for target_sq, mse in zip(metrics['val']['all_target_squared_mean'], metrics['val']['all_mse']) if target_sq < mse)
            val_total_patches = len(metrics['val']['all_target_squared_mean'])
            print(f"Validation set: {val_target_smaller_count}/{val_total_patches} patches where target squared mean < MSE ({val_target_smaller_count/val_total_patches*100:.2f}%)")
            
            # Save target squared mean vs MSE data for validation set
            val_data_file = os.path.join(experiment_dir, f'results_DustFilaments/target_squared_vs_mse_val.txt')
            with open(val_data_file, 'w') as f:
                f.write("# Target_Squared_Mean MSE\n")
                f.write(f"# Total patches: {val_total_patches}\n")
                f.write(f"# Patches where target squared mean < MSE: {val_target_smaller_count} ({val_target_smaller_count/val_total_patches*100:.2f}%)\n")
                for target_sq, mse in zip(metrics['val']['all_target_squared_mean'], metrics['val']['all_mse']):
                    f.write(f"{target_sq:.6f} {mse:.6f}\n")
            print(f"Validation set data saved to: {val_data_file}")
        
        if args.dataset_split in ['test', 'all']:
            print("Calculating metrics for test set...")
            metrics['test'] = calculate_metrics_extended(model, test_loader, device, 
                                            delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                                            stamp_size_pixels=args.stamp_size_pixels, dataset_split='test')
            mean_cross_spectrum_test = metrics['test']['mean cross-spectrum (across patches)']
            std_cross_spectrum_test = metrics['test']['std cross-spectrum (across patches)']
            
            # Count patches where target squared mean < MSE
            test_target_smaller_count = sum(1 for target_sq, mse in zip(metrics['test']['all_target_squared_mean'], metrics['test']['all_mse']) if target_sq < mse)
            test_total_patches = len(metrics['test']['all_target_squared_mean'])
            print(f"Test set: {test_target_smaller_count}/{test_total_patches} patches where target squared mean < MSE ({test_target_smaller_count/test_total_patches*100:.2f}%)")
            
            # Save target squared mean vs MSE data for test set
            test_data_file = os.path.join(experiment_dir, f'results_DustFilaments/target_squared_vs_mse_test.txt')
            with open(test_data_file, 'w') as f:
                f.write("# Target_Squared_Mean MSE\n")
                f.write(f"# Total patches: {test_total_patches}\n")
                f.write(f"# Patches where target squared mean < MSE: {test_target_smaller_count} ({test_target_smaller_count/test_total_patches*100:.2f}%)\n")
                for target_sq, mse in zip(metrics['test']['all_target_squared_mean'], metrics['test']['all_mse']):
                    f.write(f"{target_sq:.6f} {mse:.6f}\n")
            print(f"Test set data saved to: {test_data_file}")
    else:
        print("TEST: Using dummy mean cross-spectrum")
        mean_cross_spectrum_train = [0.7, 0.2, 0.3, 0.4]
        mean_cross_spectrum_val = [0.7, 0.2, 0.3, 0.4]
        mean_cross_spectrum_test = [0.7, 0.2, 0.3, 0.4]

    # Create visualization directory
    vis_dir = os.path.join(experiment_dir, 'results_DustFilaments/visualizations_filtered')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Initialize counters
    train_saved, train_total = 0, 0
    val_saved, val_total = 0, 0
    test_saved, test_total = 0, 0
    
    if not args.metrics_only:
        # Visualize predictions with filtering
        print(f"\nVisualizing predictions with correlation threshold > {args.correlation_threshold}...")
        print(f"Processing dataset split: {args.dataset_split}")
        
        # Process training set if requested
        if args.dataset_split in ['train', 'all']:
            print("\nVisualizing training set predictions...")
            train_saved, train_total = visualize_predictions_filtered(
                model, train_loader, device, vis_dir, 'train', args.correlation_threshold, 
                saliency_plot=args.saliency_plot, inverted_color=args.inverted_color, mean_cross_spectrum=mean_cross_spectrum_train, std_cross_spectrum=std_cross_spectrum_train,
                delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                stamp_size_pixels=args.stamp_size_pixels
            )
        
        # Process validation set if requested
        if args.dataset_split in ['val', 'all']:
            print("\nVisualizing validation set predictions...")
            val_saved, val_total = visualize_predictions_filtered(
                model, val_loader, device, vis_dir, 'val', args.correlation_threshold,
                saliency_plot=args.saliency_plot, inverted_color=args.inverted_color, mean_cross_spectrum=mean_cross_spectrum_val, std_cross_spectrum=std_cross_spectrum_val,
                delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                stamp_size_pixels=args.stamp_size_pixels
            )
        
        # Process test set if requested
        if args.dataset_split in ['test', 'all']:
            print("\nVisualizing test set predictions...")
            test_saved, test_total = visualize_predictions_filtered(
                model, test_loader, device, vis_dir, 'test', args.correlation_threshold,
                saliency_plot=args.saliency_plot, inverted_color=args.inverted_color, mean_cross_spectrum=mean_cross_spectrum_test, std_cross_spectrum=std_cross_spectrum_test,
                delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                stamp_size_pixels=args.stamp_size_pixels
            )
    else:
        print(f"\nMetrics-only mode: Skipping visualization, only calculating metrics...")
        print(f"Processing dataset split: {args.dataset_split}")
    
    if not args.metrics_only:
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
            f.write(f"Inverted color scheme: {args.inverted_color}\n")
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
    print(f"Inverted color scheme: {args.inverted_color}")
    print(f"Dataset split processed: {args.dataset_split}")
    print(f"Metrics-only mode: {args.metrics_only}")
    
    if not args.metrics_only:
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
    else:
        print("No visualizations created (metrics-only mode)")

if __name__ == "__main__":
    main() 