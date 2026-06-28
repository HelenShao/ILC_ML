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



def visualize_predictions(model, dataloader, device, output_dir, split, num_samples=None, visualize_all=False, saliency_plot=True, delta_ell=50, ell_cutoff=200, nside=1024, stamp_size_pixels=128, mean_cross_spectrum=None, std_cross_spectrum=None, lower_percentile_band=None, upper_percentile_band=None):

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

        # Calculate correlations with all other patches
        cov1_other_list = []
        normalized_cross_ps_other_list = []
        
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
            target_other_data = y_other[0, 0].cpu().numpy()
            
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
            
            # Mean cross-corr curve with percentile bands
            if mean_cross_spectrum is None:
                raise ValueError("mean_cross_spectrum is not provided")

            ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
            
            # Add percentile bands if available, otherwise use std bands
            if lower_percentile_band is not None and upper_percentile_band is not None:
                ax.fill_between(ell_array_cmb, 
                              lower_percentile_band, 
                              upper_percentile_band, 
                              color='gray', alpha=0.3, label='16th-84th percentile bands')
            elif std_cross_spectrum is not None:
                ax.fill_between(ell_array_cmb, 
                              mean_cross_spectrum - std_cross_spectrum, 
                              mean_cross_spectrum + std_cross_spectrum, 
                              color='gray', alpha=0.3, label='1σ bands')
            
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
            
            # Mean cross-corr curve with percentile bands
            if mean_cross_spectrum is None:
                raise ValueError("mean_cross_spectrum is not provided")

            ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
            
            # Add percentile bands if available, otherwise use std bands
            if lower_percentile_band is not None and upper_percentile_band is not None:
                ax.fill_between(ell_array_cmb, 
                              lower_percentile_band, 
                              upper_percentile_band, 
                              color='gray', alpha=0.3, label='16th-84th percentile bands')
            elif std_cross_spectrum is not None:
                ax.fill_between(ell_array_cmb, 
                              mean_cross_spectrum - std_cross_spectrum, 
                              mean_cross_spectrum + std_cross_spectrum, 
                              color='gray', alpha=0.3, label='1σ bands')
            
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
    metrics = calculate_metrics(model, dataloader, device)
    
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
    #input_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_small.npy"
    #target_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_large.npy"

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
        model_path = os.path.join(experiment_dir, "results_DustFilaments/checkpoint_153600_19200.pt")
    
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
                                 stamp_size_pixels=128, dataset_split='train'),
        'val': calculate_metrics(model, val_loader, device, 
                               delta_ell=50, ell_cutoff=200, nside=1024, 
                               stamp_size_pixels=128, dataset_split='val'),
        'test': calculate_metrics(model, test_loader, device, 
                                delta_ell=50, ell_cutoff=200, nside=1024, 
                                stamp_size_pixels=128, dataset_split='test')
    }
    mean_cross_spectrum_train = metrics['train']['mean cross-spectrum (across patches)']
    std_cross_spectrum_train = metrics['train']['std cross-spectrum (across patches)']
    lower_percentile_train = metrics['train'].get('lower_percentile_band', None)
    upper_percentile_train = metrics['train'].get('upper_percentile_band', None)
    
    mean_cross_spectrum_val = metrics['val']['mean cross-spectrum (across patches)']
    std_cross_spectrum_val = metrics['val']['std cross-spectrum (across patches)']
    lower_percentile_val = metrics['val'].get('lower_percentile_band', None)
    upper_percentile_val = metrics['val'].get('upper_percentile_band', None)
    
    mean_cross_spectrum_test = metrics['test']['mean cross-spectrum (across patches)']
    std_cross_spectrum_test = metrics['test']['std cross-spectrum (across patches)']
    lower_percentile_test = metrics['test'].get('lower_percentile_band', None)
    upper_percentile_test = metrics['test'].get('upper_percentile_band', None)
    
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
            f.write(f"Mean Cross-Spectrum (across patches): {np.mean(metrics[split]['mean cross-spectrum (across patches)']):.6f}\n")
            f.write(f"Mean Cross-Spectrum (across ell): {metrics[split]['mean cross-spectrum (across ell)']:.6f}\n\n")
    
    print(f"\nMetrics saved to {metrics_file}")
    
    # Create visualization directory
    if args.vis_dir:
        vis_dir = args.vis_dir
        # "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/deeper_UNet/experiment_full_dataset/results_DustFilaments/pysm_d12_1024/visualizations"
    else:
        vis_dir = os.path.join(experiment_dir, 'results_DustFilaments/visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions for each dataset
    #print("\nVisualizing training set predictions...")
    #visualize_predictions(model, train_loader, device, vis_dir, 'train', num_samples=args.num_samples, visualize_all=args.visualize_all, saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_train)
    
    print("\nVisualizing validation set predictions...")
    visualize_predictions(model, val_loader, device, vis_dir, 'val', num_samples=args.num_samples, visualize_all=args.visualize_all, saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_val, std_cross_spectrum=std_cross_spectrum_val, lower_percentile_band=lower_percentile_val, upper_percentile_band=upper_percentile_val)
    
    print("\nVisualizing test set predictions...")
    visualize_predictions(model, test_loader, device, vis_dir, 'test', num_samples=args.num_samples, visualize_all=args.visualize_all, saliency_plot=args.saliency_plot, mean_cross_spectrum=mean_cross_spectrum_test, std_cross_spectrum=std_cross_spectrum_test, lower_percentile_band=lower_percentile_test, upper_percentile_band=upper_percentile_test)
    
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