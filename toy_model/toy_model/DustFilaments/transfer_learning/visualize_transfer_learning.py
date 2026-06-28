#!/usr/bin/env python3
"""
Visualization script for Transfer Learning U-Net model on DustFilaments dataset

This script evaluates the fine-tuned transfer learning model and visualizes its predictions
on the test dataset, using the same logic as the original visualization script.

Usage:
    python visualize_transfer_learning.py --model_path experiment_full_dataset/results_DustFilaments_transfer/best_model_30720_3840.pt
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
from cmb_tools_main import calculate_2d_spectrum

plt.rcParams['text.usetex'] = False

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Visualize Transfer Learning model predictions')
    parser.add_argument('--model_path', type=str, 
                      default='experiment_full_dataset/results_DustFilaments_transfer/best_model_30720_3840.pt',
                      help='Path to the fine-tuned model checkpoint')
    parser.add_argument('--correlation_threshold', type=float, default=0.75,
                      help='Minimum correlation coefficient to save visualization')
    parser.add_argument('--save_metrics', action='store_true',
                      help='Save detailed metrics to file')
    parser.add_argument('--saliency_plot', action='store_true', default=False,
                      help='Enable saliency plot overlay')
    parser.add_argument('--inverted_color', action='store_true', default=False,
                      help='Use inverted color scheme for black background presentations')
    parser.add_argument('--delta_ell', type=int, default=50,
                      help='Delta ell for power spectrum calculation')
    parser.add_argument('--ell_cutoff', type=int, default=200,
                      help='Ell cutoff for power spectrum calculation')
    parser.add_argument('--nside', type=int, default=1024,
                      help='Nside for power spectrum calculation')
    parser.add_argument('--stamp_size_pixels', type=int, default=128,
                      help='Stamp size in pixels for power spectrum calculation')
    parser.add_argument('--dataset_split', type=str, choices=['train', 'val', 'test', 'all'], default='test',
                      help='Which dataset split to process (default: test)')
    parser.add_argument('--metrics_only', action='store_true',
                      help='Only calculate and save metrics, skip visualization')
    return parser.parse_args()

def load_model_and_config(model_path):
    """Load the fine-tuned model and its configuration"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract configuration
    if 'config' in checkpoint:
        config = checkpoint['config']
    else:
        # Default configuration if not found in checkpoint
        config = {
            "batch_size": 32,
            "learning_rate": 1e-3,
            "weight_decay": 5e-4,
            "in_channels": 1,
            "out_channels": 1,
            "feature_dims": [32, 64, 128, 256, 512, 1024],
            "negative_slope": 0.01,
            "toy_model": "DustFilaments",
            "normalize": False
        }
    
    # Create model
    model = architecture.UNET(
        config["in_channels"],
        config["out_channels"],
        config["feature_dims"],
        config["negative_slope"]
    ).to(device)
    
    # Load model weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model, config

def organize_numpy_arrays(input_data, target_data, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42):
    """Organize numpy arrays into train/val/test splits"""
    np.random.seed(random_state)
    
    n_samples = len(input_data)
    indices = np.random.permutation(n_samples)
    
    train_end = int(n_samples * train_ratio)
    val_end = train_end + int(n_samples * val_ratio)
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    return {
        'train': {
            'input': input_data[train_indices],
            'target': target_data[train_indices]
        },
        'valid': {
            'input': input_data[val_indices],
            'target': target_data[val_indices]
        },
        'test': {
            'input': input_data[test_indices],
            'target': target_data[test_indices]
        }
    }

class SimpleDataset(torch.utils.data.Dataset):
    """Simple dataset for DustFilaments data"""
    def __init__(self, toy_model, normalize, dataset_type, image_dict):
        self.toy_model = toy_model
        self.normalize = normalize
        self.dataset_type = dataset_type
        self.image_dict = image_dict
    
    def __len__(self):
        return len(self.image_dict[self.dataset_type]['input'])
    
    def __getitem__(self, idx):
        x = torch.from_numpy(self.image_dict[self.dataset_type]['input'][idx]).float()
        y = torch.from_numpy(self.image_dict[self.dataset_type]['target'][idx]).float()
        
        # Add channel dimension
        x = x.unsqueeze(0)  # [1, H, W]
        y = y.unsqueeze(0)  # [1, H, W]
        
        return x, y

def calculate_single_metrics(pred, target):
    """Calculate MSE, correlation, and target squared mean for a single prediction"""
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    
    mse = np.mean((pred - target) ** 2)
    target_squared_mean = np.mean(target ** 2)
    
    try:
        corr = np.corrcoef(pred.flatten(), target.flatten())[0, 1]
    except Exception as e:
        print(f"Error calculating correlation: {e}")
        corr = 0.0
    
    return mse, corr, target_squared_mean

def calculate_metrics(model, dataloader, device, delta_ell=50, ell_cutoff=200, nside=1024, stamp_size_pixels=128):
    """Calculate comprehensive metrics for the model"""
    model.eval()
    all_mse = []
    all_corr = []
    all_target_squared_mean = []
    normalized_cross_ps_list = []
    res_arcmin = int(hp.nside2resol(nside, arcmin=True))
    
    print("Computing metrics...")
    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Calculating metrics"):
            x = x.to(device)
            y = y.to(device)
            
            pred = model(x)
            
            pred_np = pred.cpu().numpy()
            target_np = y.cpu().numpy()
            
            pred_np = np.nan_to_num(pred_np, nan=0.0, posinf=0.0, neginf=0.0)
            target_np = np.nan_to_num(target_np, nan=0.0, posinf=0.0, neginf=0.0)
            
            mse = np.mean((pred_np - target_np) ** 2)
            target_squared_mean = np.mean(target_np ** 2)
            
            try:
                corr = np.corrcoef(pred_np.flatten(), target_np.flatten())[0, 1]
            except Exception as e:
                print(f"Error calculating correlation: {e}")
                corr = 0.0
            
            all_mse.append(mse)
            all_corr.append(corr)
            all_target_squared_mean.append(target_squared_mean)
            
            # Calculate cross power spectrum
            pred_2d = np.squeeze(pred_np)
            target_2d = np.squeeze(target_np)
            
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred_2d, target_2d, 
                                                                delta_ell=delta_ell, ell_max=ell_cutoff,
                                                                pix_size=res_arcmin, N=stamp_size_pixels, 
                                                                lib_mode='NumPy')
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred_2d, pred_2d, 
                                                              delta_ell=delta_ell, ell_max=ell_cutoff,
                                                              pix_size=res_arcmin, N=stamp_size_pixels, 
                                                              lib_mode='NumPy')
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(target_2d, target_2d, 
                                                              delta_ell=delta_ell, ell_max=ell_cutoff,
                                                              pix_size=res_arcmin, N=stamp_size_pixels, 
                                                              lib_mode='NumPy')
            
            normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
            normalized_cross_ps_list.append(normalized_cross_ps)
    
    mean_cross_spectrum = np.mean(normalized_cross_ps_list, axis=0)
    std_cross_spectrum = np.std(normalized_cross_ps_list, axis=0)
    
    return {
        'mse': np.mean(all_mse),
        'spatial correlation': np.mean(all_corr),
        'mean cross-spectrum (across ell)': np.mean(mean_cross_spectrum),
        'mean cross-spectrum (across patches)': mean_cross_spectrum,
        'std cross-spectrum (across patches)': std_cross_spectrum,
        'all_mse': all_mse,
        'all_corr': all_corr,
        'all_target_squared_mean': all_target_squared_mean,
        'ell_array': ell_array_cmb
    }

def visualize_predictions_filtered(model, dataloader, device, output_dir, split, correlation_threshold=0.75, 
                                 saliency_plot=False, inverted_color=False, delta_ell=50, ell_cutoff=200, 
                                 nside=1024, stamp_size_pixels=128, mean_cross_spectrum=None, std_cross_spectrum=None):
    """Visualize model predictions only if correlation is above threshold"""
    res_arcmin = int(hp.nside2resol(nside, arcmin=True))
    
    # Set up color scheme
    if inverted_color:
        cmap_main = 'RdYlBu'
        cmap_saliency = 'plasma'
        hist_color = '#FFA500'
        line_colors = {
            'mean_curve': '#0000FF',
            'patch_curve': '#808080',
            'zero_line': '#00FFFF',
            'corr_line': '#FF00FF'
        }
        text_color = 'black'
        edge_color = 'black'
    else:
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
    
    print(f"Processing {split} set with correlation threshold > {correlation_threshold}")
    
    # Collect all predictions and targets
    print("Collecting predictions and targets...")
    all_predictions = []
    all_targets = []
    all_inputs = []
    all_saliencies = []
    
    for i, (x, y) in enumerate(tqdm(dataloader, desc="Collecting predictions")):
        x = x.to(device)
        y = y.to(device)
        
        with torch.no_grad():
            pred = model(x)
        
        saliency = None
        if saliency_plot:
            x.requires_grad_(True)
            pred_grad = model(x)
            pred_grad.mean().backward()
            saliency = x.grad.abs().cpu().numpy()[0, 0]
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        
        all_predictions.append(pred[0, 0].cpu().numpy())
        all_targets.append(y[0, 0].cpu().numpy())
        all_inputs.append(x[0, 0].detach().cpu().numpy())
        all_saliencies.append(saliency)
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_inputs = np.array(all_inputs)
    
    # Calculate correlations and identify patches to visualize
    print("Calculating correlations...")
    patches_to_visualize = []
    
    for i in tqdm(range(len(all_predictions)), desc="Calculating correlations"):
        pred_data = all_predictions[i]
        target_data = all_targets[i]
        
        mse, corr, target_squared_mean = calculate_single_metrics(pred_data, target_data)
        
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
    
    # Visualize selected patches
    print("Visualizing selected patches...")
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
        
        # Calculate cross power spectrum
        pred_data_2d = np.squeeze(pred_data)
        target_data_2d = np.squeeze(target_data)
        
        ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred_data_2d, target_data_2d, 
                                                            delta_ell=delta_ell, ell_max=ell_cutoff,
                                                            pix_size=res_arcmin, N=stamp_size_pixels, 
                                                            lib_mode='NumPy')
        ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred_data_2d, pred_data_2d, 
                                                          delta_ell=delta_ell, ell_max=ell_cutoff,
                                                          pix_size=res_arcmin, N=stamp_size_pixels, 
                                                          lib_mode='NumPy')
        ell_array_cmb, cl_true_true = calculate_2d_spectrum(target_data_2d, target_data_2d, 
                                                          delta_ell=delta_ell, ell_max=ell_cutoff,
                                                          pix_size=res_arcmin, N=stamp_size_pixels, 
                                                          lib_mode='NumPy')
        
        normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
        
        # Calculate correlations with other patches
        cov1_other_list = []
        for j in range(len(all_predictions)):
            if j == i:
                continue
            try:
                corr_other = np.corrcoef(pred_data.flatten(), all_targets[j].flatten())[0, 1]
            except Exception as e:
                corr_other = 0.0
            cov1_other_list.append(corr_other)
        
        top_X = np.nanpercentile(cov1_other_list, 84)
        
        # Create visualization
        if saliency_plot:
            fig, axs = plt.subplots(1, 6, figsize=(36, 6), gridspec_kw={'width_ratios': [1, 1, 1, 1, 1.2, 1.2]})
            
            # Input
            ax = axs[0]
            im = ax.imshow(input_data, cmap=cmap_main)
            ax.set_title('Input (Small-scale)', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Input with saliency
            ax = axs[1]
            im_base = ax.imshow(input_data, cmap=cmap_main)
            ax.set_title('Input with Saliency Overlay', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im_base, cax=cax)
            ax.imshow(saliency, cmap=cmap_saliency, alpha=0.5)
            
            # Prediction
            ax = axs[2]
            im = ax.imshow(pred_data, cmap=cmap_main)
            ax.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Target
            ax = axs[3]
            im = ax.imshow(target_data, cmap=cmap_main)
            ax.set_title(f'Target (Large-scale)\nSquared Mean: {target_squared_mean:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Cross power spectrum
            ax = axs[4]
            ax.axhline(0, color=line_colors['zero_line'])
            if mean_cross_spectrum is not None:
                ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
                if std_cross_spectrum is not None:
                    ax.fill_between(ell_array_cmb, 
                                  mean_cross_spectrum - std_cross_spectrum, 
                                  mean_cross_spectrum + std_cross_spectrum, 
                                  color='gray', alpha=0.3, label='1σ bands')
            ax.plot(ell_array_cmb, normalized_cross_ps, marker='o', linestyle='-', color=line_colors['patch_curve'])
            ax.set_xlabel(r'$\ell$ (Multipole)', color=text_color)
            ax.set_ylabel(r'$\tilde{C}_\ell^{True,Pred}$', color=text_color)
            ax.set_title('Normalized Cross Power Spectrum', color=text_color)
            
            # Histogram
            ax = axs[5]
            n, bins, patches = ax.hist(cov1_other_list, bins=30, alpha=0.7, color=hist_color, label='Correlation values')
            for patch in patches:
                patch.set_edgecolor(edge_color)
            
            vert_line_color = line_colors['corr_line'] if corr >= top_X else '#00FFFF'
            ax.axvline(corr, color=vert_line_color, linestyle='dashed', linewidth=2, 
                      label=f'Corr ({corr:.2f}, {top_X:.2f})')
            ax.set_xlabel('Correlation coefficient', color=text_color)
            ax.set_ylabel('Frequency', color=text_color)
            ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8)
            
        else:
            # Create figure without saliency (5 columns)
            fig, axs = plt.subplots(1, 5, figsize=(30, 6), gridspec_kw={'width_ratios': [1, 1, 1, 1.2, 1.2]})
            
            # Input
            ax = axs[0]
            im = ax.imshow(input_data, cmap=cmap_main)
            ax.set_title('Input (Small-scale)', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Prediction
            ax = axs[1]
            im = ax.imshow(pred_data, cmap=cmap_main)
            ax.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Target
            ax = axs[2]
            im = ax.imshow(target_data, cmap=cmap_main)
            ax.set_title(f'Target (Large-scale)\nSquared Mean: {target_squared_mean:.6f}', color=text_color)
            ax.set_xticks([])
            ax.set_yticks([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Cross power spectrum
            ax = axs[3]
            ax.axhline(0, color=line_colors['zero_line'])
            if mean_cross_spectrum is not None:
                ax.plot(ell_array_cmb, mean_cross_spectrum, linestyle='-', color='gray', linewidth=5, alpha=0.6)
                if std_cross_spectrum is not None:
                    ax.fill_between(ell_array_cmb, 
                                  mean_cross_spectrum - std_cross_spectrum, 
                                  mean_cross_spectrum + std_cross_spectrum, 
                                  color='gray', alpha=0.3, label='1σ bands')
            ax.plot(ell_array_cmb, normalized_cross_ps, marker='o', linestyle='-', color=line_colors['patch_curve'])
            ax.set_xlabel(r'$\ell$ (Multipole)', color=text_color)
            ax.set_ylabel(r'$\tilde{C}_\ell^{True,Pred}$', color=text_color)
            ax.set_title('Normalized Cross Power Spectrum', color=text_color)
            
            # Histogram
            ax = axs[4]
            n, bins, patches = ax.hist(cov1_other_list, bins=30, alpha=0.7, color=hist_color, label='Correlation values')
            for patch in patches:
                patch.set_edgecolor(edge_color)
            
            vert_line_color = line_colors['corr_line'] if corr >= top_X else '#00FFFF'
            ax.axvline(corr, color=vert_line_color, linestyle='dashed', linewidth=2, 
                      label=f'Corr ({corr:.2f}, {top_X:.2f})')
            ax.set_xlabel('Correlation coefficient', color=text_color)
            ax.set_ylabel('Frequency', color=text_color)
            ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.8)
        
        plt.tight_layout()
        filename_suffix = '_invert' if inverted_color else ''
        plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}_corr_{corr:.3f}{filename_suffix}.png'), 
                   bbox_inches='tight')
        plt.close()
        
        saved_count += 1
    
    total_count = len(all_predictions)
    print(f"Saved {saved_count} visualizations out of {total_count} total samples")
    print(f"Percentage saved: {saved_count/total_count*100:.2f}%")
    
    return saved_count, total_count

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
    
    # Load DustFilaments data
    print("Loading DustFilaments data...")
    input_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy"
    target_file = "/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy"
    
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
    
    # Load fine-tuned model
    print(f"Loading fine-tuned model from: {args.model_path}")
    model, config = load_model_and_config(args.model_path)
    model = model.to(device)
    
    print(f"Model configuration: {config}")
    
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
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # Calculate metrics
    metrics = {}
    mean_cross_spectrum_train = None
    mean_cross_spectrum_val = None
    mean_cross_spectrum_test = None
    
    if args.dataset_split in ['train', 'all']:
        print("Calculating metrics for training set...")
        metrics['train'] = calculate_metrics(model, train_loader, device, 
                                           delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, 
                                           nside=args.nside, stamp_size_pixels=args.stamp_size_pixels)
        mean_cross_spectrum_train = metrics['train']['mean cross-spectrum (across patches)']
        std_cross_spectrum_train = metrics['train']['std cross-spectrum (across patches)']
    
    if args.dataset_split in ['val', 'all']:
        print("Calculating metrics for validation set...")
        metrics['val'] = calculate_metrics(model, val_loader, device, 
                                         delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, 
                                         nside=args.nside, stamp_size_pixels=args.stamp_size_pixels)
        mean_cross_spectrum_val = metrics['val']['mean cross-spectrum (across patches)']
        std_cross_spectrum_val = metrics['val']['std cross-spectrum (across patches)']
    
    if args.dataset_split in ['test', 'all']:
        print("Calculating metrics for test set...")
        metrics['test'] = calculate_metrics(model, test_loader, device, 
                                          delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, 
                                          nside=args.nside, stamp_size_pixels=args.stamp_size_pixels)
        mean_cross_spectrum_test = metrics['test']['mean cross-spectrum (across patches)']
        std_cross_spectrum_test = metrics['test']['std cross-spectrum (across patches)']
    
    # Create visualization directory
    model_name = os.path.basename(args.model_path).replace('.pt', '')
    vis_dir = f"experiment_full_dataset/results_DustFilaments_transfer/visualizations_{model_name}"
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions
    if not args.metrics_only:
        print(f"\nVisualizing predictions with correlation threshold > {args.correlation_threshold}")
        
        if args.dataset_split in ['train', 'all']:
            print("\nVisualizing training set predictions...")
            train_saved, train_total = visualize_predictions_filtered(
                model, train_loader, device, vis_dir, 'train', args.correlation_threshold, 
                saliency_plot=args.saliency_plot, inverted_color=args.inverted_color, 
                mean_cross_spectrum=mean_cross_spectrum_train, std_cross_spectrum=std_cross_spectrum_train,
                delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                stamp_size_pixels=args.stamp_size_pixels
            )
        
        if args.dataset_split in ['val', 'all']:
            print("\nVisualizing validation set predictions...")
            val_saved, val_total = visualize_predictions_filtered(
                model, val_loader, device, vis_dir, 'val', args.correlation_threshold,
                saliency_plot=args.saliency_plot, inverted_color=args.inverted_color, 
                mean_cross_spectrum=mean_cross_spectrum_val, std_cross_spectrum=std_cross_spectrum_val,
                delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                stamp_size_pixels=args.stamp_size_pixels
            )
        
        if args.dataset_split in ['test', 'all']:
            print("\nVisualizing test set predictions...")
            test_saved, test_total = visualize_predictions_filtered(
                model, test_loader, device, vis_dir, 'test', args.correlation_threshold,
                saliency_plot=args.saliency_plot, inverted_color=args.inverted_color, 
                mean_cross_spectrum=mean_cross_spectrum_test, std_cross_spectrum=std_cross_spectrum_test,
                delta_ell=args.delta_ell, ell_cutoff=args.ell_cutoff, nside=args.nside, 
                stamp_size_pixels=args.stamp_size_pixels
            )
    
    # Save detailed metrics
    if args.save_metrics:
        metrics_file = os.path.join(vis_dir, f'detailed_metrics_{args.dataset_split}.txt')
        with open(metrics_file, 'w') as f:
            f.write(f"Detailed Metrics for Transfer Learning Model\n")
            f.write("="*60 + "\n\n")
            f.write("Model Configuration:\n")
            f.write(f"Model path: {args.model_path}\n")
            f.write(f"Normalization: {config.get('normalize', False)}\n")
            f.write(f"In channels: {config['in_channels']}\n")
            f.write(f"Out channels: {config['out_channels']}\n")
            f.write(f"Feature dims: {config['feature_dims']}\n")
            f.write(f"Negative slope: {config['negative_slope']}\n\n")
            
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
    print(f"Model: {args.model_path}")
    print(f"Correlation threshold: {args.correlation_threshold}")
    print(f"Dataset split: {args.dataset_split}")
    print(f"Metrics-only mode: {args.metrics_only}")
    
    if not args.metrics_only:
        print(f"Visualizations saved to: {vis_dir}")
    
    # Print metrics summary
    for split in ['train', 'val', 'test']:
        if split in metrics:
            print(f"\n{split.upper()} SET:")
            print(f"  MSE: {metrics[split]['mse']:.6f}")
            print(f"  Spatial Correlation: {metrics[split]['spatial correlation']:.6f}")
            print(f"  Mean Cross-Spectrum: {metrics[split]['mean cross-spectrum (across ell)']:.6f}")

if __name__ == "__main__":
    main()
