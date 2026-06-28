import numpy as np
import torch
import pickle
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import sys, os
import random
import argparse
from accelerate import Accelerator

# Add the path of folder to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(files_dir))

import data
import common_vars
from common_vars import *

# for per-patch power spectrum
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
from cmb_tools_main import *

# Import the model architecture
from dynamical_unet import UNET

# Set matplotlib parameters
plt.rcParams.update({"text.usetex": False})

def denormalize(data, mean, std):
    """Denormalize data that was normalized with z-score standardization"""
    print(f"  Denormalizing data of type: {type(data)}, shape: {data.shape if isinstance(data, np.ndarray) else data.size()}")
    print(f"  Using mean: {mean}, std: {std}")
    
    if isinstance(data, np.ndarray):
        result = data * std + mean
    else:  # torch.Tensor
        result = data * std + mean
        
    print(f"  Denormalization complete. Result type: {type(result)}, shape/size: {result.shape if isinstance(result, np.ndarray) else result.size()}")
    return result

def visualize_model_predictions(model, num_samples=5, seed=42, model_rank=0):
    """
    Visualize predictions from the trained model on train, valid, and test sets.
    
    Args:
        model: The trained model
        num_samples: Number of samples to visualize from each set
        seed: Random seed for reproducibility
        model_rank: Rank of the model used for visualization (for filename)
    """
    # Initialize accelerator
    accelerator = Accelerator()
    
    # Set seed for reproducibility
    torch.manual_seed(seed)
    random.seed(seed)
    
    # Load dataset
    ell_cutoff = 200
    directory = '/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12'
    dataset_path = f'{directory}/X_Y_dataset_nside_{nside}_3maps_ell{ell_cutoff}.pkl'
    freq_names = ['B-mode', 'E-mode', 'Temp']
    
    try:
        with open(dataset_path, 'rb') as file:
            X_Y_dataset = pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
    # Use the same data splitting as in training
    data_splits = data.organize_data_4(freq_names, X_Y_dataset, train_ratio=0.8)
    
    # Create training dataset first to get normalization stats
    train_dataset = data.CMBPatchesDataset(
        image_dict=data_splits, 
        freq_names=freq_names, 
        dataset_type='train', 
        transform=None,
        normalize=True, 
        remove_mean=False, 
        gpu=True
    )
    
    # Get normalization stats from training dataset
    train_mean_input = train_dataset.mean_input
    train_std_input = train_dataset.std_input
    train_mean_target = train_dataset.mean_target
    train_std_target = train_dataset.std_target
    
    # Create validation dataset using training stats
    valid_dataset = data.CMBPatchesDataset(
        image_dict=data_splits, 
        freq_names=freq_names, 
        dataset_type='valid', 
        transform=None,
        mean_input=train_mean_input,
        std_input=train_std_input,
        mean_target=train_mean_target,
        std_target=train_std_target,
        normalize=True, 
        remove_mean=False, 
        gpu=True
    )
    
    # Create test dataset using training stats
    test_dataset = data.CMBPatchesDataset(
        image_dict=data_splits, 
        freq_names=freq_names, 
        dataset_type='test', 
        transform=None,
        mean_input=train_mean_input,
        std_input=train_std_input,
        mean_target=train_mean_target,
        std_target=train_std_target,
        normalize=True, 
        remove_mean=False, 
        gpu=True
    )
    
    # Set model to evaluation mode
    model.eval()
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=1, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)
    
    # Prepare model and dataloaders with accelerator
    model = accelerator.prepare(model)
    train_loader = accelerator.prepare(train_loader)
    valid_loader = accelerator.prepare(valid_loader)
    test_loader = accelerator.prepare(test_loader)
    
    # Function to visualize predictions for a given dataloader
    def visualize_dataloader(dataloader, title, save_name, n_samples):
        # Sample random examples
        n_samples = min(n_samples, len(dataloader))
        sample_indices = random.sample(range(len(dataloader)), n_samples)
        
        # Create figure
        fig = plt.figure(figsize=(18, n_samples * 4))
        gs = fig.add_gridspec(n_samples, 6, hspace=0.3, wspace=0.4)
        
        for i, idx in enumerate(sample_indices):
            # Get sample
            inputs, target = next(iter(dataloader))
            
            # Get prediction with accelerator
            with torch.no_grad():
                prediction = model(inputs).squeeze(0)
            
            # Move tensors to CPU using accelerator unwrap_model
            inputs_np = accelerator.gather(inputs).squeeze(0).cpu().numpy()
            target_np = accelerator.gather(target).squeeze(0).cpu().numpy()
            prediction_np = accelerator.gather(prediction).cpu().numpy()
            
            # Denormalize to original scale
            inputs_denorm = np.zeros_like(inputs_np)
            for j in range(3):
                inputs_denorm[j] = denormalize(inputs_np[j], train_mean_input[j].item(), train_std_input[j].item())
            
            target_denorm = denormalize(target_np, train_mean_target, train_std_target)
            prediction_denorm = denormalize(prediction_np, train_mean_target, train_std_target)
            
            # Squeeze extra dimensions for plotting
            target_denorm = target_denorm.squeeze()
            prediction_denorm = prediction_denorm.squeeze()
            
            # Calculate error in original scale
            error_np = target_denorm - prediction_denorm
            
            # Calculate MSE and correlation coefficient in original scale
            mse = np.mean(error_np**2)
            target_flat = target_denorm.flatten()
            pred_flat = prediction_denorm.flatten()
            corrcoef = np.corrcoef(target_flat, pred_flat)[0, 1]
            
            # Plot the 3 input channels
            for j in range(3):
                ax = fig.add_subplot(gs[i, j])
                im = ax.imshow(inputs_denorm[j], cmap='RdYlBu')
                ax.set_title(f"Input {freq_names[j]}")
                ax.axis('off')
                
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
            
            # Plot target
            ax = fig.add_subplot(gs[i, 3])
            im = ax.imshow(target_denorm, cmap='RdYlBu')
            ax.set_title("Target")
            ax.axis('off')
            
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Plot prediction with MSE and corrcoef
            ax = fig.add_subplot(gs[i, 4])
            im = ax.imshow(prediction_denorm, cmap='RdYlBu')
            ax.set_title(f"Prediction\nMSE: {mse:.2e}\nCorr: {corrcoef:.4f}", fontsize=9)
            ax.axis('off')
            
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im, cax=cax)
            
            # Add histogram comparison
            ax = fig.add_subplot(gs[i, 5])
            ax.set_box_aspect(1.0)
            
            all_values = np.concatenate([target_denorm.flatten(), prediction_denorm.flatten()])
            min_val, max_val = np.min(all_values), np.max(all_values)
            bins = np.linspace(min_val, max_val, 50)
            
            ax.hist(target_denorm.flatten(), bins=bins, alpha=0.7, label='Target', density=True)
            ax.hist(prediction_denorm.flatten(), bins=bins, alpha=0.7, label='Prediction', density=True)
            ax.set_title('Pixel Value Distribution')
            ax.set_xlabel('Pixel Value')
            ax.set_ylabel('Density')
            ax.legend(loc='upper right', fontsize='small')
            
            ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
            ax.autoscale(tight=True)
        
        plt.suptitle(title, y=1.02)
        plt.tight_layout()
        plt.savefig(f'{save_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Visualize predictions for each dataset
    visualize_dataloader(train_loader, f"Training Set Predictions (Model Rank {model_rank})", f"train_predictions_rank{model_rank}", num_samples)
    visualize_dataloader(valid_loader, f"Validation Set Predictions (Model Rank {model_rank})", f"valid_predictions_rank{model_rank}", num_samples)
    visualize_dataloader(test_loader, f"Test Set Predictions (Model Rank {model_rank})", f"test_predictions_rank{model_rank}", num_samples)

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Visualize predictions from a trained model')
    parser.add_argument('--rank', type=int, default=0, help='Rank of the model to load (0=best, 1=second best, etc.)')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to visualize')
    parser.add_argument('--seed', type=int, default=4, help='Random seed for reproducibility')
    args = parser.parse_args()
    
    # Initialize accelerator with mixed precision if requested
    accelerator = Accelerator(mixed_precision='fp16')
    
    # Import the load_best_model function
    from load_best_model import load_best_model
    
    # Load the model with the specified rank
    with accelerator.main_process_first():
        model = load_best_model(model_rank=args.rank)
    
    # Visualize predictions
    visualize_model_predictions(model, num_samples=args.num_samples, seed=args.seed, model_rank=args.rank)
    
    print(f"Visualization for model rank {args.rank} completed successfully!") 