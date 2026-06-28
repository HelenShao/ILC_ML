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
import logging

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

def denormalize(data, mean, std, data_label: str, channel_index: int | None = None, logger=None):
    """Denormalize data that was normalized with z-score standardization"""
    
    log_func = logger.info if logger else print
    
    label_info = f"Data Label: {data_label}"
    if data_label == "Input" and channel_index is not None:
        label_info += f" (Channel {channel_index})"
        
    log_func(f"  Denormalizing {label_info}")
    log_func(f"  Using mean: {mean}, std: {std}")
    
    if isinstance(data, np.ndarray):
        result = data * std + mean
    else:  # torch.Tensor
        result = data * std + mean
        
    log_func(f"  Denormalization complete for {label_info}")
    return result

def visualize_model_predictions(model_tuple, num_samples=5, seed=42, model_rank=0, logger=None, visualize=True):
    """
    Visualize predictions from the trained model on train, valid, and test sets.
    
    Args:
        model_tuple: Tuple containing the (model, trial_num)
        num_samples: Number of samples to visualize from each set
        seed: Random seed for reproducibility
        model_rank: Rank of the model used for visualization (for filename)
        logger: Logger object for logging information
        visualize: Whether to visualize predictions
    """
    model, trial_num = model_tuple # Unpack the model here
    log_func = logger.info if logger else print
    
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
    model = accelerator.prepare(model) # Prepare the unpacked model
    train_loader = accelerator.prepare(train_loader)
    valid_loader = accelerator.prepare(valid_loader)
    test_loader = accelerator.prepare(test_loader)
    
    # Function to visualize predictions for a given dataloader
    def visualize_dataloader(dataloader, title, save_name, n_samples, current_logger):
        log_func_inner = current_logger.info if current_logger else print
        # Sample random examples
        n_samples = min(n_samples, len(dataloader))
        
        # Lists to store metrics for averaging
        normalized_mses = []
        denormalized_mses = []
        denormalized_corrs = []
        
        # First pass: collect samples with correlation > 0.8, up to 10 samples
        high_corr_samples = []
        
        log_func_inner(f"\nProcessing {title}...")
        
        # Use dataloader directly, getting one batch at a time
        dataloader_iter = iter(dataloader)
        sample_index = 0
        
        while len(high_corr_samples) < 10 and sample_index < n_samples:
            try:
                inputs, target = next(dataloader_iter)
            except StopIteration:
                log_func_inner("Warning: Ran out of samples in dataloader before reaching num_samples.")
                break # Exit if dataloader is exhausted

            # Get prediction with accelerator
            with torch.no_grad():
                prediction = model(inputs)
            
            # --- Calculate MSE before denormalization ---
            # Move to CPU for calculation
            target_norm_cpu = accelerator.gather(target).cpu()
            prediction_norm_cpu = accelerator.gather(prediction).cpu()
            
            # Squeeze batch dimension if present (should be 1 here)
            target_norm_cpu = target_norm_cpu.squeeze(0)
            prediction_norm_cpu = prediction_norm_cpu.squeeze(0)
            
            mse_normalized = torch.mean((target_norm_cpu - prediction_norm_cpu)**2).item()
            normalized_mses.append(mse_normalized)
            # --------------------------------------------
            
            # Move tensors to CPU numpy for denormalization and plotting
            inputs_np = accelerator.gather(inputs).squeeze(0).cpu().numpy()
            target_np = target_norm_cpu.numpy() # Already on CPU
            prediction_np = prediction_norm_cpu.numpy() # Already on CPU
            
            log_func_inner(f"Sample {sample_index+1}/{n_samples}: Normalized MSE = {mse_normalized:.4e}")

            # Denormalize to original scale
            log_func_inner(" Denormalizing...")
            inputs_denorm = np.zeros_like(inputs_np)
            for j in range(3):
                inputs_denorm[j] = denormalize(inputs_np[j], train_mean_input[j].item(), train_std_input[j].item(), "Input", j, logger=current_logger)
            
            target_denorm = denormalize(target_np, train_mean_target, train_std_target, "Target", logger=current_logger)
            prediction_denorm = denormalize(prediction_np, train_mean_target, train_std_target, "Prediction", logger=current_logger)
            
            # Squeeze extra dimensions for plotting
            target_denorm = target_denorm.squeeze()
            prediction_denorm = prediction_denorm.squeeze()
            
            # Calculate error in original scale
            error_np = target_denorm - prediction_denorm
            
            # Calculate MSE and correlation coefficient in original scale
            mse_denormalized = np.mean(error_np**2)
            target_flat = target_denorm.flatten()
            pred_flat = prediction_denorm.flatten()
            # Handle potential NaNs in correlation if variance is zero
            if np.var(target_flat) == 0 or np.var(pred_flat) == 0:
                corrcoef = np.nan # Assign NaN if variance is zero
            else:
                corrcoef = np.corrcoef(target_flat, pred_flat)[0, 1]
                
            denormalized_mses.append(mse_denormalized)
            if not np.isnan(corrcoef): # Only include valid correlations
                denormalized_corrs.append(corrcoef)
            
            log_func_inner(f"  Denormalized MSE: {mse_denormalized:.4e}, Correlation: {corrcoef:.4f}")

            # Store samples with correlation > 0.8
            if corrcoef > 0.8:
                high_corr_samples.append({
                    'inputs_denorm': inputs_denorm,
                    'target_denorm': target_denorm,
                    'prediction_denorm': prediction_denorm,
                    'mse_denormalized': mse_denormalized,
                    'corrcoef': corrcoef
                })
                log_func_inner(f"  Found high correlation sample ({len(high_corr_samples)}/10)")
                if visualize == True:
                    if len(high_corr_samples) >= 10:
                        log_func_inner("  Reached 10 high correlation samples, stopping search.")
                        break
                    
            sample_index += 1
        
        # Only create figure if we have samples to plot
        if visualize == True:
            print("Visualize is True")
            num_to_plot = len(high_corr_samples)
            if num_to_plot > 0:
                log_func_inner(f"Creating figure with {num_to_plot} high correlation samples")
                # Create appropriately sized figure based on actual number of samples to plot
                fig = plt.figure(figsize=(18, num_to_plot * 4))
                gs = fig.add_gridspec(num_to_plot, 6, hspace=0.3, wspace=0.4)
                
                # Plot the high correlation samples
                for i, sample in enumerate(high_corr_samples):
                    inputs_denorm = sample['inputs_denorm']
                    target_denorm = sample['target_denorm']
                    prediction_denorm = sample['prediction_denorm']
                    mse_denormalized = sample['mse_denormalized']
                    corrcoef = sample['corrcoef']
                    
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
                    ax.set_title(f"Prediction\nMSE: {mse_denormalized:.2e}\nCorr: {corrcoef:.4f}", fontsize=9)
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
                    #ax.set_ylabel('Density')
                    ax.legend(loc='upper right', fontsize='small')
                    
                    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
                    ax.autoscale(tight=True)
                
                plt.suptitle(f"{title} (showing {num_to_plot} samples with correlation > 0.8)", y=1.02)
                plt.tight_layout()
                plt.savefig(f'{save_name}.png', dpi=300, bbox_inches='tight')
                plt.close()
            else:
                log_func_inner("No samples with correlation > 0.8 found. Skipping figure creation.")
        
        # Calculate and print average metrics
        avg_mse_normalized = np.mean(normalized_mses) if normalized_mses else np.nan
        avg_mse_denormalized = np.mean(denormalized_mses) if denormalized_mses else np.nan
        avg_corr_denormalized = np.mean(denormalized_corrs) if denormalized_corrs else np.nan
        
        log_func_inner(f"\n--- {title} Average Metrics ({len(normalized_mses)} samples) ---")
        log_func_inner(f"  Average Normalized MSE (before denorm): {avg_mse_normalized:.4e}")
        log_func_inner(f"  Average Denormalized MSE (after denorm): {avg_mse_denormalized:.4e}")
        log_func_inner(f"  Average Denormalized Correlation (after denorm): {avg_corr_denormalized:.4f}")
        log_func_inner(f"-------------------------------------------------")
        
        # Return the calculated average metrics
        return {
            "normalized_mse": avg_mse_normalized,
            "denormalized_mse": avg_mse_denormalized,
            "denormalized_corr": avg_corr_denormalized
        }
    
    # Visualize predictions for each dataset and store metrics
    metrics = {}
    metrics["train"] = visualize_dataloader(train_loader, f"Training Set Predictions (Model Rank {model_rank}, Trial {trial_num})", f"train_predictions_rank{model_rank}", num_samples, logger)
    metrics["valid"] = visualize_dataloader(valid_loader, f"Validation Set Predictions (Model Rank {model_rank}, Trial {trial_num})", f"valid_predictions_rank{model_rank}", num_samples, logger)
    metrics["test"] = visualize_dataloader(test_loader, f"Test Set Predictions (Model Rank {model_rank}, Trial {trial_num})", f"test_predictions_rank{model_rank}", num_samples, logger)
    
    # Log the final summary table
    log_func("\n" + "="*60)
    log_func("FINAL SUMMARY METRICS (Calculated over visualized samples)")
    log_func("="*60)
    log_func(f"{'Dataset':<10} | {'Avg Norm MSE':<18} | {'Avg Denorm MSE':<18} | {'Avg Denorm Corr':<18}")
    log_func("-"*60)
    for split in ["train", "valid", "test"]:
        norm_mse = metrics[split]["normalized_mse"]
        denorm_mse = metrics[split]["denormalized_mse"]
        denorm_corr = metrics[split]["denormalized_corr"]
        log_func(f"{split.capitalize():<10} | {norm_mse:<18.4e} | {denorm_mse:<18.4e} | {denorm_corr:<18.4f}")
    log_func("="*60)

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Visualize predictions from a trained model')
    parser.add_argument('--rank', type=int, default=0, help='Rank of the model to load (0=best, 1=second best, etc.)')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to visualize')
    parser.add_argument('--seed', type=int, default=4, help='Random seed for reproducibility')
    # Change default to True, use store_false to disable it with --no-fp16
    parser.add_argument('--fp16', action='store_true', default=True, help='Use mixed precision (default: True)')
    parser.add_argument('--no-fp16', dest='fp16', action='store_false', help='Disable mixed precision')
    parser.add_argument('--visualize', action='store_true', default=True)
    parser.add_argument('--no-visualize', dest='visualize', action='store_false')
    args = parser.parse_args()
    
    # --- Setup Logging ---
    log_filename = f'visualization_rank{args.rank}.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, mode='w'), # Overwrite log file each time
            logging.StreamHandler() # Also print to console
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Starting visualization for model rank {args.rank}")
    logger.info(f"Arguments: {args}")
    # ---------------------
    
    # Initialize accelerator with mixed precision if requested
    accelerator = Accelerator(mixed_precision='fp16' if args.fp16 else None)
    
    # Import the load_best_model function
    from load_best_model import load_best_model
    
    # Load the model with the specified rank
    with accelerator.main_process_first():
        logger.info("Loading model...")
        model_tuple = load_best_model(model_rank=args.rank) # Load the tuple
        logger.info(f"Model loaded (Trial {model_tuple[1]}).") # Access trial num from tuple
    
    # Visualize predictions - Pass the whole tuple
    visualize = args.visualize
    visualize_model_predictions(model_tuple, num_samples=args.num_samples, seed=args.seed, model_rank=args.rank, logger=logger, visualize=visualize)
    
    logger.info(f"Visualization for model rank {args.rank} (Trial {model_tuple[1]}) completed successfully!") 