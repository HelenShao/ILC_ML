import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from unet_overfitting_test import SimpleDataset, generate_map_pair, filter_patch
import architecture
import os
from scipy.stats import pearsonr
from mpl_toolkits.axes_grid1 import ImageGrid, make_axes_locatable
from tqdm import tqdm
import argparse
import torch.nn.functional as F
import sys, os
import pickle

files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import data

plt.rcParams['text.usetex'] = False

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Visualize model predictions')
    parser.add_argument('--model_type', type=str, default='scale_mod',
                      help='Type of model to visualize (scale_mod, simple_scaling, d12_scaling, or d12)')
    parser.add_argument('--train_size', type=int, required=True,
                      help='Training size used for the model')
    parser.add_argument('--num_samples', type=int, default=10,
                      help='Number of samples to visualize')
    return parser.parse_args()

def load_model_and_config(train_size, model_path):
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

def denormalize(x, mean, std):
    """Denormalize data using mean and standard deviation"""
    return x * (std + 1e-8) + mean

def calculate_metrics(model, dataloader, device, input_mean, input_std, target_mean, target_std):
    """Calculate MSE and correlation coefficient with error handling"""
    model.eval()
    all_mse = []
    all_corr = []
    
    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Calculating metrics"):
            x = x.to(device)
            y = y.to(device)
            
            # Get prediction
            pred = model(x)
            
            # Denormalize predictions and targets
            pred_denorm = denormalize(pred.cpu().numpy(), target_mean, target_std)
            target_denorm = denormalize(y.cpu().numpy(), target_mean, target_std)
            
            # Handle NaN and inf values
            pred_denorm = np.nan_to_num(pred_denorm, nan=0.0, posinf=0.0, neginf=0.0)
            target_denorm = np.nan_to_num(target_denorm, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Calculate MSE
            mse = np.mean((pred_denorm - target_denorm) ** 2)
            
            # Calculate correlation coefficient using numpy
            try:
                corr = np.corrcoef(pred_denorm.flatten(), target_denorm.flatten())[0, 1]
            except Exception as e:
                print(f"Error calculating correlation: {e}")
                corr = 0.0
            
            all_mse.append(mse)
            all_corr.append(corr)
    
    return {
        'mse': np.mean(all_mse),
        'correlation': np.mean(all_corr)
    }

def calculate_single_metrics(pred_denorm, target_denorm):
    """Calculate MSE and correlation for a single prediction"""
    # Handle NaN and inf values
    pred_denorm = np.nan_to_num(pred_denorm, nan=0.0, posinf=0.0, neginf=0.0)
    target_denorm = np.nan_to_num(target_denorm, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Calculate MSE
    mse = np.mean((pred_denorm - target_denorm) ** 2)
    
    # Calculate correlation coefficient using numpy
    try:
        corr = np.corrcoef(pred_denorm.flatten(), target_denorm.flatten())[0, 1]
    except Exception as e:
        print(f"Error calculating correlation: {e}")
        corr = 0.0
    
    return mse, corr

def compute_saliency_map(model, x, device):
    """Compute saliency map using gradient-based attribution"""
    model.eval()
    
    # Create a new tensor that requires gradients
    x_grad = x.clone().detach().requires_grad_(True)
    
    # Forward pass
    pred = model(x_grad)
    
    # Compute gradients with respect to input
    pred_mean = pred.mean()
    pred_mean.backward()
    
    # Get gradients and compute saliency map
    saliency = x_grad.grad.abs().cpu().numpy()[0, 0]  # Remove batch and channel dimensions
    
    # Normalize saliency map
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    
    return saliency

def visualize_predictions(model, dataloader, device, output_dir, split, input_mean, input_std, target_mean, target_std):
    """Visualize model predictions with error handling and saliency maps"""
    model.eval()
    
    for i, (x, y) in enumerate(tqdm(dataloader, desc="Processing patches")):
        x = x.to(device)
        y = y.to(device)
        
        try:
            # First compute prediction without gradients
            with torch.no_grad():
                pred = model(x)
            
            # Now compute saliency map with gradients enabled
            x.requires_grad_(True)
            pred_grad = model(x)
            pred_grad.mean().backward()
            saliency = x.grad.abs().cpu().numpy()[0, 0]
            
            # Normalize saliency map
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
            
            # Denormalize data for visualization
            input_denorm = denormalize(x[0, 0].detach().cpu().numpy(), input_mean, input_std)
            pred_denorm = denormalize(pred[0, 0].cpu().numpy(), target_mean, target_std)
            target_denorm = denormalize(y[0, 0].cpu().numpy(), target_mean, target_std)
            
            # Calculate metrics for this prediction
            mse, corr = calculate_single_metrics(pred_denorm, target_denorm)
            
            # Create figure with fixed grid
            fig = plt.figure(figsize=(20, 5))
            gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.4)
            
            # Plot input
            ax0 = fig.add_subplot(gs[0])
            im0 = ax0.imshow(input_denorm, cmap='RdYlBu', aspect='equal')
            ax0.set_title('Input')
            ax0.set_xticks([])
            ax0.set_yticks([])
            divider0 = make_axes_locatable(ax0)
            cax0 = divider0.append_axes("left", size="5%", pad=0.2)
            cbar0 = plt.colorbar(im0, cax=cax0)
            cbar0.ax.yaxis.set_ticks_position('left')
            
            # Plot input with saliency overlay
            ax1 = fig.add_subplot(gs[1])
            im1 = ax1.imshow(input_denorm, cmap='RdYlBu', aspect='equal')
            im1_sal = ax1.imshow(saliency, cmap='hot', alpha=0.5, aspect='equal')
            ax1.set_title('Input with Saliency Overlay')
            ax1.set_xticks([])
            ax1.set_yticks([])
            divider1 = make_axes_locatable(ax1)
            cax1 = divider1.append_axes("right", size="5%", pad=0.2)
            cbar1 = plt.colorbar(im1, cax=cax1)
            
            # Plot prediction
            ax2 = fig.add_subplot(gs[2])
            im2 = ax2.imshow(pred_denorm, cmap='RdYlBu', aspect='equal')
            ax2.set_title(f'Prediction\nMSE: {mse:.6f}\nCorr: {corr:.6f}')
            ax2.set_xticks([])
            ax2.set_yticks([])
            divider2 = make_axes_locatable(ax2)
            cax2 = divider2.append_axes("right", size="5%", pad=0.2)
            cbar2 = plt.colorbar(im2, cax=cax2)
            
            # Plot target
            ax3 = fig.add_subplot(gs[3])
            im3 = ax3.imshow(target_denorm, cmap='RdYlBu', aspect='equal')
            ax3.set_title('Target')
            ax3.set_xticks([])
            ax3.set_yticks([])
            divider3 = make_axes_locatable(ax3)
            cax3 = divider3.append_axes("right", size="5%", pad=0.2)
            cbar3 = plt.colorbar(im3, cax=cax3)
            
            # Set the same extent for all plots
            extent = [0, input_denorm.shape[1], 0, input_denorm.shape[0]]
            for ax in [ax0, ax1, ax2, ax3]:
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{split}_prediction_{i}.png'), bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    # Calculate metrics for the entire dataset
    metrics = calculate_metrics(model, dataloader, device, input_mean, input_std, target_mean, target_std)
    
    # Print metrics
    print(f"\nMetrics for {split} set:")
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"Correlation: {metrics['correlation']:.6f}")
    
    return metrics['mse'], metrics['correlation']

def main(normalize=False, variant=""):
    # Parse command line arguments
    args = parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model and config
    train_size = args.train_size
    model_type = args.model_type
    experiment_dir = f"experiment_{train_size}"
    model_path = os.path.join(experiment_dir, f'results_{model_type}{variant}/best_model_{train_size}.pt')
    
    # Load dataset based on model type
    image_dict = None
    if model_type in ["d12_scaling", "d12"]:
        try:
            # Print more information for debugging
            dataset_path = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12/X_Y_dataset_nside_2048_1freq_220.0_fg_ell200.pkl"
            print(f"Loading dataset from: {dataset_path}")
            print(f"File exists: {os.path.exists(dataset_path)}")
            
            # Load the dataset
            XY_dataset = pickle.load(open(dataset_path, "rb"))
            freq_names = ['220.0 GHz']
            image_dict = data.organize_data_4(freq_names, XY_dataset, train_ratio=0.8)
            
            # Print dataset structure for debugging
            print("Dataset loaded successfully.")
            print(f"image_dict keys: {list(image_dict.keys())}")
            for split in image_dict.keys():
                print(f"{split} data shape - input: {image_dict[split]['input'].shape}, target: {image_dict[split]['target'].shape}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            raise
    
    # Load model and config
    print(f"Loading model from: {model_path}")
    print(f"File exists: {os.path.exists(model_path)}")
    checkpoint = torch.load(model_path)
    config = checkpoint['config']
    print(f"Model config: {config}")
    
    # Load normalization statistics from the specified directory
    if normalize:
        stats_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model"
        stats_file = os.path.join(stats_dir, f"stats_{model_type}.npz")
        if os.path.exists(stats_file):
            print(f"Loading normalization statistics from {stats_file}")
            stats = np.load(stats_file)
            input_mean = stats['input_mean']
            input_std = stats['input_std']
            target_mean = stats['target_mean']
            target_std = stats['target_std']
        else:
            raise FileNotFoundError(f"Statistics file not found: {stats_file}")
    else:
        input_mean = 0
        input_std = 1
        target_mean = 0
        target_std = 1
    
    # Create model
    model = architecture.UNET(
        config["in_channels"],
        config["out_channels"],
        config["feature_dims"],
        config["negative_slope"],
    ).to(device)
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Override toy_model in config if necessary
    # This ensures we use the model type from the command line
    if model_type != config["toy_model"]:
        print(f"Warning: Model was trained with toy_model={config['toy_model']} but we're using {model_type}")
        # Keep the config for history but use the specified model type for visualization
    
    # Create datasets
    try:
        print("Creating datasets...")
        print(f"Using toy_model: {model_type}")
        
        train_dataset = SimpleDataset(
            num_samples=None,
            toy_model=model_type,  # Use the specified model type
            normalize=config["normalize"],
            input_mean=input_mean,
            input_std=input_std,
            target_mean=target_mean,
            target_std=target_std,
            seeds=None,
            dataset_type="train",
            image_dict=image_dict
        )
        val_dataset = SimpleDataset(
            num_samples=None,
            toy_model=model_type,  # Use the specified model type
            normalize=config["normalize"],
            input_mean=input_mean,
            input_std=input_std,
            target_mean=target_mean,
            target_std=target_std,
            seeds=None,
            dataset_type="valid",
            image_dict=image_dict
        )
        test_dataset = SimpleDataset(
            num_samples=None,
            toy_model=model_type,  # Use the specified model type
            normalize=config["normalize"],
            input_mean=input_mean,
            input_std=input_std,
            target_mean=target_mean,
            target_std=target_std,
            seeds=None,
            dataset_type="test",
            image_dict=image_dict
        )
        
        print(f"Dataset lengths - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    except Exception as e:
        print(f"Error creating datasets: {e}")
        raise
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # Create visualization directory
    vis_dir = os.path.join(experiment_dir, f'results_{model_type}{variant}/visualizations_{train_size}')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions for each dataset
    print("\nVisualizing training set predictions...")
    visualize_predictions(model, train_loader, device, vis_dir, 'train', 
                         input_mean, input_std, target_mean, target_std)
    
    print("\nVisualizing validation set predictions...")
    visualize_predictions(model, val_loader, device, vis_dir, 'val',
                         input_mean, input_std, target_mean, target_std)
    
    print("\nVisualizing test set predictions...")
    visualize_predictions(model, test_loader, device, vis_dir, 'test',
                         input_mean, input_std, target_mean, target_std)
    
    print(f"\nVisualizations saved to {vis_dir}")
    
    # Calculate and save metrics
    metrics = {
        'train': calculate_metrics(model, train_loader, device, input_mean, input_std, target_mean, target_std),
        'val': calculate_metrics(model, val_loader, device, input_mean, input_std, target_mean, target_std),
        'test': calculate_metrics(model, test_loader, device, input_mean, input_std, target_mean, target_std)
    }
    
    # Save metrics to file
    metrics_file = os.path.join(experiment_dir, f'results_{model_type}{variant}/metrics_{train_size}.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Metrics for {model_type} model (train_size={train_size})\n")
        f.write("="*50 + "\n\n")
        f.write("Normalization Statistics:\n")
        f.write(f"Input - Mean: {input_mean:.6f}, Std: {input_std:.6f}\n")
        f.write(f"Target - Mean: {target_mean:.6f}, Std: {target_std:.6f}\n\n")
        for split in ['train', 'val', 'test']:
            f.write(f"{split.upper()} SET METRICS:\n")
            f.write(f"MSE: {metrics[split]['mse']:.6f}\n")
            f.write(f"Correlation: {metrics[split]['correlation']:.6f}\n\n")
    
    print(f"\nMetrics saved to {metrics_file}")
    
    # Print summary
    print("\nResults Summary:")
    print("="*50)
    print("\nNormalization Statistics:")
    print(f"Input - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
    print(f"Target - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    print("\nMetrics:")
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} SET:")
        print(f"MSE: {metrics[split]['mse']:.6f}")
        print(f"Correlation: {metrics[split]['correlation']:.6f}")

if __name__ == "__main__":
    variant = "_128_aug"
    main(normalize=False, variant=variant) 