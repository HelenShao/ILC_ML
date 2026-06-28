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

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data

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

def calculate_metrics(model, dataloader, device):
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
    
    return {
        'mse': np.mean(all_mse),
        'correlation': np.mean(all_corr)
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

def visualize_predictions(model, dataloader, device, output_dir, split, num_samples=None, visualize_all=False):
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
            
            # Get data for visualization
            input_data = x[0, 0].detach().cpu().numpy()
            pred_data = pred[0, 0].cpu().numpy()
            target_data = y[0, 0].cpu().numpy()
            
            # Calculate metrics for this prediction
            mse, corr = calculate_single_metrics(pred_data, target_data)
            
            # Create figure with fixed grid
            fig = plt.figure(figsize=(20, 5))
            gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.4)
            
            # Plot input
            ax0 = fig.add_subplot(gs[0])
            im0 = ax0.imshow(input_data, cmap='RdYlBu', aspect='equal')
            ax0.set_title('Input (Small-scale)')
            ax0.set_xticks([])
            ax0.set_yticks([])
            divider0 = make_axes_locatable(ax0)
            cax0 = divider0.append_axes("left", size="5%", pad=0.2)
            cbar0 = plt.colorbar(im0, cax=cax0)
            cbar0.ax.yaxis.set_ticks_position('left')
            
            # Plot input with saliency overlay
            ax1 = fig.add_subplot(gs[1])
            im1 = ax1.imshow(input_data, cmap='RdYlBu', aspect='equal')
            im1_sal = ax1.imshow(saliency, cmap='hot', alpha=0.5, aspect='equal')
            ax1.set_title('Input with Saliency Overlay')
            ax1.set_xticks([])
            ax1.set_yticks([])
            divider1 = make_axes_locatable(ax1)
            cax1 = divider1.append_axes("right", size="5%", pad=0.2)
            cbar1 = plt.colorbar(im1, cax=cax1)
            
            # Plot prediction
            ax2 = fig.add_subplot(gs[2])
            im2 = ax2.imshow(pred_data, cmap='RdYlBu', aspect='equal')
            ax2.set_title(f'Prediction (Large-scale)\nMSE: {mse:.6f}\nCorr: {corr:.6f}')
            ax2.set_xticks([])
            ax2.set_yticks([])
            divider2 = make_axes_locatable(ax2)
            cax2 = divider2.append_axes("right", size="5%", pad=0.2)
            cbar2 = plt.colorbar(im2, cax=cax2)
            
            # Plot target
            ax3 = fig.add_subplot(gs[3])
            im3 = ax3.imshow(target_data, cmap='RdYlBu', aspect='equal')
            ax3.set_title('Target (Large-scale)')
            ax3.set_xticks([])
            ax3.set_yticks([])
            divider3 = make_axes_locatable(ax3)
            cax3 = divider3.append_axes("right", size="5%", pad=0.2)
            cbar3 = plt.colorbar(im3, cax=cax3)
            
            # Set the same extent for all plots
            extent = [0, input_data.shape[1], 0, input_data.shape[0]]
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
    metrics = calculate_metrics(model, dataloader, device)
    
    # Print metrics
    print(f"\nMetrics for {split} set:")
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"Correlation: {metrics['correlation']:.6f}")
    
    return metrics['mse'], metrics['correlation']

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
    input_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_small.npy"
    target_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/calibrated_all_patches_large.npy"
    
    print(f"Loading DustFilaments data...")
    print(f"Input file: {input_file}")
    print(f"Target file: {target_file}")
    
    # Load the data
    input_patches = np.load(input_file)
    target_patches = np.load(target_file)
    
    print(f"Original input patches shape: {input_patches.shape}")
    print(f"Original target patches shape: {target_patches.shape}")
    
    # Use only the first 126720 patches
    input_patches = input_patches[:126720]
    target_patches = target_patches[:126720]
    
    print(f"Using first 126720 patches:")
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
        model_path = os.path.join(experiment_dir, "results_DustFilaments/best_model_126720_6400.pt")
    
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
    
    # Create visualization directory
    experiment_dir = "experiment_full_dataset_100_sims"
    vis_dir = os.path.join(experiment_dir, 'results_DustFilaments/visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions for each dataset
    print("\nVisualizing training set predictions...")
    visualize_predictions(model, train_loader, device, vis_dir, 'train', num_samples=args.num_samples, visualize_all=args.visualize_all)
    
    print("\nVisualizing validation set predictions...")
    visualize_predictions(model, val_loader, device, vis_dir, 'val', num_samples=args.num_samples, visualize_all=args.visualize_all)
    
    print("\nVisualizing test set predictions...")
    visualize_predictions(model, test_loader, device, vis_dir, 'test', num_samples=args.num_samples, visualize_all=args.visualize_all)
    
    print(f"\nVisualizations saved to {vis_dir}")
    
    # Calculate and save metrics
    metrics = {
        'train': calculate_metrics(model, train_loader, device),
        'val': calculate_metrics(model, val_loader, device),
        'test': calculate_metrics(model, test_loader, device)
    }
    
    # Save metrics to file
    metrics_file = os.path.join(experiment_dir, 'results_DustFilaments/metrics_100.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Metrics for DustFilaments model (using first 126720 patches)\n")
        f.write("="*60 + "\n\n")
        f.write("Model Configuration:\n")
        f.write(f"Normalization: {config.get('normalize', False)}\n")
        f.write(f"In channels: {config['in_channels']}\n")
        f.write(f"Out channels: {config['out_channels']}\n")
        f.write(f"Feature dims: {config['feature_dims']}\n")
        f.write(f"Negative slope: {config['negative_slope']}\n\n")
        f.write(f"Data Configuration:\n")
        f.write(f"Using first 126720 patches from full dataset\n")
        f.write(f"Subsample size per dataset: {args.subsample_size}\n")
        f.write(f"Total samples used for metrics: {args.subsample_size * 3}\n\n")
        
        for split in ['train', 'val', 'test']:
            f.write(f"{split.upper()} SET METRICS (based on {args.subsample_size} samples):\n")
            f.write(f"MSE: {metrics[split]['mse']:.6f}\n")
            f.write(f"Correlation: {metrics[split]['correlation']:.6f}\n\n")
    
    print(f"\nMetrics saved to {metrics_file}")
    
    # Print summary
    print("\nResults Summary:")
    print("="*50)
    print("\nModel Configuration:")
    print(f"Normalization: {config.get('normalize', False)}")
    print(f"In channels: {config['in_channels']}")
    print(f"Out channels: {config['out_channels']}")
    print(f"Feature dims: {config['feature_dims']}")
    print(f"Negative slope: {config['negative_slope']}")
    print(f"\nData Configuration:")
    print(f"Using first 126720 patches from full dataset")
    print(f"Subsample size per dataset: {args.subsample_size}")
    print(f"Total samples used for metrics: {args.subsample_size * 3}")
    print("\nMetrics (based on subsampled datasets):")
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} SET:")
        print(f"MSE: {metrics[split]['mse']:.6f}")
        print(f"Correlation: {metrics[split]['correlation']:.6f}")

if __name__ == "__main__":
    main() 