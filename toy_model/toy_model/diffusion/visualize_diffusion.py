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
from diffusers import DDPMScheduler
from accelerate import Accelerator

plt.rcParams['text.usetex'] = False

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Visualize Diffusion model predictions')
    parser.add_argument('train_size', type=int,
                      help='Training size used for the model')
    parser.add_argument('--num_samples', type=int, default=50,
                      help='Number of samples to visualize')
    parser.add_argument('--model_path', type=str, default=None,
                      help='Path to the trained model checkpoint')
    parser.add_argument('--subsample_size', type=int, default=2000,
                      help='Number of samples to subsample from each dataset for metrics and visualization')
    parser.add_argument('--visualize_all', action='store_true',
                      help='Visualize all samples instead of just the first num_samples')
    parser.add_argument('--num_inference_steps', type=int, default=1000,
                      help='Number of denoising steps for inference')
    parser.add_argument('--no_saliency', action='store_true',
                      help='Disable saliency map calculation to avoid gradient issues')
    return parser.parse_args()

def load_model_and_config(model_path):
    """Load diffusion model and configuration from checkpoint"""
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        config = checkpoint['config']
        
        # Initialize model with saved configuration
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Import the model class from the training script
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from diffusion_overfitting_test import ClassConditionedUnet
        
        model = ClassConditionedUnet(
            num_cond=1, 
            sample_size=256,  # Keep 256x256 patches for now
            target_mean=0.0 if config.get("normalize", True) else None
        ).to(device)
        
        # Load saved weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, config
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def verify_conditioning_architecture(model):
    """Verify that the model has proper cross-attention layers for conditioning"""
    print("\n" + "="*60)
    print("CONDITIONING ARCHITECTURE VERIFICATION")
    print("="*60)
    
    # Check if model has cross-attention layers
    cross_attention_layers = []
    for name, module in model.model.named_modules():
        if 'attn2' in name or 'cross_attn' in name:
            cross_attention_layers.append(name)
            print(f"✓ Found cross-attention layer: {name}")
    
    if not cross_attention_layers:
        print("❌ WARNING: No cross-attention layers found!")
        print("   This means conditioning may not be working properly.")
        return False
    else:
        print(f"✓ Found {len(cross_attention_layers)} cross-attention layers")
    
    # Check condition projection layer
    if hasattr(model, 'condition_projection'):
        print(f"✓ Condition projection layer: {model.condition_projection}")
        print(f"  Input dim: 1")
        print(f"  Output dim: {model.condition_projection.out_features}")
    else:
        print("❌ WARNING: No condition projection layer found!")
        return False
    
    # Check UNet configuration
    print(f"\nUNet Configuration:")
    print(f"  Sample size: {model.model.config.sample_size}")
    print(f"  In channels: {model.model.config.in_channels}")
    print(f"  Out channels: {model.model.config.out_channels}")
    print(f"  Cross attention dim: {model.model.config.cross_attention_dim}")
    
    return True

def verify_conditioning_flow(model, device):
    """Verify that the conditioning flow works correctly"""
    print("\n" + "="*60)
    print("CONDITIONING FLOW VERIFICATION")
    print("="*60)
    
    # Create test data
    batch_size = 2
    x = torch.randn(batch_size, 1, 256, 256, device=device)  # Noisy target
    condition = torch.randn(batch_size, 1, 256, 256, device=device)  # Input condition
    t = torch.tensor([500, 300], device=device)  # Timesteps
    
    print(f"Test data shapes:")
    print(f"  x (noisy target): {x.shape}")
    print(f"  condition (input): {condition.shape}")
    print(f"  timestep: {t.shape}")
    
    # Test condition projection
    print(f"\nTesting condition projection...")
    condition_flat = condition.reshape(condition.shape[0], -1)  # (bs, 256*256)
    condition_flat = condition_flat.unsqueeze(-1)  # (bs, 256*256, 1)
    print(f"  condition flattened: {condition_flat.shape}")
    
    condition_proj = model.condition_projection(condition_flat)  # (bs, 128*128, cross_attention_dim)
    print(f"  condition projected: {condition_proj.shape}")
    
    # Test forward pass
    print(f"\nTesting forward pass...")
    try:
        with torch.no_grad():
            output = model(x, t, condition)
        print(f"  ✓ Forward pass successful")
        print(f"  output shape: {output.shape}")
        print(f"  output stats - Mean: {output.mean().item():.6f}, Std: {output.std().item():.6f}")
        
        # Check if output is reasonable (should be noise prediction)
        if output.shape == x.shape:
            print(f"  ✓ Output shape matches input shape")
        else:
            print(f"  ❌ Output shape mismatch: expected {x.shape}, got {output.shape}")
            
    except Exception as e:
        print(f"  ❌ Forward pass failed: {e}")
        return False
    
    # Test with different timesteps
    print(f"\nTesting with different timesteps...")
    timesteps_to_test = [0, 500, 999]
    for timestep in timesteps_to_test:
        t_test = torch.full((batch_size,), timestep, device=device)
        try:
            with torch.no_grad():
                output_test = model(x, t_test, condition)
            print(f"  ✓ Timestep {timestep}: output shape {output_test.shape}")
        except Exception as e:
            print(f"  ❌ Timestep {timestep} failed: {e}")
    
    return True

def verify_denoising_process(model, noise_scheduler, device):
    """Verify that the denoising process works correctly"""
    print("\n" + "="*60)
    print("DENOISING PROCESS VERIFICATION")
    print("="*60)
    
    # Create test data
    batch_size = 1
    x = torch.randn(batch_size, 1, 256, 256, device=device)  # Input condition
    y = torch.randn(batch_size, 1, 256, 256, device=device)  # Target
    
    print(f"Test data:")
    print(f"  Input condition: {x.shape}")
    print(f"  Target: {y.shape}")
    
    # Test denoising
    print(f"\nTesting denoising process...")
    try:
        # Start with pure noise
        noisy = torch.randn_like(y, device=device)
        print(f"  Initial noisy shape: {noisy.shape}")
        print(f"  Initial noisy stats - Mean: {noisy.mean().item():.6f}, Std: {noisy.std().item():.6f}")
        
        # Set timesteps
        num_steps = 10
        noise_scheduler.set_timesteps(num_steps)
        timesteps = noise_scheduler.timesteps
        print(f"  Using {num_steps} denoising steps")
        print(f"  Timesteps: {timesteps.tolist()}")
        
        # Denoising loop
        with torch.no_grad():
            for i, t in enumerate(timesteps):
                timestep = torch.full((batch_size,), t, device=device, dtype=torch.long)
                
                # Predict noise
                noise_pred = model(noisy, timestep, x)
                
                # Denoise step
                noisy = noise_scheduler.step(noise_pred, t, noisy).prev_sample
                
                if i % 3 == 0:  # Print every 3rd step
                    print(f"    Step {i+1}/{num_steps} (t={t}): noise_pred_mean={noise_pred.mean().item():.6f}, noisy_mean={noisy.mean().item():.6f}")
        
        print(f"  ✓ Denoising completed successfully")
        print(f"  Final output shape: {noisy.shape}")
        print(f"  Final output stats - Mean: {noisy.mean().item():.6f}, Std: {noisy.std().item():.6f}")
        
    except Exception as e:
        print(f"  ❌ Denoising failed: {e}")
        return False
    
    return True

def comprehensive_verification(model, noise_scheduler, device):
    """Run comprehensive verification of the diffusion model"""
    print("\n" + "="*80)
    print("COMPREHENSIVE DIFFUSION MODEL VERIFICATION")
    print("="*80)
    
    # Step 1: Verify architecture
    arch_ok = verify_conditioning_architecture(model)
    
    # Step 2: Verify conditioning flow
    flow_ok = verify_conditioning_flow(model, device)
    
    # Step 3: Verify denoising process
    denoise_ok = verify_denoising_process(model, noise_scheduler, device)
    
    # Summary
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    print(f"Architecture verification: {'✓ PASS' if arch_ok else '❌ FAIL'}")
    print(f"Conditioning flow verification: {'✓ PASS' if flow_ok else '❌ FAIL'}")
    print(f"Denoising process verification: {'✓ PASS' if denoise_ok else '❌ FAIL'}")
    
    overall_success = arch_ok and flow_ok and denoise_ok
    if overall_success:
        print("\n🎉 ALL VERIFICATIONS PASSED! The diffusion model appears to be working correctly.")
    else:
        print("\n⚠️  SOME VERIFICATIONS FAILED! Please check the issues above.")
    
    return overall_success

def create_noise_scheduler():
    """Create the same noise scheduler used during training"""
    return DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",
        beta_start=0.0001,
        beta_end=0.02,
        thresholding=False,
        dynamic_thresholding_ratio=0.995,
        prediction_type="epsilon",
        variance_type="fixed_small",
        clip_sample=False,
    )

def denoise_sample(model, noise_scheduler, x, num_inference_steps=1000, device='cuda'):
    """
    Denoise a sample using the diffusion model
    
    Args:
        model: The trained diffusion model
        noise_scheduler: The noise scheduler
        x: Input condition (small-scale map)
        num_inference_steps: Number of denoising steps
        device: Device to run inference on
    
    Returns:
        denoised: The denoised prediction (large-scale map)
    """
    model.eval()
    
    # Start with pure noise
    noisy = torch.randn_like(x, device=device)
    
    # Set the number of inference steps
    noise_scheduler.set_timesteps(num_inference_steps)
    timesteps = noise_scheduler.timesteps
    
    # Denoising loop
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            # Prepare timestep
            timestep = torch.full((x.shape[0],), t, device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = model(noisy, timestep, x)
            
            # Denoise step
            noisy = noise_scheduler.step(noise_pred, t, noisy).prev_sample
    
    return noisy

def calculate_metrics(model, noise_scheduler, dataloader, device, num_inference_steps=1000):
    """Calculate MSE and correlation coefficient for diffusion model predictions"""
    model.eval()
    all_mse = []
    all_corr = []
    
    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Calculating metrics"):
            x = x.to(device)
            y = y.to(device)
            
            # Get prediction through denoising
            pred = denoise_sample(model, noise_scheduler, x, num_inference_steps, device)
            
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

def visualize_predictions(model, noise_scheduler, dataloader, device, output_dir, split, 
                         num_samples=None, visualize_all=False, num_inference_steps=50, no_saliency=False):
    """Visualize diffusion model predictions with error handling and saliency maps"""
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
            # Get prediction through denoising
            pred = denoise_sample(model, noise_scheduler, x, num_inference_steps, device)
            
            # Calculate saliency map using a simpler approach
            # Since diffusion models have complex gradient flow, we'll use input magnitude as saliency
            if no_saliency:
                saliency = np.zeros_like(x[0, 0].cpu().numpy())
            else:
                saliency = torch.abs(x[0, 0]).cpu().numpy()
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
    metrics = calculate_metrics(model, noise_scheduler, dataloader, device, num_inference_steps)
    
    # Print metrics
    print(f"\nMetrics for {split} set:")
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"Correlation: {metrics['correlation']:.6f}")
    
    return metrics['mse'], metrics['correlation']

def create_diffusion_datasets(train_size, config, subsample_size):
    """Create datasets for diffusion model visualization"""
    # Import necessary functions from the training script
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from diffusion_overfitting_test import SimpleDataset, get_global_statistics
    
    # Get global statistics if normalization is enabled
    input_mean = None
    input_std = None
    target_mean = None
    target_std = None
    if config.get("normalize", True):
        print("\nLoading normalization statistics...")
        input_mean, input_std, target_mean, target_std = get_global_statistics(config)
        print(f"Input normalization - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
        print(f"Target normalization - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    
    # Load seeds
    seeds_file = f'seeds_{train_size}.npz'
    if os.path.exists(seeds_file):
        print(f"Loading existing seeds from {seeds_file}")
        seeds_data = np.load(seeds_file)
        train_seeds = seeds_data['train_seeds']
        val_seeds = seeds_data['val_seeds']
    else:
        print(f"Warning: Seeds file {seeds_file} not found. Generating new seeds...")
        train_seeds = [np.random.randint(0, 1000000) for _ in range(train_size)]
        val_seeds = [np.random.randint(0, 1000000) for _ in range(train_size // 5)]
    
    # Create full datasets
    train_dataset = SimpleDataset(
        num_samples=train_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        seeds=train_seeds
    )
    
    val_size = train_size // 5
    val_dataset = SimpleDataset(
        num_samples=val_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        seeds=val_seeds
    )
    
    # Create test dataset (use same size as validation)
    test_seeds = [np.random.randint(0, 1000000) for _ in range(val_size)]
    test_dataset = SimpleDataset(
        num_samples=val_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        seeds=test_seeds
    )
    
    print(f"Dataset lengths - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create subsampled datasets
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
    
    print(f"Creating subsampled datasets with {subsample_size} samples each...")
    train_subsampled = SubsampledDataset(train_dataset, subsample_size, random_seed=42)
    val_subsampled = SubsampledDataset(val_dataset, subsample_size, random_seed=43)
    test_subsampled = SubsampledDataset(test_dataset, subsample_size, random_seed=44)
    
    print(f"Subsampled dataset lengths - Train: {len(train_subsampled)}, Val: {len(val_subsampled)}, Test: {len(test_subsampled)}")
    
    return train_subsampled, val_subsampled, test_subsampled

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
    
    # Determine model path
    if args.model_path:
        model_path = args.model_path
    else:
        # Default model path based on experiment structure
        experiment_dir = f"experiment_{args.train_size}"
        model_path = os.path.join(experiment_dir, f"results_scale_mod_diffusion/best_model_{args.train_size}.pt")
    
    print(f"Loading model from: {model_path}")
    print(f"File exists: {os.path.exists(model_path)}")
    
    # Load model and config
    model, config = load_model_and_config(model_path)
    print(f"Model config: {config}")
    
    # Create noise scheduler
    noise_scheduler = create_noise_scheduler()
    
    # Run comprehensive verification
    print("Running comprehensive verification...")
    verification_success = comprehensive_verification(model, noise_scheduler, device)
    
    if not verification_success:
        print("\n⚠️  VERIFICATION FAILED! Please check the issues above before proceeding.")
        print("You may want to fix the model architecture or training before visualization.")
        response = input("Do you want to continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            return
    
    # Create datasets
    print("Creating datasets...")
    train_dataset, val_dataset, test_dataset = create_diffusion_datasets(
        args.train_size, config, args.subsample_size
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # Create visualization directory
    experiment_dir = f"experiment_{args.train_size}"
    vis_dir = os.path.join(experiment_dir, f'results_scale_mod_diffusion/visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize predictions for each dataset
    print("\nVisualizing training set predictions...")
    visualize_predictions(model, noise_scheduler, train_loader, device, vis_dir, 'train', 
                         num_samples=args.num_samples, visualize_all=args.visualize_all, 
                         num_inference_steps=args.num_inference_steps, no_saliency=args.no_saliency)
    
    print("\nVisualizing validation set predictions...")
    visualize_predictions(model, noise_scheduler, val_loader, device, vis_dir, 'val', 
                         num_samples=args.num_samples, visualize_all=args.visualize_all, 
                         num_inference_steps=args.num_inference_steps, no_saliency=args.no_saliency)
    
    print("\nVisualizing test set predictions...")
    visualize_predictions(model, noise_scheduler, test_loader, device, vis_dir, 'test', 
                         num_samples=args.num_samples, visualize_all=args.visualize_all, 
                         num_inference_steps=args.num_inference_steps, no_saliency=args.no_saliency)
    
    print(f"\nVisualizations saved to {vis_dir}")
    
    # Calculate and save metrics
    metrics = {
        'train': calculate_metrics(model, noise_scheduler, train_loader, device, args.num_inference_steps),
        'val': calculate_metrics(model, noise_scheduler, val_loader, device, args.num_inference_steps),
        'test': calculate_metrics(model, noise_scheduler, test_loader, device, args.num_inference_steps)
    }
    
    # Save metrics to file
    metrics_file = os.path.join(experiment_dir, f'results_scale_mod_diffusion/metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Metrics for Diffusion model (train_size={args.train_size})\n")
        f.write("="*50 + "\n\n")
        f.write("Model Configuration:\n")
        f.write(f"Toy model: {config.get('toy_model', 'scale_mod')}\n")
        f.write(f"Normalization: {config.get('normalize', True)}\n")
        f.write(f"Inference steps: {args.num_inference_steps}\n\n")
        f.write(f"Subsampling Configuration:\n")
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
    print(f"Toy model: {config.get('toy_model', 'scale_mod')}")
    print(f"Normalization: {config.get('normalize', True)}")
    print(f"Inference steps: {args.num_inference_steps}")
    print(f"\nSubsampling Configuration:")
    print(f"Subsample size per dataset: {args.subsample_size}")
    print(f"Total samples used for metrics: {args.subsample_size * 3}")
    print("\nMetrics (based on subsampled datasets):")
    for split in ['train', 'val', 'test']:
        print(f"\n{split.upper()} SET:")
        print(f"MSE: {metrics[split]['mse']:.6f}")
        print(f"Correlation: {metrics[split]['correlation']:.6f}")

if __name__ == "__main__":
    main() 