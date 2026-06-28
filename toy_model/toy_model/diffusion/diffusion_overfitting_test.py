import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pixell
from pixell import enmap, curvedsky, utils
import math
import healpy as hp
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import get_cosine_schedule_with_warmup
import time
import pickle
import psutil
import os
import sys
from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F
from diffusers import DDPMScheduler, UNet2DConditionModel
from accelerate import Accelerator

plt.rcParams['text.usetex'] = False

def filter_patch(image, ell_cutoff=200, filter_dir="low_ell", pix_size=2.0):
    """
    Remove small-scale structure by filtering out spherical harmonic modes ell > ell_cutoff.
    
    Parameters:
        image (2D array): Input 256x256 pixel patch
        ell_cutoff (int): ell cutoff
        filter_dir (str): "low_ell" or "high_ell" to determine which scales to keep
        pix_size (float): Pixel size in arcminutes
        
    Returns:
        filtered_image (2D array): Filtered image
    """
    N = image.shape[0]  # Assume square patch (256x256)
    ell_scale_factor = 2.0 * np.pi
    
    # 2D Fourier Transform of the image
    image_fft = np.fft.fft2(image)  # Forward FFT
    image_fft_shifted = np.fft.fftshift(image_fft)  # Shift zero frequency to center
    
    # Create a 2D ell coordinate system using NumPy
    ones = np.ones(N)
    inds = (np.arange(N) + 0.5 - N / 2.0) / (N - 1.0)
    kX = np.outer(ones, inds) / (pix_size / 60.0 * np.pi / 180.0)
    kY = np.transpose(kX)

    K = np.sqrt(kX**2.0 + kY**2.0)
    ell_grid = K * ell_scale_factor

    # lower modes are masked out
    if filter_dir in ["high_ell", "small_scale"]:
        filter_mask = (ell_grid > ell_cutoff)

    # higher modes are masked out
    elif filter_dir in ["low_ell", "large_scale"]:
        filter_mask = (ell_grid < ell_cutoff)
    else:
        raise ValueError(f"Invalid filter_dir: {filter_dir}. Must be one of ['low_ell', 'high_ell', 'large_scale', 'small_scale']")

    # Apply filter
    filtered_fft = image_fft_shifted * filter_mask

    # Inverse Fourier Transform
    filtered_fft = np.fft.ifftshift(filtered_fft)  # Shift back
    filtered_image = np.fft.ifft2(filtered_fft).real  # Convert back to real space

    return filtered_image

def generate_map_pair(seed, ell_cutoff, nside, lmax=1000):
    # Define box parameters
    res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
    width_degrees = res_arcmin/60 * 256/2
    pix_size = res_arcmin
    box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
    shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

    # Design power spectrum and draw rand map in patch
    np.random.seed(seed)
    ells = np.arange(lmax)[2:]  # Start from ell=2 to avoid monopole and dipole
    powerspectrum = 1/ells**2
    myrandmap = curvedsky.rand_map(shape, wcs, powerspectrum)

    # Initial filter and modulation
    rand_ss = filter_patch(myrandmap, ell_cutoff, "high_ell", pix_size)
    rand_ls = filter_patch(myrandmap, ell_cutoff, "low_ell", pix_size)
    
    # Normalize large-scale component before modulation
    ls_norm = np.sqrt(np.mean(rand_ls**2))
    if ls_norm == 0:
        raise ValueError("Large-scale component has zero variance")
    mod_ss = (rand_ss * rand_ls) * (1/ls_norm)

    # Combine map
    map_final = mod_ss + rand_ls

    # Final filter (to ensure clean scale cut)
    rand_ss_new = filter_patch(map_final, ell_cutoff, "high_ell", pix_size)
    rand_ls_new = filter_patch(map_final, ell_cutoff, "low_ell", pix_size)
    
    return rand_ss_new, rand_ls_new

def calculate_dataset_statistics(num_samples=1000, ell_cutoff=200, nside=2048, lmax=1000, toy_model="scale_mod"):
    """Calculate global mean and std from a large sample of generated data"""
    print("Calculating dataset statistics...")
    all_input_data = []
    all_target_data = []
    
    # Generate a large sample of data
    for i in tqdm(range(num_samples)):
        small_map, large_map = generate_map_pair(i, ell_cutoff, nside, lmax)
        all_input_data.append(small_map)  # Always store input data
        all_target_data.append(large_map)  # Always store target data
    
    # Calculate statistics for both input and target
    all_input_data = np.array(all_input_data)
    all_target_data = np.array(all_target_data)
    
    input_mean = np.mean(all_input_data)
    input_std = np.std(all_input_data)
    target_mean = np.mean(all_target_data)
    target_std = np.std(all_target_data)
    
    print(f"Input statistics - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
    print(f"Target statistics - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    
    return input_mean, input_std, target_mean, target_std

def get_global_statistics(config):
    """Get global statistics for all experiments"""
    # Define stats file path in the specified directory
    stats_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model"
    os.makedirs(stats_dir, exist_ok=True)
    stats_file = os.path.join(stats_dir, f"stats_{config['toy_model']}.npz")
    
    # Try to load existing statistics
    if os.path.exists(stats_file):
        print(f"Loading existing statistics from {stats_file}")
        stats = np.load(stats_file)
        return (stats['input_mean'], stats['input_std'], 
                stats['target_mean'], stats['target_std'])
    
    # If statistics don't exist, compute them
    print(f"Computing new global statistics...")
    # Use a large number of samples to ensure stable statistics
    num_samples = 10000  # Fixed large number for all experiments
    input_mean, input_std, target_mean, target_std = calculate_dataset_statistics(
        num_samples=num_samples,
        ell_cutoff=config.get("ell_cutoff", 200),
        nside=config.get("nside", 2048),
        lmax=config.get("lmax", 1000),
        toy_model=config["toy_model"]
    )
    
    # Save statistics
    np.savez(stats_file, 
             input_mean=input_mean, 
             input_std=input_std,
             target_mean=target_mean,
             target_std=target_std,
             num_samples=num_samples)
    print(f"Saved statistics to {stats_file}")
    
    return input_mean, input_std, target_mean, target_std

class SimpleDataset(Dataset):
    def __init__(self, 
                 num_samples, 
                 ell_cutoff=200, 
                 nside=2048, 
                 lmax=1000, 
                 normalize=True, 
                 toy_model="scale_mod",
                 input_mean=None,
                 input_std=None,
                 target_mean=None,
                 target_std=None,
                 seeds=None,
                 dataset_type=None,
                 image_dict=None):
        
        self.num_samples = num_samples
        self.ell_cutoff = ell_cutoff
        self.nside = nside
        self.lmax = lmax
        self.normalize = normalize
        self.toy_model = toy_model

        # Only used for d12_scaling
        self.dataset_type = dataset_type 
        self.image_dict = image_dict 
        
        if toy_model not in ["scale_mod", "simple_scaling"]:
            raise ValueError("toy_model must be either 'scale_mod' or 'simple_scaling'")
        
        # Use provided seeds or generate new ones
        self.seeds = seeds if seeds is not None else [np.random.randint(0, 1000000) for _ in range(num_samples)]
        
        # Set global statistics if provided
        self.input_mean = input_mean
        self.input_std = input_std
        self.target_mean = target_mean
        self.target_std = target_std
    
    def __len__(self):
        return self.num_samples
    
    def _normalize(self, x, mean, std):
        """Apply z-score normalization to the input using provided statistics"""
        if mean is not None and std is not None:
            # Use global statistics
            return (x - mean) / (std + 1e-8)
        else:
            # Use per-sample statistics
            mean = x.mean()
            std = x.std()
            if std == 0:
                raise ValueError("Cannot normalize: standard deviation is zero")
            return (x - mean) / (std + 1e-8)
    
    def __getitem__(self, idx):
        

        if self.toy_model == "scale_mod":
            # Set the random seed for pixell
            np.random.seed(self.seeds[idx])
        
            # Generate small scale and large scale maps
            small_map, large_map = generate_map_pair(
                                    self.seeds[idx], 
                                    self.ell_cutoff, 
                                    self.nside,     
                                    self.lmax
                                )
            
            # Convert to torch tensor and add channel dimension
            x = torch.from_numpy(small_map).float()[None]  # [1, H, W]

            # Target is large-scale map
            y = torch.from_numpy(large_map).float()[None]  # [1, H, W]
        
        elif self.toy_model == "simple_scaling":
            # Set the random seed for pixell
            np.random.seed(self.seeds[idx])
        
            # Generate small scale and large scale maps
            small_map, large_map = generate_map_pair(
                                    self.seeds[idx], 
                                    self.ell_cutoff, 
                                    self.nside,     
                                    self.lmax
                                )
            
            # Convert to torch tensor and add channel dimension
            x = torch.from_numpy(small_map).float()[None]  # [1, H, W]

            # Target is just 2 times the input
            y = 2 * x

        elif self.toy_model == "d12_scaling":
            # Input = d12 large-scale patches. Target = 2 times input 
            x = self.image_dict[self.dataset_type]['target']
            y = x*2

        
        # Apply z-score normalization separately to input and target
        if self.normalize:
            # Normalize input
            if self.input_mean is not None and self.input_std is not None:
                x = (x - self.input_mean) / (self.input_std + 1e-8)
            else:
                x = (x - x.mean()) / (x.std() + 1e-8)
            
            # Normalize target
            if self.target_mean is not None and self.target_std is not None:
                y = (y - self.target_mean) / (self.target_std + 1e-8)
            else:
                y = (y - y.mean()) / (y.std() + 1e-8)
        
        # Reset the random seed to avoid affecting other operations
        np.random.seed()
        
        return x, y

# Diffusion model architecture from main.py
class ClassConditionedUnet(nn.Module):
    def __init__(self, num_cond=1, sample_size=256, target_mean=None):
        super().__init__()

        # Self.model is now a conditional UNet
        self.model = UNet2DConditionModel(
            sample_size=sample_size,  # 256x256 patches
            in_channels=1,            # Input channels for the noisy image
            out_channels=1,           # Output channels for the predicted noise
            layers_per_block=3,       # 3 layers per UNet block
            block_out_channels=(32, 64, 128, 256, 512, 1024),  # 5 levels with 1024 channels at deepest
            down_block_types=(
                "DownBlock2D",        # First block: no attention
                "DownBlock2D",        # Second block: no attention
                "DownBlock2D",        # Third block: no attention
                "DownBlock2D",        # Fourth block: no attention
                "DownBlock2D",        # Fifth block: no attention
                "DownBlock2D",        # Sixth block: no attention
            ),
            up_block_types=(
                "UpBlock2D",          # First block: no attention
                "UpBlock2D",          # Second block: no attention
                "UpBlock2D",          # Third block: no attention
                "UpBlock2D",          # Fourth block: no attention
                "UpBlock2D",          # Fifth block: no attention
                "UpBlock2D",          # Sixth block: no attention
            ),
            cross_attention_dim=128,  # Increased dimension for cross-attention
        )

        # WEIGHT INITIALIZATION: Special initialization for the last layer
        # This biases the model toward generating outputs with a specific mean value
        if target_mean is not None:
            # Access the last conv layer in the upsampling path
            last_conv = None
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d) and module.out_channels == 1:
                    last_conv = module
                    break
            
            if last_conv is not None:
                # Initialize weights to 0
                nn.init.zeros_(last_conv.weight)
                # Initialize bias to target mean - this directly biases outputs toward this mean value
                nn.init.constant_(last_conv.bias, target_mean)
                print(f"Last layer initialized with bias = {target_mean}")
            else:
                print("Warning: Could not find final convolutional layer for weight initialization")

        # Initialize condition projection layer with increased dimension
        self.condition_projection = nn.Linear(1, self.model.config.cross_attention_dim)

    def forward(self, x, t, condition):
        # Shape of x: (bs, 1, 256, 256)
        # Shape of condition: (bs, 1, 256, 256)
        
        # Process condition for cross-attention
        # First, project condition to cross_attention_dim
        condition = condition.reshape(condition.shape[0], -1)  # (bs, 256*256)
        condition = condition.unsqueeze(-1)  # (bs, 256*256, 1)
        
        # Project to cross_attention_dim using the initialized layer
        condition = self.condition_projection(condition)  # (bs, 256*256, cross_attention_dim)
        
        # Feed this to the UNet alongside the timestep and return the prediction
        return self.model(x, t, encoder_hidden_states=condition).sample

def get_gpu_memory_usage():
    """Get current GPU memory usage in MB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0

def get_system_memory_usage():
    """Get current system memory usage in MB"""
    return psutil.Process().memory_info().rss / 1024**2

def get_latest_checkpoint(output_dir, train_size):
    """Find the checkpoint file in the output directory"""
    checkpoint_path = os.path.join(output_dir, f'checkpoint_{train_size}.pt')
    
    if os.path.exists(checkpoint_path):
        # Verify checkpoint integrity
        try:
            file_size = os.path.getsize(checkpoint_path)
            if file_size == 0:
                print(f"⚠️  Checkpoint file is empty, removing: {checkpoint_path}")
                os.remove(checkpoint_path)
                return None
            
            # Try to load a small part to verify it's not corrupted
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if 'epoch' not in checkpoint:
                print(f"⚠️  Checkpoint file is corrupted (missing epoch), removing: {checkpoint_path}")
                os.remove(checkpoint_path)
                return None
                
            print(f"✅ Checkpoint verified: {checkpoint_path} (epoch {checkpoint['epoch']})")
            return checkpoint_path
            
        except Exception as e:
            print(f"⚠️  Checkpoint file is corrupted, removing: {checkpoint_path}")
            print(f"Error: {e}")
            try:
                os.remove(checkpoint_path)
            except:
                pass
            return None
    else:
        return None

def validate_checkpoint(checkpoint, config, train_size, val_size):
    """Validate that the checkpoint is compatible with current configuration"""
    try:
        # Check if checkpoint has required keys
        required_keys = ['model_state_dict', 'optimizer_state_dict', 'epoch', 'config']
        for key in required_keys:
            if key not in checkpoint:
                print(f"❌ Checkpoint missing required key: {key}")
                return False
        
        # Check if configuration matches
        checkpoint_config = checkpoint.get('config', {})
        current_config = config
        
        # Check critical parameters
        critical_params = ['toy_model', 'normalize', 'learning_rate', 'weight_decay']
        for param in critical_params:
            if param in checkpoint_config and param in current_config:
                if checkpoint_config[param] != current_config[param]:
                    print(f"❌ Configuration mismatch for {param}:")
                    print(f"  Checkpoint: {checkpoint_config[param]}")
                    print(f"  Current: {current_config[param]}")
                    return False
        
        # Check if training size matches (if available in checkpoint)
        if 'train_seeds' in checkpoint:
            checkpoint_train_size = len(checkpoint['train_seeds'])
            if checkpoint_train_size != train_size:
                print(f"❌ Training size mismatch:")
                print(f"  Checkpoint: {checkpoint_train_size}")
                print(f"  Current: {train_size}")
                return False
        
        print("✓ Checkpoint validation passed")
        return True
        
    except Exception as e:
        print(f"❌ Error validating checkpoint: {e}")
        return False

def load_checkpoint(checkpoint_path, model, optimizer, scheduler, device, config, train_size, val_size):
    """Load checkpoint with proper error handling and validation"""
    try:
        print(f"Loading checkpoint from: {checkpoint_path}")
        
        # Check if file exists and has content
        if not os.path.exists(checkpoint_path):
            print(f"❌ Checkpoint file does not exist: {checkpoint_path}")
            return 0, [], [], float('inf')
        
        file_size = os.path.getsize(checkpoint_path)
        if file_size == 0:
            print(f"❌ Checkpoint file is empty: {checkpoint_path}")
            return 0, [], [], float('inf')
        
        print(f"Checkpoint file size: {file_size} bytes")
        
        # Load with weights_only=True for security and better error handling
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except Exception as load_error:
            print(f"❌ Failed to load checkpoint: {load_error}")
            print("Attempting to remove corrupted checkpoint file...")
            try:
                os.remove(checkpoint_path)
                print(f"✅ Removed corrupted checkpoint: {checkpoint_path}")
            except Exception as remove_error:
                print(f"⚠️  Could not remove corrupted file: {remove_error}")
            return 0, [], [], float('inf')
        
        # Validate checkpoint
        if not validate_checkpoint(checkpoint, config, train_size, val_size):
            print("❌ Checkpoint validation failed. Starting training from scratch...")
            return 0, [], [], float('inf')
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ Model state loaded")
        
        # Load optimizer state
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("✓ Optimizer state loaded")
        
        # Load scheduler state if it exists
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print("✓ Scheduler state loaded")
        else:
            print("⚠ Scheduler state not found in checkpoint")
        
        # Extract training state
        start_epoch = checkpoint['epoch']
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        correlation_history = checkpoint.get('correlation_history', [])
        
        print(f"✓ Training state loaded:")
        print(f"  - Starting epoch: {start_epoch}")
        print(f"  - Previous training losses: {len(train_losses)} epochs")
        print(f"  - Previous validation losses: {len(val_losses)} epochs")
        print(f"  - Best validation loss: {best_val_loss:.6f}")
        print(f"  - Previous correlation measurements: {len(correlation_history)}")
        
        return start_epoch, train_losses, val_losses, best_val_loss, correlation_history
        
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        print("Starting training from scratch...")
        return 0, [], [], float('inf'), []



def generate_sample_image(model, noise_scheduler, val_loader, device, output_dir, epoch, train_size):
    """
    Generate a sample image from the diffusion model conditioned on a validation patch.
    """
    model.eval()
    
    # Get one batch from validation set
    try:
        x, y = next(iter(val_loader))
        x, y = x.to(device), y.to(device)
        
        # Use the first sample from the batch
        x_sample = x[0:1]  # Shape: [1, 1, 256, 256]
        y_sample = y[0:1]  # Shape: [1, 1, 256, 256]
        
        # Start with pure noise
        noise = torch.randn_like(y_sample).to(device)
        
        # Sampling loop
        with torch.no_grad():
            with autocast('cuda'):
                # Initialize with random noise
                sample = noise
                
                # Denoising loop
                for i, t in enumerate(noise_scheduler.timesteps):
                    # Create timestep tensor for this step
                    timestep = torch.full((1,), t, dtype=torch.long, device=device)
                    
                    # Get model prediction
                    noise_pred = model(sample, timestep, x_sample)
                    
                    # Update sample with scheduler step
                    sample = noise_scheduler.step(noise_pred, t, sample).prev_sample
        
        # Convert to numpy for plotting
        x_np = x_sample.cpu().numpy()[0, 0]  # Remove batch and channel dims
        y_np = y_sample.cpu().numpy()[0, 0]
        generated_np = sample.cpu().numpy()[0, 0]
        
        # Calculate correlation first before plotting
        try:
            correlation = np.corrcoef(y_np.flatten(), generated_np.flatten())[0, 1]
            if np.isnan(correlation) or np.isinf(correlation):
                print(f"Warning: Invalid correlation value: {correlation}")
                correlation = None
        except Exception as e:
            print(f"Error calculating correlation: {e}")
            correlation = None
        
        # Create the plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Add correlation value to suptitle
        if correlation is not None:
            plt.suptitle(f'Correlation: {correlation:.6f}', y=1.02, fontsize=14)
        
        # Input (small-scale condition)
        im1 = axes[0].imshow(x_np, cmap='viridis', origin='lower')
        axes[0].set_title('Input (Small-scale)')
        axes[0].set_xlabel('Pixel')
        axes[0].set_ylabel('Pixel')
        plt.colorbar(im1, ax=axes[0])
        
        # Target (large-scale)
        im2 = axes[1].imshow(y_np, cmap='viridis', origin='lower')
        axes[1].set_title('Target (Large-scale)')
        axes[1].set_xlabel('Pixel')
        axes[1].set_ylabel('Pixel')
        plt.colorbar(im2, ax=axes[1])
        
        # Generated
        im3 = axes[2].imshow(generated_np, cmap='viridis', origin='lower')
        axes[2].set_title(f'Generated (Epoch {epoch})')
        axes[2].set_xlabel('Pixel')
        axes[2].set_ylabel('Pixel')
        plt.colorbar(im3, ax=axes[2])
        
        plt.tight_layout()
        
        # Save the plot
        sample_path = os.path.join(output_dir, f'sample_epoch_{epoch}_{train_size}.png')
        plt.savefig(sample_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Calculate MSE metric
        mse = np.mean((y_np - generated_np) ** 2)
        
        print(f"Sample generated at epoch {epoch}:")
        print(f"  MSE: {mse:.6f}")
        if correlation is not None:
            print(f"  Correlation: {correlation:.6f}")
        else:
            print(f"  Correlation: Unable to calculate")
        print(f"  Saved to: {sample_path}")
        
        return mse, correlation
        
    except Exception as e:
        print(f"Error generating sample at epoch {epoch}: {e}")
        return None, None

def train_model(train_size, val_size, config, num_epochs=100, batch_size=32, max_grad_norm=1.0):
    """Train the diffusion model with the given configuration"""
    
    # Validate configuration
    required_keys = ['toy_model', 'learning_rate', 'weight_decay', 'normalize']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    
    if config['toy_model'] not in ['scale_mod', 'simple_scaling', 'd12_scaling']:
        raise ValueError(f"Invalid toy_model: {config['toy_model']}")
    
    if config['learning_rate'] <= 0:
        raise ValueError(f"Learning rate must be positive: {config['learning_rate']}")
    
    if config['weight_decay'] < 0:
        raise ValueError(f"Weight decay must be non-negative: {config['weight_decay']}")
    
    # Create output directory for this toy model
    output_dir = f"experiment_{train_size}/"+f"results_{config['toy_model']}_diffusion"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("CHECKPOINT SYSTEM")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir}")
    print(f"Checkpoint file: checkpoint_{train_size}.pt (overwrites each epoch)")
    print(f"Best models: best_model_val_loss_{train_size}.pt, best_model_correlation_{train_size}.pt")
    print(f"Final model: best_model_{train_size}.pt")
    print(f"Loss history: losses_{train_size}.txt")
    print(f"Training summary: training_summary_{train_size}.txt")
    print(f"{'='*60}\n")
    
    # Initialize accelerator
    accelerator = Accelerator(mixed_precision='fp16')
    device = accelerator.device
    
    # Create noise scheduler
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        # beta_schedule="squaredcos_cap_v2",  # Better than linear schedule
        # beta_start=0.0001,  # Start with very small noise
        # beta_end=0.02,      # End with moderate noise - this controls max noise level
        # thresholding=False,  # Disable dynamic thresholding
        # dynamic_thresholding_ratio=0.995,  # Threshold at 99.5th percentile
        # prediction_type="epsilon",  # Predict noise directly
        # variance_type="fixed_small",  # Use fixed small variance for stability
        clip_sample=False,  # Disable clipping to allow full range of values
    )
    
    # Get global statistics if normalization is enabled
    input_mean = None
    input_std = None
    target_mean = None
    target_std = None
    if config.get("normalize", True):
        print("\nComputing/Loading normalization statistics...")
        input_mean, input_std, target_mean, target_std = get_global_statistics(config)
        print(f"Input normalization - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
        print(f"Target normalization - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    else:
        print("\nNormalization is disabled")
    
    # Generate and save seeds for reproducibility
    seeds_file = f'seeds_{train_size}.npz'
    if os.path.exists(seeds_file):
        print(f"Loading existing seeds from {seeds_file}")
        seeds_data = np.load(seeds_file)
        train_seeds = seeds_data['train_seeds']
        val_seeds = seeds_data['val_seeds']
    else:
        print(f"Generating new seeds for training size {train_size}")
        train_seeds = [np.random.randint(0, 1000000) for _ in range(train_size)]
        val_seeds = [np.random.randint(0, 1000000) for _ in range(val_size)]
        np.savez(seeds_file, train_seeds=train_seeds, val_seeds=val_seeds)
        print(f"Saved seeds to {seeds_file}")
    
    # Create datasets with same statistics for both train and validation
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
    val_dataset = SimpleDataset(
        num_samples=val_size,
        toy_model=config["toy_model"],
        normalize=config["normalize"],
        input_mean=input_mean,  # Use same statistics as training
        input_std=input_std,    # Use same statistics as training
        target_mean=target_mean,  # Use same statistics as training
        target_std=target_std,    # Use same statistics as training
        seeds=val_seeds
    )
    
    # Print sample statistics to verify normalization
    if config.get("normalize", True):
        print("\nVerifying normalization on sample data:")
        train_sample = train_dataset[0]
        val_sample = val_dataset[0]
        print("Training sample:")
        print(f"Input - Mean: {train_sample[0].mean():.6f}, Std: {train_sample[0].std():.6f}")
        print(f"Target - Mean: {train_sample[1].mean():.6f}, Std: {train_sample[1].std():.6f}")
        print("Validation sample:")
        print(f"Input - Mean: {val_sample[0].mean():.6f}, Std: {val_sample[0].std():.6f}")
        print(f"Target - Mean: {val_sample[1].mean():.6f}, Std: {val_sample[1].std():.6f}")
    
    # Create data loaders with same batch size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Print dataset sizes and batch counts for debugging
    print(f"\nDataset sizes:")
    print(f"Train dataset size: {len(train_dataset)}, batches: {len(train_loader)}")
    print(f"Val dataset size: {len(val_dataset)}, batches: {len(val_loader)}")
    
    # Initialize model with target mean of 0.0 (regardless of normalization)
    target_mean = 0.0  # Always use 0.0 as target mean
    model = ClassConditionedUnet(target_mean=target_mean)
    print(f"Initialized diffusion model with target mean: {target_mean}")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    
    # Initialize learning rate scheduler
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode='min', factor=0.5, patience=5, verbose=True
    # )

    # Calculate warmup steps (10% of total training steps)
    total_training_steps = len(train_loader) * num_epochs
    warmup_steps = total_training_steps // 10
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps
    )

    # Initialize gradient scaler for mixed precision training
    scaler = GradScaler()
    
    # Prepare model, optimizer, and schedulers with accelerator
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    
    # Initialize training history
    train_losses = []
    val_losses = []
    correlation_history = []  # Track correlation over time
    best_val_loss = float('inf')
    start_epoch = 0
    
    # Check for existing checkpoints
    latest_checkpoint_path = get_latest_checkpoint(output_dir, train_size)
    if latest_checkpoint_path:
        print(f"\nFound existing checkpoint: {os.path.basename(latest_checkpoint_path)}")
        start_epoch, train_losses, val_losses, best_val_loss, correlation_history = load_checkpoint(
            latest_checkpoint_path, 
            accelerator.unwrap_model(model), 
            optimizer, 
            scheduler, 
            device,
            config,
            train_size,
            val_size
        )
    else:
        print("\nNo existing checkpoints found. Starting training from scratch...")
        start_epoch = 0
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')

    # Training loop
    avg_val_loss = None  # Initialize to avoid undefined variable error
    epoch = start_epoch  # Initialize epoch variable
    
    # Check correlation history and print status
    best_correlation = -float('inf')
    if correlation_history:
        best_correlation = max(corr for _, corr in correlation_history)
        print(f"\nBest correlation so far: {best_correlation:.6f}")
        
    # Only stop if correlation target is met
    if best_correlation >= 0.9:
        print(f"\n🎉 Correlation target already met in previous training!")
        print(f"Best correlation: {best_correlation:.6f}")
        if len(val_losses) > 0:
            avg_val_loss = val_losses[-1]
        else:
            avg_val_loss = float('inf')
        return train_losses, val_losses  # Exit training
    else:
        print(f"Starting training from epoch {start_epoch + 1} to {num_epochs}")
        
        epoch = start_epoch
        while True:  # Continue until correlation threshold is met or max epochs reached
            # Training phase
            model.train()
            batch_train_losses = []
            
            for x, y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
                x, y = x.to(device), y.to(device)
                
                # Create random noise
                noise = torch.randn_like(y)
                
                # Create timesteps - sample from full range 0 to 999 (all 1000 timesteps)
                # Add small probability of getting pure noise (timestep 999)
                if np.random.random() < 0.05:  # 5% chance of pure noise
                    timesteps = torch.full((y.shape[0],), 999, dtype=torch.long, device=device)
                else:
                    timesteps = torch.randint(0, 1000, (y.shape[0],)).long().to(device)
                
                noisy_y = noise_scheduler.add_noise(y, noise, timesteps)
                
                optimizer.zero_grad()
                
                # Enable mixed precision training
                with autocast('cuda'):
                    # Get the model prediction (noise prediction)
                    pred = model(noisy_y, timesteps, x)
                    
                    # Calculate the loss (MSE between predicted and actual noise)
                    loss = F.mse_loss(pred, noise)
                
                # Backprop and update the params with mixed precision
                try:
                    accelerator.backward(scaler.scale(loss))
                    
                    # Add gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    
                    scaler.step(optimizer)
                    scaler.update()
                    
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"GPU out of memory at epoch {epoch+1}. Clearing cache and skipping batch.")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
                
                batch_train_losses.append(loss.item())
            
            avg_train_loss = np.mean(batch_train_losses)
            train_losses.append(avg_train_loss)
            
            # Validation phase
            model.eval()
            batch_val_losses = []
            
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    
                    # Create random noise
                    noise = torch.randn_like(y)
                    # Create timesteps - sample from full range 0 to 999 (all 1000 timesteps)
                    timesteps = torch.randint(0, 1000, (y.shape[0],)).long().to(device)
                    noisy_y = noise_scheduler.add_noise(y, noise, timesteps)
                    
                    # Enable mixed precision for validation too
                    with autocast('cuda'):
                        # Get model prediction
                        pred = model(noisy_y, timesteps, x)
                        
                        # Calculate loss
                        val_loss = F.mse_loss(pred, noise)
                    
                    batch_val_losses.append(val_loss.item())
            
            avg_val_loss = np.mean(batch_val_losses)
            val_losses.append(avg_val_loss)
            
            # Print batch statistics for debugging
            if epoch == start_epoch:  # First epoch of this training session
                print("\nFirst epoch batch statistics:")
                print(f"Train - Mean: {avg_train_loss:.6f}, Std: {np.std(batch_train_losses):.6f}")
                print(f"Val - Mean: {avg_val_loss:.6f}, Std: {np.std(batch_val_losses):.6f}")
                print("\nSample validation batch:")
                print(f"Input shape: {x.shape}, Target shape: {y.shape}")
                print(f"Input stats - Mean: {x.mean().item():.6f}, Std: {x.std().item():.6f}")
                print(f"Target stats - Mean: {y.mean().item():.6f}, Std: {y.std().item():.6f}")
                print(f"Prediction stats - Mean: {pred.mean().item():.6f}, Std: {pred.std().item():.6f}")
                print(f"Timestep range: {timesteps.min().item()} to {timesteps.max().item()}")
                print(f"Pure noise samples (t=999): {(timesteps == 999).sum().item()}/{timesteps.shape[0]}")
            
            # Update best validation loss and save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                
                # Save best model based on validation loss
                best_model_path = os.path.join(output_dir, f'best_model_val_loss_{train_size}.pt')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': avg_val_loss,
                    'best_val_loss': best_val_loss,
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'config': config,
                    'train_seeds': train_seeds,
                    'val_seeds': val_seeds
                }, best_model_path)
                print(f"💾 New best model saved! Val loss: {avg_val_loss:.6f} (epoch {epoch + 1})")
            
            # Update learning rate
            scheduler.step()
            
            # Save losses to file with additional metrics
            losses_path = os.path.join(output_dir, f'losses_{train_size}.txt')
            with open(losses_path, 'w') as f:
                f.write("epoch,train_loss,val_loss,min_val_loss,lr,gpu_mem,sys_mem\n")
                for i in range(len(train_losses)):
                    current_lr = optimizer.param_groups[0]['lr'] if i == len(train_losses) - 1 else 0.0
                    gpu_mem = get_gpu_memory_usage()
                    sys_mem = get_system_memory_usage()
                    f.write(f"{i+1},{train_losses[i]:.6f},{val_losses[i]:.6f},{min(val_losses[:i+1]):.6f},{current_lr:.2e},{gpu_mem:.1f},{sys_mem:.1f}\n")
            
            # Save single checkpoint file (overwrites previous one)
            checkpoint_path = os.path.join(output_dir, f'checkpoint_{train_size}.pt')
            checkpoint_data = {
                'epoch': epoch + 1,
                'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'correlation_history': correlation_history,
                'config': config,
                'train_seeds': train_seeds,
                'val_seeds': val_seeds
            }
            
            # Save checkpoint safely
            try:
                torch.save(checkpoint_data, checkpoint_path)
                print(f"💾 Checkpoint saved: epoch {epoch + 1}")
            except Exception as save_error:
                print(f"❌ Failed to save checkpoint: {save_error}")
                print("Continuing training without saving checkpoint...")
            
            # Generate and save sample image every 50 epochs
            # TEMPORARY: Force generation more frequently for monitoring progress
            if (epoch + 1) % 50 == 0 or (epoch >= 435 and epoch % 25 == 0):
                mse, correlation = generate_sample_image(accelerator.unwrap_model(model), noise_scheduler, val_loader, device, output_dir, epoch + 1, train_size)
                
                # Check if correlation threshold is met
                if correlation is not None:
                    correlation_history.append((epoch + 1, correlation))
                    print(f"\n📊 Epoch {epoch + 1} correlation: {correlation:.6f}")
                    
                    # Save correlation history immediately
                    correlation_path = os.path.join(output_dir, f'correlation_history_{train_size}.txt')
                    with open(correlation_path, 'w') as f:
                        f.write("epoch,correlation\n")
                        for e, c in correlation_history:
                            f.write(f"{e},{c:.6f}\n")
                    print(f"Updated correlation history saved to {correlation_path}")
                    
                    # Save best model based on correlation if it's the best so far
                    if len(correlation_history) == 1 or correlation > max(corr for _, corr in correlation_history[:-1]):
                        best_corr_model_path = os.path.join(output_dir, f'best_model_correlation_{train_size}.pt')
                        torch.save({
                            'epoch': epoch + 1,
                            'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'val_loss': avg_val_loss,
                            'best_val_loss': best_val_loss,
                            'correlation': correlation,
                            'train_losses': train_losses,
                            'val_losses': val_losses,
                            'config': config,
                            'train_seeds': train_seeds,
                            'val_seeds': val_seeds
                        }, best_corr_model_path)
                        print(f"💾 New best correlation model saved! Correlation: {correlation:.6f} (epoch {epoch + 1})")
                    
                    if correlation >= 0.9:
                        print(f"🎉 Correlation threshold met! Correlation: {correlation:.6f} >= 0.9")
                        print(f"Training completed at epoch {epoch + 1}")
                        break
                    else:
                        print(f"📈 Continuing training... (target: >= 0.9)")
                        print(f"Next evaluation at epoch {epoch + 51}")
                else:
                    print(f"\n⚠️  Could not compute correlation, continuing training...")

            # Get current learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            # Get memory usage
            gpu_memory = get_gpu_memory_usage()
            sys_memory = get_system_memory_usage()
            
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {avg_train_loss:.6f}, "
                  f"Val Loss: {avg_val_loss:.6f}, "
                  f"Best Val Loss: {best_val_loss:.6f}, "
                  f"LR: {current_lr:.2e}, "
                  f"GPU: {gpu_memory:.1f}MB, "
                  f"Sys: {sys_memory:.1f}MB")
            
            # Clear GPU cache more frequently
            if torch.cuda.is_available() and (epoch + 1) % 5 == 0:
                torch.cuda.empty_cache()
            
            # Increment epoch counter
            epoch += 1
            
            # Safety check: if we've trained for more than 1000 epochs, stop
            if epoch >= 1000:
                print(f"\n⚠️  Reached maximum training epochs (1000). Stopping training.")
                break
    
    # Handle case where no training epochs were run
    if avg_val_loss is None:
        if len(val_losses) > 0:
            avg_val_loss = val_losses[-1]
        else:
            print("Warning: No validation loss available. Using default value.")
            avg_val_loss = float('inf')
    
    # Save final model at the end of training
    final_model_path = os.path.join(output_dir, f'best_model_{train_size}.pt')
    torch.save({
        'epoch': epoch,  # Use actual final epoch number
        'model_state_dict': accelerator.unwrap_model(model).state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_loss': avg_val_loss,
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'config': config,
        'train_seeds': train_seeds,
        'val_seeds': val_seeds
    }, final_model_path)
    print(f"Final model saved to {final_model_path} with validation loss: {avg_val_loss:.6f} (Best: {best_val_loss:.6f})")
    print(f"Training completed after {epoch} epochs")
    
    # Save correlation history
    if correlation_history:
        correlation_path = os.path.join(output_dir, f'correlation_history_{train_size}.txt')
        with open(correlation_path, 'w') as f:
            f.write("epoch,correlation\n")
            for epoch_num, corr in correlation_history:
                f.write(f"{epoch_num},{corr:.6f}\n")
        print(f"Correlation history saved to {correlation_path}")
    
    return train_losses, val_losses

def plot_results(train_sizes, all_train_losses, all_val_losses, output_dir):
    """Plot training and validation losses for different dataset sizes"""
    plt.figure(figsize=(15, 10))
    
    # Plot training and validation losses for each size
    for i, size in enumerate(train_sizes):
        plt.subplot(2, 1, 1)
        plt.plot(all_train_losses[i], label=f'Train (size={size})')
        plt.plot(all_val_losses[i], label=f'Val (size={size})')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Losses')
        plt.legend()
        plt.grid(True)
    
    # Plot final validation loss vs dataset size
    plt.subplot(2, 1, 2)
    final_val_losses = [losses[-1] for losses in all_val_losses]
    plt.plot(train_sizes, final_val_losses, 'o-')
    plt.xlabel('Training Set Size')
    plt.ylabel('Final Validation Loss')
    plt.title('Final Validation Loss vs Dataset Size')
    plt.grid(True)
    plt.xscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'))
    plt.close()

def print_training_summary(train_sizes, all_train_losses, all_val_losses, output_dir):
    """Print a summary of training results for a single training size"""
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    
    # Get the single training size and its losses
    train_size = train_sizes[0]
    train_losses = all_train_losses[0]
    val_losses = all_val_losses[0]
    
    # Find best epoch and loss
    best_epoch = np.argmin(val_losses) + 1  # +1 because epochs are 1-indexed
    best_val_loss = min(val_losses)
    best_train_loss = train_losses[best_epoch - 1]
    overfitting_gap = best_train_loss - best_val_loss
    
    # Print results
    print(f"\nTraining size: {train_size}")
    print(f"Best epoch: {best_epoch}")
    print(f"Training loss at best epoch: {best_train_loss:.6f}")
    print(f"Validation loss at best epoch: {best_val_loss:.6f}")
    print(f"Overfitting gap: {overfitting_gap:.6f}")
    
    # Calculate final losses
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    print(f"\nFinal training loss: {final_train_loss:.6f}")
    print(f"Final validation loss: {final_val_loss:.6f}")
    print(f"Training completed after {len(train_losses)} epochs")
    
    # Save summary to file
    summary_path = os.path.join(output_dir, f'training_summary_{train_size}.txt')
    with open(summary_path, 'w') as f:
        f.write("TRAINING SUMMARY\n")
        f.write("="*50 + "\n\n")
        f.write(f"Training size: {train_size}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Training loss at best epoch: {best_train_loss:.6f}\n")
        f.write(f"Validation loss at best epoch: {best_val_loss:.6f}\n")
        f.write(f"Overfitting gap: {overfitting_gap:.6f}\n\n")
        f.write(f"Final training loss: {final_train_loss:.6f}\n")
        f.write(f"Final validation loss: {final_val_loss:.6f}\n")
        f.write(f"Training completed after {len(train_losses)} epochs\n")
        f.write("="*50 + "\n")
    
    print(f"\nSummary saved to {summary_path}")
    print("="*50 + "\n")

def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Get train_size from command line argument
    if len(sys.argv) != 2:
        print("Usage: python diffusion_overfitting_test.py <train_size>")
        sys.exit(1)
    
    try:
        train_size = int(sys.argv[1])
    except ValueError:
        print("Error: train_size must be an integer")
        sys.exit(1)
    
    # Model parameters
    config = {
        "batch_size": 32, 
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
        "negative_slope": 0.01,
        "toy_model": "scale_mod",
        "normalize": False  # Disable normalization
    }
    
    # Create experiment directory
    experiment_dir = f"diffusion_{train_size}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Create output directory inside experiment directory
    output_dir = os.path.join(experiment_dir, f"results_{config['toy_model']}_diffusion")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set validation size to 20% of training size
    val_size = train_size // 5
    
    print(f"\nStarting diffusion model training with:")
    print(f"Train size: {train_size}")
    print(f"Val size: {val_size}")
    print(f"Output directory: {output_dir}")
    print(f"Training will continue until correlation >= 0.9 or max 1000 epochs reached")
    
    # Train the model
    train_losses, val_losses = train_model(
        train_size, 
        val_size, 
        config,
        num_epochs=200,
        batch_size=config["batch_size"],
        max_grad_norm=1.0
    )
    
    # Save results plot
    plot_results([train_size], [train_losses], [val_losses], output_dir)
    
    # Print and save training summary
    print_training_summary([train_size], [train_losses], [val_losses], output_dir)

if __name__ == "__main__":
    main() 