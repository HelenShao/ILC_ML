#!/usr/bin/env python3
"""
Domain Adaptation Fine-tuning Script

This script performs domain adaptation by:
1. Loading a pre-trained U-Net model
2. Loading small-scale and large-scale patch data from numpy files
3. Computing global pixel normalization statistics and normalizing the data
4. Freezing the encoder layers (optional)
5. Fine-tuning only the decoder layers on the normalized data

Usage:
    python domain_adaptation_finetune.py --pretrained-model path/to/pretrained_model.pt [options]
    
    e.g:
    python domain_adaptation_finetune.py \
    --pretrained-model /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/transfer_learning/experiment_full_dataset/pretrain_normalized/best_model_153600_19200.pt \
    --input-file /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_small.npy \
    --target-file /scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_large.npy \
    --freeze-encoder \
    --batch-size 32 \
    --num-epochs 100 \
    --output-dir ./domain_adaptation_results_freeze_encoder
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
import os
import sys
import argparse
from torch.nn.utils import clip_grad_norm_
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import torchvision.transforms.functional as TF

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data

# Add current directory to path for importing organize_numpy_arrays
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from unet import organize_numpy_arrays

plt.rcParams['text.usetex'] = False

class CustomDataset(Dataset):
    """Custom dataset class for the normalized data with augmentations"""
    def __init__(self, input_data, target_data, is_training=False):
        self.input_data = input_data
        self.target_data = target_data
        self.is_training = is_training
        
    def __len__(self):
        return len(self.input_data)
        
    def apply_augmentation(self, input_patch, target_patch):
        """Apply random rotation and flip augmentations"""
        if not self.is_training:
            return input_patch, target_patch
        
        # Random rotation (0, 90, 180, 270 degrees)
        rotation_angle = int(np.random.choice([0, 90, 180, 270]))
        if rotation_angle != 0:
            input_patch = TF.rotate(input_patch, rotation_angle)
            target_patch = TF.rotate(target_patch, rotation_angle)
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            input_patch = TF.hflip(input_patch)
            target_patch = TF.hflip(target_patch)
        
        # Random vertical flip
        if np.random.random() > 0.5:
            input_patch = TF.vflip(input_patch)
            target_patch = TF.vflip(target_patch)
        
        return input_patch, target_patch
        
    def __getitem__(self, idx):
        # Handle both numpy arrays and tensors
        input_patch = self.input_data[idx]
        target_patch = self.target_data[idx]
        
        # Convert to torch tensors if they're numpy arrays
        if isinstance(input_patch, np.ndarray):
            input_patch = torch.from_numpy(input_patch).float()
        elif isinstance(input_patch, torch.Tensor):
            input_patch = input_patch.float()
        else:
            raise TypeError(f"Expected numpy array or tensor, got {type(input_patch)}")
            
        if isinstance(target_patch, np.ndarray):
            target_patch = torch.from_numpy(target_patch).float()
        elif isinstance(target_patch, torch.Tensor):
            target_patch = target_patch.float()
        else:
            raise TypeError(f"Expected numpy array or tensor, got {type(target_patch)}")
        
        # Add channel dimension if not present (N, H, W) -> (N, 1, H, W)
        if input_patch.dim() == 2:
            input_patch = input_patch.unsqueeze(0)
        if target_patch.dim() == 2:
            target_patch = target_patch.unsqueeze(0)
        
        # Apply augmentations for training data
        input_patch, target_patch = self.apply_augmentation(input_patch, target_patch)
            
        return input_patch, target_patch

class SingleFreqDataset(Dataset):
    """Dataset class for single-frequency domain adaptation"""
    
    def __init__(self, data_splits, dataset_type='train', transform=None, 
                 normalize=True, remove_mean=False):
        """
        Args:
            data_splits: Dictionary from organize_data_4 function
            dataset_type: 'train', 'valid', or 'test'
            transform: Optional transforms
            normalize: Whether to normalize the data
            remove_mean: Whether to only remove mean (not divide by std)
        """
        assert dataset_type in ['train', 'valid', 'test'], "dataset_type must be one of 'train', 'valid', or 'test'."
        
        self.dataset_type = dataset_type
        self.input_patches = data_splits[dataset_type]['input']
        self.target_patches = data_splits[dataset_type]['target']
        self.transform = transform
        self.normalize = normalize
        self.remove_mean = remove_mean
        
        # Rotation augmentation for training
        self.rotation_angles = [0, 90, 180, 270]
        
        print(f"{dataset_type} dataset: {len(self.input_patches)} patches")
        print(f"Input shape: {self.input_patches.shape}")
        print(f"Target shape: {self.target_patches.shape}")
        
        # Compute normalization statistics if needed
        if self.normalize and dataset_type == 'train':
            self.compute_normalization_stats()
        elif self.normalize:
            # For validation/test, we'll use stats from training set
            self.input_mean = None
            self.input_std = None
            self.target_mean = None
            self.target_std = None
    
    def compute_normalization_stats(self):
        """Compute mean and std for normalization from target domain data"""
        print("Computing target domain normalization statistics...")
        
        # Compute statistics for input
        if self.input_patches.shape[1] == 1:  # Single channel
            self.input_mean = torch.mean(self.input_patches).item()
            self.input_std = torch.std(self.input_patches).item()
        else:  # Multiple channels
            self.input_mean = torch.mean(self.input_patches, dim=(0, 2, 3)).tolist()
            self.input_std = torch.std(self.input_patches, dim=(0, 2, 3)).tolist()
        
        # Compute statistics for target
        if self.target_patches.shape[1] == 1:  # Single channel
            self.target_mean = torch.mean(self.target_patches).item()
            self.target_std = torch.std(self.target_patches).item()
        else:  # Multiple channels
            self.target_mean = torch.mean(self.target_patches, dim=(0, 2, 3)).tolist()
            self.target_std = torch.std(self.target_patches, dim=(0, 2, 3)).tolist()
        
        print(f"Input - Mean: {self.input_mean}, Std: {self.input_std}")
        print(f"Target - Mean: {self.target_mean}, Std: {self.target_std}")
    
    def set_normalization_stats(self, input_mean, input_std, target_mean, target_std):
        """Set normalization statistics (for validation/test sets)"""
        self.input_mean = input_mean
        self.input_std = input_std
        self.target_mean = target_mean
        self.target_std = target_std
    
    def __len__(self):
        if self.dataset_type == 'train':
            return len(self.input_patches) * len(self.rotation_angles)
        else:
            return len(self.input_patches)
    
    def __getitem__(self, idx):
        if self.dataset_type == 'train':
            patch_idx = idx // len(self.rotation_angles)
            rotation_idx = idx % len(self.rotation_angles)
            rotation_angle = self.rotation_angles[rotation_idx]
            
            input_patch = self.input_patches[patch_idx].float()
            target_patch = self.target_patches[patch_idx].float()
            
            # Apply rotation
            input_patch = F.rotate(input_patch, rotation_angle)
            target_patch = F.rotate(target_patch, rotation_angle)
        else:
            input_patch = self.input_patches[idx].float()
            target_patch = self.target_patches[idx].float()
        
        # Apply transforms if provided
        if self.transform is not None:
            input_patch = self.transform(input_patch)
            target_patch = self.transform(target_patch)
        
        # Normalize if required
        if self.normalize and self.input_mean is not None:
            if self.remove_mean:
                # Only remove mean
                input_patch = input_patch - self.input_mean
                target_patch = target_patch - self.target_mean
            else:
                # Full normalization
                input_patch = (input_patch - self.input_mean) / (self.input_std + 1e-8)
                target_patch = (target_patch - self.target_mean) / (self.target_std + 1e-8)
        
        return input_patch, target_patch

def load_dataset(dataset_path, freq_names, train_ratio=0.8, seed=42):
    """Load and organize the dataset using organize_data_4"""
    print(f"Loading dataset from: {dataset_path}")
    
    try:
        with open(dataset_path, 'rb') as file:
            X_Y_dataset = pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
    # Use organize_data_4 to create the data splits
    data_splits = data.organize_data_4(freq_names, X_Y_dataset, train_ratio=train_ratio, seed=seed)
    
    return data_splits

def compute_target_statistics(data_splits):
    """Compute statistics from the target domain training data"""
    print("Computing target domain statistics...")
    
    # Get training data
    train_input = data_splits['train']['input']
    train_target = data_splits['train']['target']
    
    # Compute statistics
    input_mean = torch.mean(train_input).item()
    input_std = torch.std(train_input).item()
    target_mean = torch.mean(train_target).item()
    target_std = torch.std(train_target).item()
    
    print(f"Target domain statistics:")
    print(f"Input - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
    print(f"Target - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    
    return input_mean, input_std, target_mean, target_std

def freeze_encoder_layers(model):
    """Freeze all encoder layers in the U-Net model"""
    print("Freezing encoder layers...")
    
    frozen_params = 0
    total_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        
        # Freeze encoder layers (typically named with 'encoder' or 'down')
        if any(keyword in name.lower() for keyword in ['encoder', 'down', 'conv1', 'conv2', 'conv3', 'conv4', 'conv5']):
            param.requires_grad = False
            frozen_params += param.numel()
            print(f"Frozen: {name}")
        else:
            print(f"Trainable: {name}")
    
    print(f"Frozen parameters: {frozen_params:,} / {total_params:,} ({frozen_params/total_params*100:.1f}%)")
    
    return model

def get_parameter_groups(model, encoder_lr_factor=0.1, final_conv_lr_factor=10.0):
    """Group parameters by layer type for different learning rates"""
    encoder_params = []
    decoder_params = []
    final_conv_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:  # Only include trainable parameters
            if any(keyword in name.lower() for keyword in ['encoder', 'down', 'conv1', 'conv2', 'conv3', 'conv4', 'conv5']):
                encoder_params.append(param)
            elif any(keyword in name.lower() for keyword in ['decoder', 'up', 'conv6', 'conv7', 'conv8', 'conv9', 'conv10']):
                decoder_params.append(param)
            elif any(keyword in name.lower() for keyword in ['final', 'output', 'last']):
                final_conv_params.append(param)
            else:
                other_params.append(param)
    
    return encoder_params, decoder_params, final_conv_params, other_params

def train_domain_adaptation(model, train_loader, val_loader, test_loader, config, device):
    """Train the model with domain adaptation and test evaluation"""
    
    # Initialize optimizer with different learning rates for different parameter groups
    if config.get('use_differential_lr', False):
        print("Using differential learning rates for different parameter groups...")
        
        # Get parameter groups
        encoder_params, decoder_params, final_conv_params, other_params = get_parameter_groups(
            model, 
            encoder_lr_factor=config.get('encoder_lr_factor', 0.1),
            final_conv_lr_factor=config.get('final_conv_lr_factor', 10.0)
        )
        
        # Create parameter groups with different learning rates
        param_groups = []
        
        if encoder_params:
            encoder_lr = config['learning_rate'] * config.get('encoder_lr_factor', 0.1)
            param_groups.append({'params': encoder_params, 'lr': encoder_lr})
            print(f"Encoder parameters: {len(encoder_params)} groups, lr={encoder_lr:.2e}")
        
        if decoder_params:
            decoder_lr = config['learning_rate']
            param_groups.append({'params': decoder_params, 'lr': decoder_lr})
            print(f"Decoder parameters: {len(decoder_params)} groups, lr={decoder_lr:.2e}")
        
        if final_conv_params:
            final_conv_lr = config['learning_rate'] * config.get('final_conv_lr_factor', 10.0)
            param_groups.append({'params': final_conv_params, 'lr': final_conv_lr})
            print(f"Final conv parameters: {len(final_conv_params)} groups, lr={final_conv_lr:.2e}")
        
        if other_params:
            other_lr = config['learning_rate']
            param_groups.append({'params': other_params, 'lr': other_lr})
            print(f"Other parameters: {len(other_params)} groups, lr={other_lr:.2e}")
        
        optimizer = optim.AdamW(param_groups, weight_decay=config['weight_decay'])
        
    else:
        # Standard optimizer (only for trainable parameters)
        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = optim.AdamW(trainable_params, lr=config['learning_rate'], weight_decay=config['weight_decay'])
        print(f"Using standard learning rate: {config['learning_rate']:.2e}")
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # Training history
    train_losses = []
    val_losses = []
    test_losses = []
    best_val_loss = float('inf')
    best_test_loss = float('inf')
    
    print(f"Starting domain adaptation training...")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Epochs: {config['num_epochs']}")
    
    for epoch in range(config['num_epochs']):
        # Training phase
        model.train()
        train_loss = 0.0
        num_batches = 0
        
        for batch_idx, (x, y) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["num_epochs"]}')):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            pred = model(x)
            loss = F.mse_loss(pred, y)
            
            loss.backward()
            
            # Gradient clipping
            clip_grad_norm_(model.parameters(), config['max_grad_norm'])
            
            optimizer.step()
            
            train_loss += loss.item()
            num_batches += 1
            
            # Print first batch statistics
            if epoch == 0 and batch_idx == 0:
                print(f"\nFirst batch statistics:")
                print(f"Input shape: {x.shape}, Target shape: {y.shape}")
                print(f"Input stats - Mean: {x.mean().item():.6f}, Std: {x.std().item():.6f}")
                print(f"Target stats - Mean: {y.mean().item():.6f}, Std: {y.std().item():.6f}")
                print(f"Prediction stats - Mean: {pred.mean().item():.6f}, Std: {pred.std().item():.6f}")
                print(f"Loss: {loss.item():.6f}")
        
        avg_train_loss = train_loss / num_batches
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = F.mse_loss(pred, y)
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        val_losses.append(avg_val_loss)
        
        # Test evaluation
        model.eval()
        test_loss = 0.0
        test_batches = 0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = F.mse_loss(pred, y)
                test_loss += loss.item()
                test_batches += 1
        
        avg_test_loss = test_loss / test_batches
        test_losses.append(avg_test_loss)
        
        # Update learning rate
        scheduler.step(avg_val_loss)
        
        # Save best model (based on validation loss)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_test_loss = avg_test_loss  # Test loss at best validation epoch
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_val_loss,
                'test_loss': avg_test_loss,
                'best_val_loss': best_val_loss,
                'best_test_loss': best_test_loss,
                'config': config
            }, config['output_dir'] + '/best_model_domain_adaptation.pt')
            print(f"New best model saved with validation loss: {avg_val_loss:.6f}, test loss: {avg_test_loss:.6f}")
        
        print(f"Epoch {epoch+1}/{config['num_epochs']} - "
              f"Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, "
              f"Test Loss: {avg_test_loss:.6f}, "
              f"Best Val Loss: {best_val_loss:.6f}")
    
    return train_losses, val_losses, test_losses, best_val_loss, best_test_loss

def plot_training_curves(train_losses, val_losses, test_losses, output_dir):
    """Plot training, validation, and test loss curves"""
    plt.figure(figsize=(12, 8))
    
    # Plot all losses
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='red')
    plt.plot(test_losses, label='Test Loss', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Domain Adaptation Training Curves')
    plt.legend()
    plt.grid(True)
    
    # Plot validation vs test loss comparison
    plt.subplot(2, 1, 2)
    plt.plot(val_losses, label='Validation Loss', color='red', alpha=0.7)
    plt.plot(test_losses, label='Test Loss', color='green', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Validation vs Test Loss Comparison')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'domain_adaptation_curves.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Domain Adaptation Fine-tuning')
    parser.add_argument('--pretrained-model', type=str, required=True,
                       help='Path to pre-trained model')
    parser.add_argument('--input-file', type=str, 
                       default='/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_small.npy',
                       help='Path to input data file (small-scale patches)')
    parser.add_argument('--target-file', type=str,
                       default='/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/pysm_d12_1024_large.npy',
                       help='Path to target data file (large-scale patches)')
    parser.add_argument('--output-dir', type=str, default='./domain_adaptation_results',
                       help='Output directory for results')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                       help='Learning rate for fine-tuning')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num-epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--max-grad-norm', type=float, default=1.0,
                       help='Maximum gradient norm for clipping')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--normalize', action='store_true',
                       help='Normalize the data')
    parser.add_argument('--remove-mean', action='store_true',
                       help='Only remove mean (not divide by std)')
    parser.add_argument('--seed', type=int, default=4,
                       help='Random seed')
    parser.add_argument('--freeze-encoder', action='store_true', default=False,
                       help='Freeze encoder layers (default: False)')
    parser.add_argument('--use-differential-lr', action='store_true',
                       help='Use different learning rates for different parameter groups')
    parser.add_argument('--encoder-lr-factor', type=float, default=0.1,
                       help='Learning rate factor for encoder layers (default: 0.1)')
    parser.add_argument('--final-conv-lr-factor', type=float, default=10.0,
                       help='Learning rate factor for final conv layers (default: 10.0)')
    parser.add_argument('--no-augment', action='store_true',
                       help='Disable data augmentation')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Configuration
    config = {
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'max_grad_norm': args.max_grad_norm,
        'weight_decay': args.weight_decay,
        'output_dir': args.output_dir,
        'use_differential_lr': args.use_differential_lr,
        'encoder_lr_factor': args.encoder_lr_factor,
        'final_conv_lr_factor': args.final_conv_lr_factor
    }
    
    # Load pre-trained model
    print(f"Loading pre-trained model from: {args.pretrained_model}")
    checkpoint = torch.load(args.pretrained_model, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Create model (assuming same architecture as pre-trained model)
    model = architecture.UNET(
        in_channels=1,
        out_channels=1,
        feature_dims=[32, 64, 128, 256, 512, 1024],
        negative_slope=0.01
    ).to(device)
    
    # Load pre-trained weights
    model.load_state_dict(state_dict)
    print("Pre-trained weights loaded successfully")
    
    # Freeze encoder layers if requested
    if args.freeze_encoder:
        model = freeze_encoder_layers(model)
    else:
        print("Encoder layers will be fine-tuned (not frozen)")
        if args.use_differential_lr:
            print("Using differential learning rates for encoder vs decoder")
        else:
            print("Using same learning rate for all trainable parameters")
    
    # Load the smaller dataset files
    input_file = args.input_file
    target_file = args.target_file
    
    print("Loading smaller dataset for fine-tuning...")
    
    # Check if files exist
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if not os.path.exists(target_file):
        raise FileNotFoundError(f"Target file not found: {target_file}")
    
    # Load data with error handling
    try:
        input_patches = np.load(input_file)
        target_patches = np.load(target_file)
    except Exception as e:
        raise RuntimeError(f"Error loading data files: {e}")
    
    # Validate data shapes
    if input_patches.shape != target_patches.shape:
        raise ValueError(f"Input and target shapes don't match: {input_patches.shape} vs {target_patches.shape}")
    
    if len(input_patches.shape) != 3:
        raise ValueError(f"Expected 3D array (N, H, W), got shape: {input_patches.shape}")
    
    print(f"Data validation passed: shape {input_patches.shape}")
    
    print(f"Raw data shapes: Input={input_patches.shape}, Target={target_patches.shape}")
    print(f"Raw input stats - Mean: {np.mean(input_patches):.6f}, Std: {np.std(input_patches):.6f}")
    print(f"Raw target stats - Mean: {np.mean(target_patches):.6f}, Std: {np.std(target_patches):.6f}")
    
    # Load DustFilaments normalization statistics (same as pre-trained model)
    print("\nLoading DustFilaments normalization statistics for consistency with pre-trained model...")
    dust_stats_file = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments/concatenated_global_pixel_statistics.npz"
    
    if not os.path.exists(dust_stats_file):
        raise FileNotFoundError(f"DustFilaments statistics file not found: {dust_stats_file}")
    
    dust_stats = np.load(dust_stats_file)
    
    # Use DustFilaments statistics for normalization (same as pre-trained model)
    input_mean = dust_stats['train_x_mean']
    input_std = dust_stats['train_x_std']
    target_mean = dust_stats['train_y_mean']
    target_std = dust_stats['train_y_std']
    
    # Check for zero standard deviation
    if input_std == 0:
        raise ValueError("Input data has zero standard deviation - cannot normalize")
    if target_std == 0:
        raise ValueError("Target data has zero standard deviation - cannot normalize")
    
    print(f"Using DustFilaments statistics for normalization:")
    print(f"Input - Mean: {input_mean:.6f}, Std: {input_std:.6f}")
    print(f"Target - Mean: {target_mean:.6f}, Std: {target_std:.6f}")
    print(f"Note: These are the same statistics used to train the pre-trained model")
    
    # Also compute pysm_d12 statistics for comparison
    input_patches_flat = input_patches.flatten()
    target_patches_flat = target_patches.flatten()
    
    pysm_input_mean = np.mean(input_patches_flat)
    pysm_input_std = np.std(input_patches_flat)
    pysm_target_mean = np.mean(target_patches_flat)
    pysm_target_std = np.std(target_patches_flat)
    
    print(f"\nFor comparison, pysm_d12 statistics:")
    print(f"Input - Mean: {pysm_input_mean:.6f}, Std: {pysm_input_std:.6f}")
    print(f"Target - Mean: {pysm_target_mean:.6f}, Std: {pysm_target_std:.6f}")
    print(f"Total pixels considered: {len(input_patches_flat)}")
    
    # Normalize the data using z-score standardization
    print("\nNormalizing data using z-score standardization...")
    input_patches_normalized = (input_patches - pysm_input_mean) / (pysm_input_std + 1e-8)
    target_patches_normalized = (target_patches - pysm_target_mean) / (pysm_target_std + 1e-8)
    
    # Verify normalization worked using flattened arrays
    print("\nVerifying normalization:")
    input_patches_normalized_flat = input_patches_normalized.flatten()
    target_patches_normalized_flat = target_patches_normalized.flatten()
    
    input_norm_mean = np.mean(input_patches_normalized_flat)
    input_norm_std = np.std(input_patches_normalized_flat)
    target_norm_mean = np.mean(target_patches_normalized_flat)
    target_norm_std = np.std(target_patches_normalized_flat)
    
    print(f"Normalized input (flattened) - Mean: {input_norm_mean:.6f}, Std: {input_norm_std:.6f}")
    print(f"Normalized target (flattened) - Mean: {target_norm_mean:.6f}, Std: {target_norm_std:.6f}")
    
    # Validate normalization results
    if abs(input_norm_mean) > 1e-6:
        print(f"Warning: Normalized input mean is not close to 0: {input_norm_mean:.6f}")
    if abs(input_norm_std - 1.0) > 1e-6:
        print(f"Warning: Normalized input std is not close to 1: {input_norm_std:.6f}")
    if abs(target_norm_mean) > 1e-6:
        print(f"Warning: Normalized target mean is not close to 0: {target_norm_mean:.6f}")
    if abs(target_norm_std - 1.0) > 1e-6:
        print(f"Warning: Normalized target std is not close to 1: {target_norm_std:.6f}")
    
    # Clean up large arrays to free memory
    del input_patches_flat, target_patches_flat, input_patches_normalized_flat, target_patches_normalized_flat
    
    # Organize the normalized data into train/val/test splits
    print("\nOrganizing data into train/val/test splits...")
    data_splits = organize_numpy_arrays(
        input_data=input_patches_normalized,
        target_data=target_patches_normalized,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        random_state=args.seed
    )
    
    # Create datasets with normalized data
    print("\nCreating datasets...")
    
    # Set augmentation based on command line arguments
    if args.no_augment:
        print("Data augmentation disabled")
        train_dataset = CustomDataset(data_splits['train']['input'], data_splits['train']['target'], 
                                     is_training=False)
    else:
        print("Data augmentation enabled - all training patches will be augmented")
        train_dataset = CustomDataset(data_splits['train']['input'], data_splits['train']['target'], 
                                     is_training=True)
    
    val_dataset = CustomDataset(data_splits['valid']['input'], data_splits['valid']['target'], 
                               is_training=False)
    test_dataset = CustomDataset(data_splits['test']['input'], data_splits['test']['target'], 
                                is_training=False)
    
    # Validate batch size
    if args.batch_size > len(train_dataset):
        print(f"Warning: Batch size ({args.batch_size}) is larger than training dataset size ({len(train_dataset)})")
        print("Reducing batch size to training dataset size")
        args.batch_size = len(train_dataset)
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Train with domain adaptation
    train_losses, val_losses, test_losses, best_val_loss, best_test_loss = train_domain_adaptation(
        model, train_loader, val_loader, test_loader, config, device
    )
    
    # Plot training curves
    plot_training_curves(train_losses, val_losses, test_losses, args.output_dir)
    
    # Save final model
    torch.save({
        'epoch': args.num_epochs,
        'model_state_dict': model.state_dict(),
        'val_loss': val_losses[-1],
        'test_loss': test_losses[-1],
        'best_val_loss': best_val_loss,
        'best_test_loss': best_test_loss,
        'config': config,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_losses': test_losses
    }, os.path.join(args.output_dir, 'final_model_domain_adaptation.pt'))
    
    print(f"\nDomain adaptation completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best test loss: {best_test_loss:.6f}")
    print(f"Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
