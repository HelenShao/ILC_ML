import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os
import sys
import pickle

# Add the path of unet_vanilla_4_freq to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(files_dir)
import architecture
import data

def analyze_ring_artifacts(model, dataloader, device, output_dir):
    """
    Comprehensive analysis of ring artifacts in U-Net predictions
    
    Ring artifacts in U-Net predictions can be caused by:
    1. Checkerboard artifacts from transposed convolutions
    2. Boundary effects from padding
    3. Skip connection issues
    4. Normalization problems
    5. Initialization issues
    """
    
    print("=== RING ARTIFACTS ANALYSIS ===")
    
    # 1. Check for checkerboard artifacts
    print("\n1. Checking for checkerboard artifacts...")
    analyze_checkerboard_artifacts(model, dataloader, device, output_dir)
    
    # 2. Analyze boundary effects
    print("\n2. Analyzing boundary effects...")
    analyze_boundary_effects(model, dataloader, device, output_dir)
    
    # 3. Check skip connection patterns
    print("\n3. Analyzing skip connection patterns...")
    analyze_skip_connections(model, dataloader, device, output_dir)
    
    # 4. Analyze normalization effects
    print("\n4. Analyzing normalization effects...")
    analyze_normalization_effects(model, dataloader, device, output_dir)
    
    # 5. Check initialization patterns
    print("\n5. Analyzing initialization patterns...")
    analyze_initialization_patterns(model, output_dir)
    
    print("\n=== ANALYSIS COMPLETE ===")

def analyze_checkerboard_artifacts(model, dataloader, device, output_dir):
    """Analyze checkerboard artifacts from transposed convolutions"""
    
    # Get a sample batch
    x, y = next(iter(dataloader))
    x = x.to(device)
    
    # Create a simple test pattern to highlight artifacts
    test_pattern = torch.zeros_like(x)
    test_pattern[:, :, :, :] = 1.0  # Uniform pattern
    
    model.eval()
    with torch.no_grad():
        pred = model(test_pattern)
    
    # Analyze the prediction for checkerboard patterns
    pred_np = pred[0, 0].cpu().numpy()
    
    # Check for alternating patterns
    h, w = pred_np.shape
    checkerboard_score = 0
    
    # Check horizontal alternating patterns
    for i in range(h):
        for j in range(w-1):
            if (pred_np[i, j] * pred_np[i, j+1]) < 0:  # Alternating signs
                checkerboard_score += 1
    
    # Check vertical alternating patterns
    for i in range(h-1):
        for j in range(w):
            if (pred_np[i, j] * pred_np[i+1, j]) < 0:  # Alternating signs
                checkerboard_score += 1
    
    checkerboard_ratio = checkerboard_score / (h * w * 2)
    print(f"Checkerboard artifact score: {checkerboard_ratio:.4f}")
    
    if checkerboard_ratio > 0.1:
        print("WARNING: High checkerboard artifact score detected!")
        print("This suggests transposed convolution artifacts.")
    
    # Visualize the test pattern prediction
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(test_pattern[0, 0].cpu().numpy(), cmap='viridis')
    plt.title('Test Pattern (Uniform)')
    plt.colorbar()
    
    plt.subplot(1, 3, 2)
    plt.imshow(pred_np, cmap='viridis')
    plt.title(f'Prediction\nCheckerboard Score: {checkerboard_ratio:.4f}')
    plt.colorbar()
    
    plt.subplot(1, 3, 3)
    # Show the difference from uniform
    diff = pred_np - pred_np.mean()
    plt.imshow(diff, cmap='RdBu_r')
    plt.title('Deviation from Uniform')
    plt.colorbar()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'checkerboard_analysis.png'))
    plt.close()

def analyze_boundary_effects(model, dataloader, device, output_dir):
    """Analyze boundary effects from padding"""
    
    # Get a sample batch
    x, y = next(iter(dataloader))
    x = x.to(device)
    
    model.eval()
    with torch.no_grad():
        pred = model(x)
    
    pred_np = pred[0, 0].cpu().numpy()
    input_np = x[0, 0].cpu().numpy()
    
    # Analyze boundary regions
    h, w = pred_np.shape
    border_size = 10
    
    # Extract border regions
    top_border = pred_np[:border_size, :]
    bottom_border = pred_np[-border_size:, :]
    left_border = pred_np[:, :border_size]
    right_border = pred_np[:, -border_size:]
    
    # Calculate border statistics
    border_mean = np.mean([top_border, bottom_border, left_border, right_border])
    center_mean = np.mean(pred_np[border_size:-border_size, border_size:-border_size])
    
    border_std = np.std([top_border, bottom_border, left_border, right_border])
    center_std = np.std(pred_np[border_size:-border_size, border_size:-border_size])
    
    print(f"Border mean: {border_mean:.6f}, Center mean: {center_mean:.6f}")
    print(f"Border std: {border_std:.6f}, Center std: {center_std:.6f}")
    print(f"Border/Center ratio: {border_std/center_std:.4f}")
    
    # Visualize boundary effects
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(input_np, cmap='viridis')
    plt.title('Input')
    plt.colorbar()
    
    plt.subplot(2, 3, 2)
    plt.imshow(pred_np, cmap='viridis')
    plt.title('Prediction')
    plt.colorbar()
    
    plt.subplot(2, 3, 3)
    # Highlight borders
    border_mask = np.zeros_like(pred_np)
    border_mask[:border_size, :] = 1
    border_mask[-border_size:, :] = 1
    border_mask[:, :border_size] = 1
    border_mask[:, -border_size:] = 1
    
    plt.imshow(pred_np, cmap='viridis')
    plt.imshow(border_mask, cmap='Reds', alpha=0.3)
    plt.title('Borders Highlighted')
    plt.colorbar()
    
    plt.subplot(2, 3, 4)
    # Show border vs center difference
    center_region = pred_np[border_size:-border_size, border_size:-border_size]
    plt.imshow(center_region, cmap='viridis')
    plt.title('Center Region')
    plt.colorbar()
    
    plt.subplot(2, 3, 5)
    # Show border region
    border_region = pred_np.copy()
    border_region[border_size:-border_size, border_size:-border_size] = 0
    plt.imshow(border_region, cmap='viridis')
    plt.title('Border Region')
    plt.colorbar()
    
    plt.subplot(2, 3, 6)
    # Show difference between border and center
    diff = pred_np - center_mean
    plt.imshow(diff, cmap='RdBu_r')
    plt.title('Deviation from Center Mean')
    plt.colorbar()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'boundary_effects_analysis.png'))
    plt.close()

def analyze_skip_connections(model, dataloader, device, output_dir):
    """Analyze skip connection patterns"""
    
    # Get a sample batch
    x, y = next(iter(dataloader))
    x = x.to(device)
    
    # Create a modified model to capture intermediate activations
    class ModelWithHooks:
        def __init__(self, model):
            self.model = model
            self.activations = {}
            self.hooks = []
            
        def register_hooks(self):
            # Register hooks for skip connections
            for name, module in self.model.named_modules():
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    hook = module.register_forward_hook(
                        lambda m, i, o, name=name: self.activations.update({name: o})
                    )
                    self.hooks.append(hook)
        
        def remove_hooks(self):
            for hook in self.hooks:
                hook.remove()
        
        def forward(self, x):
            return self.model(x)
    
    model_with_hooks = ModelWithHooks(model)
    model_with_hooks.register_hooks()
    
    model.eval()
    with torch.no_grad():
        pred = model_with_hooks(x)
    
    # Analyze skip connection activations
    skip_activations = {}
    for name, activation in model_with_hooks.activations.items():
        if 'downsamplings' in name or 'upsamplings' in name:
            skip_activations[name] = activation
    
    print(f"Found {len(skip_activations)} skip connection layers")
    
    # Visualize skip connection patterns
    if skip_activations:
        n_layers = min(len(skip_activations), 6)
        fig, axes = plt.subplots(2, n_layers, figsize=(4*n_layers, 8))
        
        for i, (name, activation) in enumerate(list(skip_activations.items())[:n_layers]):
            # Show activation mean across channels
            act_mean = activation[0].mean(dim=0).cpu().numpy()
            
            axes[0, i].imshow(act_mean, cmap='viridis')
            axes[0, i].set_title(f'{name}\nMean Activation')
            axes[0, i].set_xticks([])
            axes[0, i].set_yticks([])
            
            # Show activation std across channels
            act_std = activation[0].std(dim=0).cpu().numpy()
            axes[1, i].imshow(act_std, cmap='viridis')
            axes[1, i].set_title(f'{name}\nStd Activation')
            axes[1, i].set_xticks([])
            axes[1, i].set_yticks([])
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'skip_connections_analysis.png'))
        plt.close()
    
    model_with_hooks.remove_hooks()

def analyze_normalization_effects(model, dataloader, device, output_dir):
    """Analyze normalization effects on predictions"""
    
    # Get a sample batch
    x, y = next(iter(dataloader))
    x = x.to(device)
    
    model.eval()
    
    # Test with different input normalizations
    test_inputs = {
        'original': x,
        'zero_mean': x - x.mean(),
        'unit_std': (x - x.mean()) / (x.std() + 1e-8),
        'min_max': (x - x.min()) / (x.max() - x.min() + 1e-8)
    }
    
    results = {}
    with torch.no_grad():
        for name, test_x in test_inputs.items():
            pred = model(test_x)
            results[name] = pred[0, 0].cpu().numpy()
    
    # Visualize effects of different normalizations
    plt.figure(figsize=(20, 10))
    
    for i, (name, pred) in enumerate(results.items()):
        plt.subplot(2, 4, i+1)
        plt.imshow(pred, cmap='viridis')
        plt.title(f'{name}\nMean: {pred.mean():.6f}\nStd: {pred.std():.6f}')
        plt.colorbar()
    
    # Show differences
    base_pred = results['original']
    for i, (name, pred) in enumerate(results.items()):
        if name != 'original':
            plt.subplot(2, 4, i+5)
            diff = pred - base_pred
            plt.imshow(diff, cmap='RdBu_r')
            plt.title(f'{name} - original\nMean: {diff.mean():.6f}')
            plt.colorbar()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'normalization_effects_analysis.png'))
    plt.close()

def analyze_initialization_patterns(model, output_dir):
    """Analyze weight initialization patterns"""
    
    print("\nAnalyzing weight initialization patterns...")
    
    # Analyze final layer weights
    final_layer = model.final
    weights = final_layer.weight.data.cpu().numpy()
    bias = final_layer.bias.data.cpu().numpy()
    
    print(f"Final layer weights shape: {weights.shape}")
    print(f"Final layer bias shape: {bias.shape}")
    print(f"Weight mean: {weights.mean():.6f}, std: {weights.std():.6f}")
    print(f"Bias mean: {bias.mean():.6f}, std: {bias.std():.6f}")
    
    # Visualize weight patterns
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(weights[0, 0], cmap='viridis')
    plt.title('Final Layer Weight (First Channel)')
    plt.colorbar()
    
    plt.subplot(1, 3, 2)
    plt.hist(weights.flatten(), bins=50, alpha=0.7)
    plt.title('Weight Distribution')
    plt.xlabel('Weight Value')
    plt.ylabel('Frequency')
    
    plt.subplot(1, 3, 3)
    plt.hist(bias.flatten(), bins=20, alpha=0.7)
    plt.title('Bias Distribution')
    plt.xlabel('Bias Value')
    plt.ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'initialization_patterns_analysis.png'))
    plt.close()

def suggest_fixes():
    """Suggest fixes for ring artifacts"""
    
    print("\n=== SUGGESTED FIXES FOR RING ARTIFACTS ===")
    
    fixes = [
        {
            "issue": "Checkerboard artifacts from transposed convolutions",
            "solutions": [
                "Replace ConvTranspose2d with nearest neighbor upsampling + Conv2d",
                "Use bilinear upsampling instead of transposed convolution",
                "Add weight initialization to reduce artifacts",
                "Use pixel shuffle upsampling"
            ]
        },
        {
            "issue": "Boundary effects from padding",
            "solutions": [
                "Use reflection padding instead of zero padding",
                "Add boundary loss to penalize edge artifacts",
                "Use larger input patches to avoid boundary effects",
                "Apply windowing function to reduce edge effects"
            ]
        },
        {
            "issue": "Skip connection issues",
            "solutions": [
                "Add normalization to skip connections",
                "Use attention mechanisms in skip connections",
                "Apply gating to skip connections",
                "Use residual connections instead of concatenation"
            ]
        },
        {
            "issue": "Normalization problems",
            "solutions": [
                "Use instance normalization instead of batch normalization",
                "Apply normalization to skip connections",
                "Use adaptive normalization",
                "Check for normalization mismatch between train/val"
            ]
        },
        {
            "issue": "Initialization issues",
            "solutions": [
                "Use proper weight initialization (He, Xavier)",
                "Initialize final layer bias to target mean",
                "Use orthogonal initialization for transposed convolutions",
                "Add small noise to initialization"
            ]
        }
    ]
    
    for i, fix in enumerate(fixes, 1):
        print(f"\n{i}. {fix['issue']}")
        for j, solution in enumerate(fix['solutions'], 1):
            print(f"   {j}. {solution}")

def create_fixed_architecture():
    """Create a U-Net architecture with fixes for ring artifacts"""
    
    class FixedUNET(nn.Module):
        def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512], negative_slope=0.01, mean_init=None):
            super(FixedUNET, self).__init__()
            
            self.downsamplings = nn.ModuleList()
            self.upsamplings = nn.ModuleList()
            self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
            self.bottleneck = DoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
            self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
            self.mean_init = mean_init
            
            # Downward part
            for feature_dim in feature_dims:
                self.downsamplings.append(DoubleConv(in_channels, feature_dim, negative_slope))
                in_channels = feature_dim
            
            # Upward part with fixed upsampling
            for feature_dim in feature_dims[::-1]:
                # Use nearest neighbor upsampling + conv instead of transposed conv
                self.upsamplings.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode='nearest'),
                        nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=3, padding=1),
                        nn.BatchNorm2d(feature_dim),
                        nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
                    )
                )
            
            if mean_init is not None:
                # Load train data mean and std
                with open(mean_init, 'rb') as f:
                    loaded_stats_dict = pickle.load(f)
                
                train_y_mean = loaded_stats_dict["train_y_mean"]
                
                # Initialize the last layer's weights and biases
                nn.init.zeros_(self.final.weight)
                nn.init.constant_(self.final.bias, train_y_mean)
        
        def forward(self, x):
            skip_connections = []
            
            # Encoder
            for downsampling in self.downsamplings:
                x = downsampling(x)
                skip_connections.append(x)
                x = self.pooling(x)
            
            x = self.bottleneck(x)
            
            skip_connections = skip_connections[::-1]
            
            # Decoder with fixed upsampling
            for idx, upsampling in enumerate(self.upsamplings):
                x = upsampling[0](x)  # Upsample
                
                # Handle size mismatch
                if x.shape != skip_connections[idx].shape:
                    x = torch.nn.functional.interpolate(x, size=skip_connections[idx].shape[2:], mode='nearest')
                
                x = torch.concat((skip_connections[idx], x), dim=1)
                x = upsampling[1:](x)  # Conv + BN + ReLU
            
            return self.final(x)
    
    return FixedUNET

if __name__ == "__main__":
    # Example usage
    print("Ring Artifacts Analysis Tool")
    print("This tool helps diagnose and fix ring artifacts in U-Net predictions")
    
    # You would need to load your model and data here
    # model = load_your_model()
    # dataloader = load_your_dataloader()
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # output_dir = "ring_artifacts_analysis"
    # os.makedirs(output_dir, exist_ok=True)
    
    # analyze_ring_artifacts(model, dataloader, device, output_dir)
    # suggest_fixes()
    
    print("\nTo use this tool:")
    print("1. Load your trained model")
    print("2. Load your validation dataloader")
    print("3. Call analyze_ring_artifacts(model, dataloader, device, output_dir)")
    print("4. Check the generated analysis plots")
    print("5. Apply suggested fixes based on the analysis") 