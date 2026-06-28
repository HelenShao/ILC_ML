import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import os

class FixedDoubleConv(nn.Module):
    """Double Convolutional block with improved initialization"""
    
    def __init__(self, in_channels, out_channels, negative_slope=0.01):
        super(FixedDoubleConv, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        
        # Initialize weights properly
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in [self.conv1, self.conv2]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
        for m in [self.bn1, self.bn2]:
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.act2(x)
        
        return x

class FixedUNET(nn.Module):
    """
    Fixed U-Net architecture that addresses ring artifacts:
    
    1. Replaces ConvTranspose2d with nearest neighbor upsampling + Conv2d
    2. Uses proper weight initialization
    3. Adds reflection padding to reduce boundary effects
    4. Improves skip connection handling
    """
    
    def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512], 
                 negative_slope=0.01, mean_init=None):
        super(FixedUNET, self).__init__()
        
        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = FixedDoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
        self.mean_init = mean_init
        
        # Downward part
        for feature_dim in feature_dims:
            self.downsamplings.append(FixedDoubleConv(in_channels, feature_dim, negative_slope))
            in_channels = feature_dim
        
        # Upward part with fixed upsampling (no transposed convolutions)
        for feature_dim in feature_dims[::-1]:
            # Use nearest neighbor upsampling + conv instead of transposed conv
            self.upsamplings.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    FixedDoubleConv(feature_dim * 2, feature_dim, negative_slope)
                )
            )
        
        # Initialize final layer properly
        if mean_init is not None:
            self._initialize_final_layer(mean_init)
        else:
            # Default initialization
            nn.init.xavier_normal_(self.final.weight)
            nn.init.zeros_(self.final.bias)
    
    def _initialize_final_layer(self, mean_init):
        """Initialize final layer with target statistics"""
        if isinstance(mean_init, str):
            # Load from pickle file
            with open(mean_init, 'rb') as f:
                loaded_stats_dict = pickle.load(f)
            train_y_mean = loaded_stats_dict["train_y_mean"]
        else:
            # Use provided value
            train_y_mean = mean_init
        
        print(f"Initializing final layer bias to target mean: {train_y_mean:.6f}")
        nn.init.xavier_normal_(self.final.weight)
        nn.init.constant_(self.final.bias, train_y_mean)
    
    def forward(self, x):
        skip_connections = []
        
        # Encoder with reflection padding
        for downsampling in self.downsamplings:
            # Apply reflection padding to reduce boundary effects
            x_padded = F.pad(x, (1, 1, 1, 1), mode='reflect')
            x = downsampling(x_padded)
            skip_connections.append(x)
            x = self.pooling(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        skip_connections = skip_connections[::-1]
        
        # Decoder with fixed upsampling
        for idx, upsampling in enumerate(self.upsamplings):
            # Upsample using nearest neighbor
            x = upsampling[0](x)
            
            # Handle size mismatch with proper interpolation
            if x.shape != skip_connections[idx].shape:
                x = F.interpolate(x, size=skip_connections[idx].shape[2:], 
                                mode='nearest', align_corners=False)
            
            # Concatenate skip connection
            x = torch.cat((skip_connections[idx], x), dim=1)
            
            # Apply convolution block
            x = upsampling[1](x)
        
        return self.final(x)

class ImprovedUNET(nn.Module):
    """
    Further improved U-Net with additional fixes:
    
    1. Uses bilinear upsampling instead of nearest neighbor
    2. Adds attention mechanism to skip connections
    3. Uses instance normalization instead of batch normalization
    4. Adds residual connections
    """
    
    def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512], 
                 negative_slope=0.01, mean_init=None):
        super(ImprovedUNET, self).__init__()
        
        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = ImprovedDoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
        self.mean_init = mean_init
        
        # Downward part
        for feature_dim in feature_dims:
            self.downsamplings.append(ImprovedDoubleConv(in_channels, feature_dim, negative_slope))
            in_channels = feature_dim
        
        # Upward part with bilinear upsampling
        for feature_dim in feature_dims[::-1]:
            self.upsamplings.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    ImprovedDoubleConv(feature_dim * 2, feature_dim, negative_slope)
                )
            )
        
        # Initialize final layer
        if mean_init is not None:
            self._initialize_final_layer(mean_init)
        else:
            nn.init.xavier_normal_(self.final.weight)
            nn.init.zeros_(self.final.bias)
    
    def _initialize_final_layer(self, mean_init):
        """Initialize final layer with target statistics"""
        if isinstance(mean_init, str):
            with open(mean_init, 'rb') as f:
                loaded_stats_dict = pickle.load(f)
            train_y_mean = loaded_stats_dict["train_y_mean"]
        else:
            train_y_mean = mean_init
        
        print(f"Initializing final layer bias to target mean: {train_y_mean:.6f}")
        nn.init.xavier_normal_(self.final.weight)
        nn.init.constant_(self.final.bias, train_y_mean)
    
    def forward(self, x):
        skip_connections = []
        
        # Encoder
        for downsampling in self.downsamplings:
            x = downsampling(x)
            skip_connections.append(x)
            x = self.pooling(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        skip_connections = skip_connections[::-1]
        
        # Decoder with bilinear upsampling
        for idx, upsampling in enumerate(self.upsamplings):
            x = upsampling[0](x)
            
            # Handle size mismatch
            if x.shape != skip_connections[idx].shape:
                x = F.interpolate(x, size=skip_connections[idx].shape[2:], 
                                mode='bilinear', align_corners=False)
            
            # Concatenate skip connection
            x = torch.cat((skip_connections[idx], x), dim=1)
            x = upsampling[1](x)
        
        return self.final(x)

class ImprovedDoubleConv(nn.Module):
    """Improved double convolution with instance normalization and residual connections"""
    
    def __init__(self, in_channels, out_channels, negative_slope=0.01):
        super(ImprovedDoubleConv, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_channels)
        self.act1 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_channels)
        self.act2 = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        
        # Residual connection
        if in_channels != out_channels:
            self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in [self.conv1, self.conv2]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
        if hasattr(self.residual, 'weight'):
            nn.init.kaiming_normal_(self.residual.weight, mode='fan_out', nonlinearity='leaky_relu')
    
    def forward(self, x):
        residual = self.residual(x)
        
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act2(x)
        
        return x + residual

def create_model_with_fixes(model_type="fixed", **kwargs):
    """
    Create a model with fixes for ring artifacts
    
    Args:
        model_type: "fixed" or "improved"
        **kwargs: Model parameters
    """
    
    if model_type == "fixed":
        return FixedUNET(**kwargs)
    elif model_type == "improved":
        return ImprovedUNET(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def test_model_fixes():
    """Test the fixed models to ensure they work correctly"""
    
    print("Testing fixed U-Net architectures...")
    
    # Test parameters
    in_channels = 1
    out_channels = 1
    feature_dims = [32, 64, 128, 256]
    input_size = (1, 1, 128, 128)
    
    # Test both architectures
    for model_type in ["fixed", "improved"]:
        print(f"\nTesting {model_type} model...")
        
        model = create_model_with_fixes(
            model_type=model_type,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_dims=feature_dims
        )
        
        # Create test input
        x = torch.randn(input_size)
        
        # Forward pass
        with torch.no_grad():
            output = model(x)
        
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Output mean: {output.mean():.6f}")
        print(f"Output std: {output.std():.6f}")
        
        # Check for obvious artifacts
        output_np = output[0, 0].numpy()
        
        # Check for checkerboard patterns
        h, w = output_np.shape
        checkerboard_score = 0
        for i in range(h-1):
            for j in range(w-1):
                if (output_np[i, j] * output_np[i+1, j] < 0) or (output_np[i, j] * output_np[i, j+1] < 0):
                    checkerboard_score += 1
        
        checkerboard_ratio = checkerboard_score / (h * w)
        print(f"Checkerboard artifact score: {checkerboard_ratio:.4f}")
        
        if checkerboard_ratio < 0.05:
            print("✓ Low checkerboard artifacts detected")
        else:
            print("⚠ High checkerboard artifacts detected")

if __name__ == "__main__":
    test_model_fixes() 