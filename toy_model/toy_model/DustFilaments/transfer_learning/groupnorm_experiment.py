#!/usr/bin/env python3
"""
GroupNorm experiment for better transfer learning.
This modifies the DoubleConv block to use GroupNorm instead of BatchNorm.
"""

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

class DoubleConvGroupNorm(nn.Module):
    """Double Convolutional block in UNET with GroupNorm instead of BatchNorm"""

    def __init__(self, in_channels, out_channels, negative_slope=0.01, num_groups=8):
        super(DoubleConvGroupNorm, self).__init__()
        
        # Ensure num_groups divides out_channels
        # If not, use fewer groups or fallback to LayerNorm-like behavior
        if out_channels < num_groups:
            num_groups = 1  # Fallback to instance norm-like behavior
        elif out_channels % num_groups != 0:
            # Find the largest divisor <= num_groups
            for i in range(num_groups, 0, -1):
                if out_channels % i == 0:
                    num_groups = i
                    break
        
        self.model = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(num_groups, out_channels),  # ← GroupNorm instead of BatchNorm
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(num_groups, out_channels),  # ← GroupNorm instead of BatchNorm
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x):
        return self.model(x)

class UNET_GroupNorm(nn.Module):
    """U-Net with GroupNorm for better transfer learning"""
    
    def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512, 1024], 
                 negative_slope=0.01, mean_init=None, num_groups=8):
        super(UNET_GroupNorm, self).__init__()
        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.transposes = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConvGroupNorm(feature_dims[-1], feature_dims[-1] * 2, negative_slope, num_groups)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
        self.mean_init = mean_init

        # downward part
        for feature_dim in feature_dims:
            self.downsamplings.append(DoubleConvGroupNorm(in_channels, feature_dim, negative_slope, num_groups))
            in_channels = feature_dim

        # upward part, reverse feature_dims
        for feature_dim in feature_dims[::-1]:
            self.transposes.append(
                nn.ConvTranspose2d(
                    feature_dim * 2, feature_dim, kernel_size=2, stride=2
                )
            )
            self.upsamplings.append(DoubleConvGroupNorm(feature_dim * 2, feature_dim, negative_slope, num_groups))

        # Handle weight initialization if provided
        if mean_init is not None:
            import pickle
            with open(mean_init, 'rb') as f:
                loaded_stats_dict = pickle.load(f)
            
            print(f"Loaded Statistics: {loaded_stats_dict}")
            train_y_mean = loaded_stats_dict["train_y_mean"]
            
            # Initialize the last layer's weights and biases
            nn.init.zeros_(self.final.weight)
            nn.init.constant_(self.final.bias, train_y_mean)

    def forward(self, x):
        skip_connections = []

        for downsampling in self.downsamplings:
            x = downsampling(x)
            skip_connections.append(x)
            x = self.pooling(x)

        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]

        for idx, (transpose, upsampling) in enumerate(
            zip(self.transposes, self.upsamplings)
        ):
            x = transpose(x)

            # to handle odd size after pooling
            if x.shape != skip_connections[idx].shape:
                x = TF.resize(x, size=skip_connections[idx].shape[2:])

            x = torch.concat((skip_connections[idx], x), dim=1)
            x = upsampling(x)

        return self.final(x)

# Example usage:
# model = UNET_GroupNorm(in_channels=1, out_channels=1, num_groups=8)
