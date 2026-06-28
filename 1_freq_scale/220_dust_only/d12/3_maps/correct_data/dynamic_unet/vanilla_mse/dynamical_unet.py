import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchmetrics.functional import accuracy, f1_score
import torch_optimizer as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
import math 
import healpy as hp
import sys, os
import numpy as np
from pixell import enmap, utils, curvedsky

# ===========================================================================
# Add the path of 'folder1' to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(files_dir))

import data
import common_vars
from common_vars import *

# for per-patch power spectrumUNET
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
from cmb_tools_main import *

# Define patch parameters
res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
stamp_size_pixels = 256 # int(10 * 60 / res_arcmin)  # Pixels in 10 degrees
pad_width_pixels = 0   # No additional padding
# ===========================================================================

class UNET(nn.Module):
    def __init__(self, in_channels, out_channels, feature_dims, negative_slope=0.01, mean_init=None):
        super(UNET, self).__init__()
        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.transposes = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
        self.mean_init = mean_init
        self.feature_dims = feature_dims  # Store feature_dims for reference in forward pass

        # downward part
        in_ch = in_channels
        for feature_dim in feature_dims:
            self.downsamplings.append(DoubleConv(in_ch, feature_dim, negative_slope))
            in_ch = feature_dim

        # upward part, build transposes and upsamplings
        reversed_features = feature_dims[::-1]
        for i in range(len(reversed_features)):
            # For transpose: from bottleneck or previous upsampling output to current level
            if i == 0:
                # First transpose: from bottleneck (feature_dim[-1]*2) to feature_dim[-1]
                self.transposes.append(
                    nn.ConvTranspose2d(
                        reversed_features[i] * 2, reversed_features[i], kernel_size=2, stride=2
                    )
                )
            else:
                # Subsequent transposes: from previous level to current level
                self.transposes.append(
                    nn.ConvTranspose2d(
                        reversed_features[i-1], reversed_features[i], kernel_size=2, stride=2
                    )
                )
            
            # For upsampling: concatenate skip connection (feature_dim) with transposed (feature_dim)
            # Input channels are doubled due to concatenation
            self.upsamplings.append(DoubleConv(reversed_features[i] * 2, reversed_features[i], negative_slope))

        if mean_init is not None:
            # Load train data mean and std
            pickle_file_path = self.mean_init 

            with open(pickle_file_path, 'rb') as f:
                loaded_stats_dict = pickle.load(f)
            
            print(f"Loaded Statistics: {loaded_stats_dict}")
            
            # Unpack values from stats_dict
            train_x_mean = loaded_stats_dict["train_x_mean"]
            train_x_std = loaded_stats_dict["train_x_std"]
            train_y_mean = loaded_stats_dict["train_y_mean"]
            train_y_std = loaded_stats_dict["train_y_std"]
  
            # Initialize the last layer's weights and biases
            nn.init.zeros_(self.final.weight)  # Initialize weights to 0
            nn.init.constant_(self.final.bias, train_y_mean)  # Initialize bias to train_y_mean

    def forward(self, x):
        skip_connections = []

        # Downsampling path
        for downsampling in self.downsamplings:
            x = downsampling(x)
            skip_connections.append(x)
            x = self.pooling(x)

        # Bottleneck
        x = self.bottleneck(x)
        
        # Reverse skip connections for upsampling path
        skip_connections = skip_connections[::-1]

        # Upsampling path
        for idx, (transpose, upsampling) in enumerate(zip(self.transposes, self.upsamplings)):
            x = transpose(x)

            # Handle any size mismatches (e.g., due to odd dimensions)
            if x.shape != skip_connections[idx].shape:
                x = TF.resize(x, size=skip_connections[idx].shape[2:])

            # Concatenate with skip connection
            concat_skip = torch.cat((skip_connections[idx], x), dim=1)
            x = upsampling(concat_skip)

        return self.final(x)

class DoubleConv(nn.Module):

    """Double Convolutional block in UNET with LeakyReLU"""

    def __init__(self, in_channels, out_channels, negative_slope=0.01):
        super(DoubleConv, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),  # Changed to LeakyReLU
            
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),  # Changed to LeakyReLU
        )

    def forward(self, x):
        return self.model(x)