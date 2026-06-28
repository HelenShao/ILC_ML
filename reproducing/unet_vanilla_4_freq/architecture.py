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
import pickle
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

# class DoubleConv(nn.Module):
#     """Double Convolutional block in UNET"""

#     def __init__(self, in_channels, out_channels, negative_slope):
#         super(DoubleConv, self).__init__()
#         self.model = nn.Sequential(
#             nn.Conv2d(
#                 in_channels,
#                 out_channels,
#                 kernel_size=3,
#                 stride=1,
#                 padding=1,
#                 bias=False,
#             ),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(
#                 out_channels,
#                 out_channels,
#                 kernel_size=3,
#                 stride=1,
#                 padding=1,
#                 bias=False,
#             ),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True),
#         )

#     def forward(self, x):
#         return self.model(x)

class SelfAttention(nn.Module):
    def __init__(self, channels):
        super(SelfAttention, self).__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.ln = nn.LayerNorm([channels])
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        size = x.shape[-1]
        x = x.view(-1, self.channels, size * size).swapaxes(1, 2)
        x_ln = self.ln(x)
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)
        attention_value = attention_value + x
        attention_value = self.ff_self(attention_value) + attention_value
        return attention_value.swapaxes(2, 1).view(-1, self.channels, size, size)

# class DoubleConv(nn.Module):
#     def __init__(self, in_channels, out_channels, time_emb_dim=None):
#         super(DoubleConv, self).__init__()
#         self.time_mlp = nn.Linear(time_emb_dim, out_channels) if time_emb_dim else None
        
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
#         self.norm1 = nn.GroupNorm(8, out_channels)
#         self.act1 = nn.SiLU()
        
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
#         self.norm2 = nn.GroupNorm(8, out_channels)
#         self.act2 = nn.SiLU()
        
#         if in_channels != out_channels:
#             self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)
#         else:
#             self.residual = nn.Identity()

#     def forward(self, x, t=None):
#         residual = self.residual(x)
        
#         x = self.conv1(x)
#         x = self.norm1(x)
#         x = self.act1(x)
        
#         if self.time_mlp and t is not None:
#             time_emb = self.act1(self.time_mlp(t))
#             x = x + time_emb.unsqueeze(-1).unsqueeze(-1)
            
#         x = self.conv2(x)
#         x = self.norm2(x)
#         x = self.act2(x)
        
#         return x + residual

class UNET(nn.Module):
    def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512, 1024], negative_slope=0.01, mean_init=None):
        super(UNET, self).__init__()
        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.transposes = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
        self.mean_init = mean_init

        # downward part
        for feature_dim in feature_dims:
            self.downsamplings.append(DoubleConv(in_channels, feature_dim, negative_slope))
            in_channels = feature_dim

        # upward part, reverse feature_dims
        for feature_dim in feature_dims[::-1]:
            self.transposes.append(
                nn.ConvTranspose2d(
                    feature_dim * 2, feature_dim, kernel_size=2, stride=2
                )
            )
            self.upsamplings.append(DoubleConv(feature_dim * 2, feature_dim, negative_slope))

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

# Custom UNet architecture with reduced depth
class LighterUNET(nn.Module):
    def __init__(self, in_channels, out_channels, feature_dims, leaky_relu_slope=0.2, 
                 dropout_rate=0.3, use_batch_norm=True):
        super(LighterUNET, self).__init__()
        
        self.feature_dims = feature_dims
        
        # Encoder
        self.encoder = nn.ModuleList()
        prev_channels = in_channels
        
        for features in feature_dims:
            self.encoder.append(
                nn.Sequential(
                    nn.Conv2d(prev_channels, features, 3, padding=1),
                    nn.BatchNorm2d(features) if use_batch_norm else nn.Identity(),
                    nn.LeakyReLU(leaky_relu_slope, inplace=True),
                    nn.Dropout2d(dropout_rate),
                    nn.Conv2d(features, features, 3, padding=1),
                    nn.BatchNorm2d(features) if use_batch_norm else nn.Identity(),
                    nn.LeakyReLU(leaky_relu_slope, inplace=True)
                )
            )
            prev_channels = features
        
        # Decoder
        self.decoder = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        
        for i in range(len(feature_dims)-1, 0, -1):
            self.upsamples.append(
                nn.ConvTranspose2d(feature_dims[i], feature_dims[i-1], kernel_size=2, stride=2)
            )
            self.decoder.append(
                nn.Sequential(
                    nn.Conv2d(feature_dims[i-1] * 2, feature_dims[i-1], 3, padding=1),
                    nn.BatchNorm2d(feature_dims[i-1]) if use_batch_norm else nn.Identity(),
                    nn.LeakyReLU(leaky_relu_slope, inplace=True),
                    nn.Dropout2d(dropout_rate),
                    nn.Conv2d(feature_dims[i-1], feature_dims[i-1], 3, padding=1),
                    nn.BatchNorm2d(feature_dims[i-1]) if use_batch_norm else nn.Identity(),
                    nn.LeakyReLU(leaky_relu_slope, inplace=True)
                )
            )
        
        # Final output layer
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)
        
        # Initialize weights properly
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Store encoder outputs for skip connections
        skip_connections = []
        
        # Encoder forward pass
        for i, encoder_block in enumerate(self.encoder):
            x = encoder_block(x)
            skip_connections.append(x)
            if i < len(self.encoder) - 1:  # No max pooling after last encoder block
                x = F.max_pool2d(x, 2)
        
        # Decoder forward pass with skip connections
        for i in range(len(self.decoder)):
            # Get the appropriate skip connection (in reverse order)
            skip_idx = len(skip_connections) - i - 2
            
            # Upsample the current features
            x = self.upsamples[i](x)
            
            # Concatenate with skip connection
            x = torch.cat([x, skip_connections[skip_idx]], dim=1)
            
            # Apply decoder block
            x = self.decoder[i](x)
        
        # Final convolution
        x = self.final(x)
        
        return x

class ConditionalUNet(nn.Module):
    def __init__(
        self, 
        in_channels=1, 
        out_channels=1, 
        time_dim=256, 
        features=[64, 128, 256, 512, 1024],
        attention_layers=[2, 3, 4]  # Add attention to deeper layers
    ):
        super(ConditionalUNet, self).__init__()
        self.time_dim = time_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.GELU(),
            nn.Linear(time_dim * 4, time_dim)
        )
        
        # Initial projection
        self.inc = DoubleConv(in_channels * 2, features[0], time_dim)  # *2 for conditional input
        
        # Encoder
        self.downs = nn.ModuleList()
        self.attn_downs = nn.ModuleList()
        in_channels = features[0]
        for idx, feature in enumerate(features[1:]):
            self.downs.append(DoubleConv(in_channels, feature, time_dim))
            if idx in attention_layers:
                self.attn_downs.append(SelfAttention(feature))
            else:
                self.attn_downs.append(nn.Identity())
            in_channels = feature
            
        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, time_dim)
        self.bottleneck_attn = SelfAttention(features[-1] * 2)
        
        # Decoder
        self.ups = nn.ModuleList()
        self.attn_ups = nn.ModuleList()
        features = features[::-1]
        for idx, feature in enumerate(features[1:]):
            self.ups.append(
                nn.Sequential(
                    nn.ConvTranspose2d(features[idx] * 2, feature, kernel_size=2, stride=2),
                    DoubleConv(feature * 2, feature, time_dim)
                )
            )
            if idx in attention_layers:
                self.attn_ups.append(SelfAttention(feature))
            else:
                self.attn_ups.append(nn.Identity())
                
        # Final projection
        self.outc = nn.Conv2d(features[-1], out_channels, kernel_size=1)
        
    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=t.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc
        
    def forward(self, x, condition, t):
        # Combine input and condition
        x = torch.cat([x, condition], dim=1)
        
        # Time embedding
        t = t.unsqueeze(-1).type(torch.float)
        t = self.time_mlp(t)
        
        # Initial conv
        x = self.inc(x, t)
        
        # Encoder
        skip_connections = []
        for down, attn in zip(self.downs, self.attn_downs):
            skip_connections.append(x)
            x = down(x, t)
            x = attn(x)
            x = F.avg_pool2d(x, kernel_size=2)
            
        # Bottleneck
        x = self.bottleneck(x, t)
        x = self.bottleneck_attn(x)
        
        # Decoder
        skip_connections = skip_connections[::-1]
        for up, skip, attn in zip(self.ups, skip_connections, self.attn_ups):
            x = up[0](x)  # Upsample
            x = torch.cat([x, skip], dim=1)
            x = up[1](x, t)  # DoubleConv
            x = attn(x)
            
        return self.outc(x)

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# class UNET(nn.Module):
#     def __init__(self, in_channels, out_channels, feature_dims=[32, 64, 128, 256, 512], negative_slope=0.01):
#         super(UNET, self).__init__()
#         self.downsamplings = nn.ModuleList()
#         self.upsamplings = nn.ModuleList()
#         self.transposes = nn.ModuleList()
#         self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)
#         self.bottleneck = DoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
#         self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)

#         # Efficient batch norm by using fused operations
#         # Handle CUDA/CPU differences
#         bn_eps = 1e-5
#         bn_momentum = 0.1

#         # downward part
#         for feature_dim in feature_dims:
#             self.downsamplings.append(DoubleConv(in_channels, feature_dim, negative_slope))
#             in_channels = feature_dim

#         # upward part, reverse feature_dims
#         for feature_dim in feature_dims[::-1]:
#             self.transposes.append(
#                 nn.ConvTranspose2d(
#                     feature_dim * 2, feature_dim, kernel_size=2, stride=2
#                 )
#             )
#             self.upsamplings.append(DoubleConv(feature_dim * 2, feature_dim, negative_slope))

#     def forward(self, x):
#         skip_connections = []
        
#         # Encoder path
#         for downsampling in self.downsamplings:
#             x = downsampling(x)
#             skip_connections.append(x)
#             x = self.pooling(x)

#         # Bottleneck
#         x = self.bottleneck(x)

#         # Decoder path
#         skip_connections = skip_connections[::-1]
        
#         # Use zip for more efficient iteration
#         for idx, (transpose, upsampling) in enumerate(zip(self.transposes, self.upsamplings)):
#             x = transpose(x)
            
#             skip = skip_connections[idx]
            
#             # Handle size mismatches more efficiently
#             if x.shape[2:] != skip.shape[2:]:
#                 x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

#             # Concatenate along channel dimension
#             x = torch.cat((skip, x), dim=1)
#             x = upsampling(x)

#         return self.final(x)

# Dynamic UNet
class UNET_dynamic(nn.Module):
    def __init__(self, in_channels, out_channels, n_layers=5, base_channels=32, negative_slope=0.01):
        super(UNET_dynamic, self).__init__()
        assert n_layers >= 3, "UNET should have at least 3 layers"

        self.downsamplings = nn.ModuleList()
        self.upsamplings = nn.ModuleList()
        self.transposes = nn.ModuleList()
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=2)

        # Dynamically define feature_dims based on the number of layers
        feature_dims = [base_channels * (2 ** i) for i in range(n_layers)]
        self.bottleneck = DoubleConv(feature_dims[-1], feature_dims[-1] * 2, negative_slope)
        self.final = nn.Conv2d(feature_dims[0], out_channels, kernel_size=1)

        # Encoder (downsampling)
        current_channels = in_channels
        for feature_dim in feature_dims:
            self.downsamplings.append(DoubleConv(current_channels, feature_dim, negative_slope))
            current_channels = feature_dim

        # Decoder (upsampling)
        for feature_dim in reversed(feature_dims):
            self.transposes.append(nn.ConvTranspose2d(feature_dim * 2, feature_dim, kernel_size=2, stride=2))
            self.upsamplings.append(DoubleConv(feature_dim * 2, feature_dim, negative_slope))

    def forward(self, x):
        skip_connections = []

        for downsampling in self.downsamplings:
            x = downsampling(x)
            skip_connections.append(x)
            x = self.pooling(x)

        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]

        for idx, (transpose, upsampling) in enumerate(zip(self.transposes, self.upsamplings)):
            x = transpose(x)

            # Handle size mismatches
            if x.shape != skip_connections[idx].shape:
                x = TF.resize(x, size=skip_connections[idx].shape[2:])

            x = torch.cat((skip_connections[idx], x), dim=1)
            x = upsampling(x)

        return self.final(x)

class LightningUNET(pl.LightningModule):
    def __init__(self, in_channels, out_channels, feature_dims, learning_rate=1e-3):
        super(LightningUNET, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.feature_dims = feature_dims
        self.model = UNET(self.in_channels, self.out_channels, self.feature_dims)
        self.learning_rate = learning_rate
        
        # Example input array needed for visualizing the graph of the network
        self.example_input_array = torch.zeros(1, in_channels, 256, 256, dtype=torch.float32)
        
        # Save hyperparameters for checkpointing
        self.save_hyperparameters()

    def forward(self, x):
        return self.model(x)

    def log_input_images(self, inputs, epoch):
        # Only log every 10 epochs to reduce overhead
        if epoch % 10 != 0:
            return
        
        # Assuming inputs have shape (batch_size, 4, H, W)
        for channel_idx in range(min(4, inputs.shape[1])):
            # Log each channel separately - limit to 4 samples max
            channel_image = inputs[:4, channel_idx, :, :].unsqueeze(1)  # Extract one channel, limit samples
            grid = make_grid(channel_image)  # Create a grid of the channel images
            self.logger.experiment.add_image(f'input_channel_{channel_idx+1}', grid, epoch)

    def log_output_images(self, outputs, targets, epoch):
        # Only log every 10 epochs to reduce overhead
        if epoch % 10 != 0:
            return
            
        # Limit to 4 samples max for efficiency
        output_grid = make_grid(outputs[:4])  # Create grid for output (single-channel)
        self.logger.experiment.add_image('predicted_output', output_grid, epoch)

        target_grid = make_grid(targets[:4])  # Create grid for target (single-channel)
        self.logger.experiment.add_image('target_output', target_grid, epoch)

    def loss_func(self, true, pred_residuals):
        # More efficient implementation
        epsilon = 1e-6
        N = torch.sum(true.abs(), dim=(2, 3)).clamp(min=epsilon)
        pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
        return (pixel_sum/N).mean()

    def evaluate(self, batch, stage=None):
        # x = (batch_size, in_channels, height, width)
        x, y = batch
        pred_residuals = self.forward(x)
        loss = self.loss_func(y, pred_residuals)

        if stage is not None:
            self.log(f"{stage}_loss", loss, prog_bar=True)

    def training_step(self, batch, batch_idx):
        x, y = batch 
        pred_residuals = self.forward(x)
        loss = self.loss_func(y, pred_residuals)
        
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        
        # Only log images occasionally to reduce overhead
        if batch_idx == 0 and self.current_epoch % 10 == 0:  
            self.log_input_images(x, self.current_epoch)
            self.log_output_images(pred_residuals, y, self.current_epoch)
    
        return loss

    def validation_step(self, batch, batch_idx):
        self.evaluate(batch, "val")

    def test_step(self, batch, batch_idx):
        self.evaluate(batch, "test")

    def predict_step(self, batch, batch_idx):
        x, y = batch
        pred_residuals = self.forward(x)
        return pred_residuals

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}

def draw_randn_cmb(input_batch_size):
    """
    Get a batch of random CMB patches. 
    This implementation pre-generates patches and saves them to disk,
    then loads them using memory mapping for efficient access.
    """
    import os
    import numpy as np
    
    # Handle edge case of empty or zero batch size
    if input_batch_size <= 0:
        print(f"Warning: requested CMB batch with size {input_batch_size}, returning empty tensor")
        return torch.zeros((0, 1, 256, 256), dtype=torch.float32)
    
    # Directory to store pre-generated patches
    cache_dir = "/scratch/gpfs/hshao/ILC_ML/cmb_patches_cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    # File to store patches for this batch size
    patch_file = os.path.join(cache_dir, f"cmb_patches_{input_batch_size}.npy")
    
    # Number of patches to pre-generate
    # We'll generate enough for multiple epochs to avoid disk I/O bottlenecks
    batches_per_epoch = 24
    num_epochs_to_cache = 10  # Generate enough for 10 epochs
    total_patches = input_batch_size * batches_per_epoch * num_epochs_to_cache
    
    # Generate patches if they don't exist
    if not os.path.exists(patch_file):
        print(f"Pre-generating {total_patches} CMB patches for {num_epochs_to_cache} epochs...")
        
        # Parameters for patch generation
        res_arcmin = math.ceil(hp.nside2resol(nside, arcmin=True))
        stamp_size_pixels = 256
        pix_size = res_arcmin
        ell_cutoff = 200
        
        # Get shape
        width_degrees = res_arcmin/60 * 256/2
        box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
        shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')
        
        # Retrieve Cl
        theory_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"
        ell, DlTT, DlEE, DlBB, DlTE = np.loadtxt(theory_file, usecols=(0,1,2,3,4), unpack=True)
        ell, DlTT, DlEE, DlBB, DlTE = ell[:lmax+1], DlTT[:lmax+1], DlEE[:lmax+1], DlBB[:lmax+1], DlTE[:lmax+1]
        cl_scaling = ell * (ell + 1) / (2 * np.pi)
        cl_bb = DlBB / cl_scaling
        cl_bb[0] = 0.0
        
        # Pre-allocate array with the right shape
        cmb_patches = np.zeros((total_patches, 1, stamp_size_pixels, stamp_size_pixels), dtype=np.float32)
        
        # Generate patches
        for i in range(total_patches):
            if i % 100 == 0:
                print(f"Generating patch {i+1}/{total_patches}...")
            cmb_draw = curvedsky.rand_map(shape, wcs, cl_bb)
            cmb_map = filter_patch(cmb_draw, pix_size, ell_cutoff, "high_ell")
            cmb_patches[i, 0, :, :] = cmb_map
        
        # Save to disk
        np.save(patch_file, cmb_patches)
        print(f"Saved {total_patches} pre-generated patches to {patch_file}")
    
    # Keep track of which patches we've used
    if not hasattr(draw_randn_cmb, 'current_idx'):
        draw_randn_cmb.current_idx = 0
    
    try:
        # Load the patches using memory mapping (doesn't load the whole file into memory)
        patches = np.load(patch_file, mmap_mode='r')
        
        # Get the next batch
        batch = patches[draw_randn_cmb.current_idx:draw_randn_cmb.current_idx + input_batch_size]
        
        # Update index for next time, loop back to beginning if needed
        draw_randn_cmb.current_idx = (draw_randn_cmb.current_idx + input_batch_size) % len(patches)
        
        return torch.tensor(batch, dtype=torch.float32)
    except Exception as e:
        print(f"Error loading CMB patches: {e}")
        # Fall back to generating random noise with the correct shape
        return torch.randn((input_batch_size, 1, 256, 256), dtype=torch.float32)

# trainer = pl.Trainer(gradient_clip_val=1.0, callbacks=[pl.callbacks.EarlyStopping(monitor="val_loss", patience=5)])

class DDPM(nn.Module):
    def __init__(self, model, T=1000, device=None):
        super(DDPM, self).__init__()
        self.model = model
        self.T = T
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Use cosine schedule for better noise scaling
        def cosine_beta_schedule(timesteps, s=0.008):
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.9999)

        # Calculate noise schedule
        self.register_buffer('betas', cosine_beta_schedule(T))
        self.register_buffer('alphas', 1. - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        
        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - self.alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - self.alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / self.alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / self.alphas_cumprod - 1))

    def forward(self, x, condition):
        """
        Forward diffusion process
        x: input image [B, C, H, W]
        condition: conditioning image [B, C, H, W]
        """
        batch_size = x.shape[0]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        noise = torch.randn_like(x)
        
        # Get noisy image
        x_noisy = self.sqrt_alphas_cumprod[t, None, None, None] * x + \
                  self.sqrt_one_minus_alphas_cumprod[t, None, None, None] * noise
        
        # Get prediction
        noise_pred = self.model(x_noisy, condition, t)
        return noise_pred, noise

    @torch.no_grad()
    def sample(self, condition, device, guide_scale=1.0):
        """
        Sampling with optional classifier-free guidance
        """
        shape = (condition.shape[0], 1, condition.shape[2], condition.shape[3])
        x = torch.randn(shape, device=device)
        
        # Progressively denoise
        for t in reversed(range(self.T)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = self.model(x, condition, t_batch)
            
            # Apply classifier-free guidance if scale > 1
            if guide_scale > 1.0:
                noise_pred_uncond = self.model(x, torch.zeros_like(condition), t_batch)
                noise_pred = noise_pred_uncond + guide_scale * (noise_pred - noise_pred_uncond)
            
            # Get denoised image
            alpha = self.alphas[t]
            alpha_hat = self.alphas_cumprod[t]
            beta = self.betas[t]
            
            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)
                
            x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * noise_pred) + \
                torch.sqrt(beta) * noise
            
        return x