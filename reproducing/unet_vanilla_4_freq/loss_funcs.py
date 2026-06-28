import numpy as np
import torch
import pickle
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, ModuleList
import sys, os

# Add the path of 'folder1' to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(files_dir))

import architecture
import data
import common_vars
from common_vars import *

# for per-patch power spectrum
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
from cmb_tools_main import *

# Define patch parameters
res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
stamp_size_pixels = 256 # int(10 * 60 / res_arcmin)  # Pixels in 10 degrees
pad_width_pixels = 0   # No additional padding

# ================================================================================================================================
# MSE loss
# in train/valid loop: loss = loss_funcs.loss_func(true, pred)

# def mse_loss(true, pred):
#         """
#         More efficient implementation of MSE loss with normalization
#         Args:
#             true: Target tensor of shape [B, C, H, W]
#             pred: Predicted tensor of shape [B, C, H, W]
#         Returns:
#             Scalar loss value
#         """
#         epsilon = 1e-6
#         # Use builtin functions and more efficient operations
#         # Sum along spatial dimensions only
#         N = torch.sum(torch.abs(true), dim=(2, 3)).clamp(min=epsilon)
#         pixel_sum = torch.sum((true - pred)**2, dim=(2, 3))
#         # Divide by N and take mean for each batch sample
#         per_sample_loss = torch.sum(pixel_sum / N, dim=1)
#         # Return mean loss across batch
#         return per_sample_loss.mean()

def mse_loss(true, pred):
    epsilon = 1e-6
    N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon
    pixel_sum = torch.sum((true - pred)**2, dim=(2,3))
    per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
    mean_loss = per_sample_loss.mean()  # Average across the batch
    
    # Print values in scientific notation
    # print(f"N: ", N[:,0])
    # print(f"pixel_sum: {pixel_sum[:,0]}")
    # print(f"per_sample_loss: {per_sample_loss}")
    
    return mean_loss

def vanilla_mse_loss(predicted, target):
    """
    Computes the Mean Squared Error (MSE) loss between predicted and true images.

    Args:
        predicted (torch.Tensor): The predicted image tensor.
        target (torch.Tensor): The ground truth image tensor.

    Returns:
        torch.Tensor: The computed MSE loss.
    """
    return F.mse_loss(predicted, target)

def wmse_loss(true, pred):
    N = torch.sum(true**2, dim=(2, 3))
    pixel_sum = torch.sum((true - pred)**2, dim=(2,3))
    per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
    mean_loss = per_sample_loss.mean()  # Average across the batch
    
    # Print values in scientific notation
    # print(f"N: ", N[:,0])
    # print(f"pixel_sum: {pixel_sum[:,0]}")
    # print(f"per_sample_loss: {per_sample_loss}")
    
    return mean_loss

# ================================================================================================================================
# |1-r| loss
    
def loss_func_corr_0(true, pred, delta_ell=50, ell_cutoff=200, 
                       res_arcmin=res_arcmin, stamp_size_pixels=stamp_size_pixels):
    
        """
        predicted: (B, C, H, W) - Predicted patches
        truth: (B, C, H, W) - Ground truth patches
        """
    
        # Take [0] index to get rid of channel dim
        pred = pred.detach().cpu().numpy()[0]
        true = true.detach().cpu().numpy()[0] 
    
        batch_size = pred.shape[0]  # Number of patches in the batch
        loss_values = []
    
        for i in range(batch_size):
            # Compute normalized cross-correlation (r)
            # pred[i] = one patch in batch
            print(pred[i].shape)
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred[i], 
                                                true[i], 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                               )
        
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred[i], 
                                                    pred[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
    
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(true[i], 
                                                    true[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
            
            normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
    
            # Mean over the 2nd, 3rd, and 4th bins (0th mode has artificial signal?)
            mean_over_bins = np.mean(normalized_cross_ps[1:4])
    
            # Convert to PyTorch tensor with requires_grad=True
            loss_values.append(torch.tensor(mean_over_bins, dtype=torch.float32, requires_grad=True))
    
        # Compute mean loss over all patches in the batch
        r = torch.mean(torch.stack(loss_values))
        final_loss = torch.abs(r - 1)
    
        return final_loss

# ================================================================================================================================
# (C^XY - C^XX)^2

def loss_func_corr_1(true, pred, delta_ell=50, ell_cutoff=200, 
                       res_arcmin=res_arcmin, stamp_size_pixels=stamp_size_pixels):
    
        """
        predicted: (B, C, H, W) - Predicted patches
        truth: (B, C, H, W) - Ground truth patches
        """
    
        # Take [0] index to get rid of channel dim
        pred = pred.detach().cpu().numpy()[0]
        true = true.detach().cpu().numpy()[0] 
    
        batch_size = pred.shape[0]  # Number of patches in the batch
        loss_values = []
    
        for i in range(batch_size):
            # Compute normalized cross-correlation (r)
            # pred[i] = one patch in batch
            print(pred[i].shape)
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred[i], 
                                                true[i], 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                               )
        
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred[i], 
                                                    pred[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
    
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(true[i], 
                                                    true[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
            
            normalized_cross_ps = (cl_pred_X_true-cl_true_true)**2 / np.sqrt(cl_true_true*cl_pred_pred)
    
            # Mean over the 2nd, 3rd, and 4th bins (0th mode has artificial signal?)
            mean_over_bins = np.mean(normalized_cross_ps[1:4])
    
            # Convert to PyTorch tensor with requires_grad=True
            loss_values.append(torch.tensor(mean_over_bins, dtype=torch.float32, requires_grad=True))
    
        # Compute mean loss over all patches in the batch
        r = torch.mean(torch.stack(loss_values))
        final_loss = r
    
        return final_loss
    
# ================================================================================================================================
# Lambda*(C^XY - C^XX)^2 + Mean((C^pred – C^true)^2)

def loss_func_corr_2(true, pred, l1_coeff, delta_ell=50, ell_cutoff=200, 
                       res_arcmin=res_arcmin, stamp_size_pixels=stamp_size_pixels):
    
        """
        predicted: (B, C, H, W) - Predicted patches
        truth: (B, C, H, W) - Ground truth patches
        l1_coeff: hyperparam, tuned with optuna
        """
    
        # Take [0] index to get rid of channel dim
        pred = pred.detach().cpu().numpy()[0]
        true = true.detach().cpu().numpy()[0] 
    
        batch_size = pred.shape[0]  # Number of patches in the batch
        loss_values = []
    
        for i in range(batch_size):
            # Compute normalized cross-correlation (r)
            # pred[i] = one patch in batch
            print(pred[i].shape)
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred[i], 
                                                true[i], 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                               )
        
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred[i], 
                                                    pred[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
    
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(true[i], 
                                                    true[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
            
            L1 = (cl_pred_X_true - cl_true_true)**2 # Encourages correlation between true and pred
            L2 = (cl_true_true   - cl_pred_pred)**2 # Encourages pred to have similar stats to truth
            normalized_cross_ps = (l1_coeff* L1 + L2)/ np.sqrt(cl_true_true*cl_pred_pred)
    
            # Mean over the 2nd, 3rd, and 4th bins (0th mode has artificial signal?)
            mean_over_bins = np.mean(normalized_cross_ps[1:4])
    
            # Convert to PyTorch tensor with requires_grad=True
            loss_values.append(torch.tensor(mean_over_bins, dtype=torch.float32, requires_grad=True))
    
        # Compute mean loss over all patches in the batch
        r = torch.mean(torch.stack(loss_values))
        final_loss = r
    
        return final_loss