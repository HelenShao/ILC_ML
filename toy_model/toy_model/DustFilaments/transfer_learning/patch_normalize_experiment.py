#!/usr/bin/env python3
"""
Patch-level normalization experiment for transfer learning.
This addresses the dynamic range differences found in your analysis.
"""

import numpy as np
import torch

def patch_normalize(patches):
    """
    Normalize each patch individually to have zero mean and unit variance.
    This addresses the dynamic range differences between datasets.
    
    Args:
        patches: torch tensor of shape (N, C, H, W)
    
    Returns:
        normalized_patches: torch tensor of same shape
    """
    normalized_patches = torch.zeros_like(patches)
    
    for i in range(patches.shape[0]):
        patch = patches[i]
        
        # Compute patch-level statistics
        patch_mean = torch.mean(patch)
        patch_std = torch.std(patch)
        
        # Normalize this patch
        if patch_std > 1e-8:  # Avoid division by zero
            normalized_patches[i] = (patch - patch_mean) / patch_std
        else:
            normalized_patches[i] = patch - patch_mean
            
    return normalized_patches

def mixed_normalization(patches, global_weight=0.3, patch_weight=0.7):
    """
    Combine global and patch-level normalization.
    
    Args:
        patches: torch tensor of shape (N, C, H, W)
        global_weight: weight for global normalization
        patch_weight: weight for patch normalization
    """
    # Global normalization (current approach)
    global_mean = torch.mean(patches)
    global_std = torch.std(patches)
    global_norm = (patches - global_mean) / (global_std + 1e-8)
    
    # Patch-level normalization
    patch_norm = patch_normalize(patches)
    
    # Weighted combination
    mixed_norm = global_weight * global_norm + patch_weight * patch_norm
    
    return mixed_norm

# Example usage in your training loop:
# normalized_input = patch_normalize(input_batch)
# normalized_target = patch_normalize(target_batch)
