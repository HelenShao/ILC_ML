import torch
import numpy as np

def denormalize_data(small_scales, large_scales):
    """
    Denormalize both small and large scale data back to their original distributions.
    
    Args:
        small_scales: Normalized small scale data (input)
        large_scales: Normalized large scale data (target)
        
    Returns:
        Tuple of (denormalized_small_scales, denormalized_large_scales)
    """
    # Small scale statistics
    small_mean = -0.00104
    small_std = 1.4125
    
    # Large scale statistics
    large_mean = 1.3464
    large_std = 6.7060
    
    # Convert to tensor if numpy array
    is_numpy = isinstance(small_scales, np.ndarray)
    if is_numpy:
        small_scales = torch.from_numpy(small_scales)
        large_scales = torch.from_numpy(large_scales)
    
    # Denormalize small scales
    denormalized_small = small_scales * small_std + small_mean
    
    # Denormalize large scales
    denormalized_large = large_scales * large_std + large_mean
    
    # Convert back to numpy if input was numpy
    if is_numpy:
        denormalized_small = denormalized_small.numpy()
        denormalized_large = denormalized_large.numpy()
    
    return denormalized_small, denormalized_large 