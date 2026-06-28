from pixell import enmap, utils, curvedsky
import numpy as np
import os
import sys
import math
import healpy as hp
from tqdm import tqdm
import matplotlib.pyplot as plt

# Create output directory
output_dir = "image_pairs"
os.makedirs(output_dir, exist_ok=True)

# Map params (copied from generate_data.py)
nside = 2048
res_arcmin = 2  # Using fixed value as in generate_data.py
stamp_size_pixels = 256
num_pairs = 2000
batch_size = 1000  # Process in batches to save memory

# Setup for image generation
width_degrees = res_arcmin/60 * stamp_size_pixels/2
box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

# Power spectra setup (from generate_data.py)
large_scale_ell = np.arange(0, 199)
small_scale_ell = np.arange(201, 2000)
power_large = large_scale_ell**2
power_small = 2*power_large

# Generate and save the image pairs in batches
small_scales = []
large_scales = []

print(f"Generating {num_pairs} image pairs...")
for batch_idx in tqdm(range(0, num_pairs, batch_size)):
    end_idx = min(batch_idx + batch_size, num_pairs)
    batch_size_actual = end_idx - batch_idx
    
    # Arrays to store this batch
    small_batch = np.zeros((batch_size_actual, stamp_size_pixels, stamp_size_pixels))
    large_batch = np.zeros((batch_size_actual, stamp_size_pixels, stamp_size_pixels))
    
    for i in range(batch_size_actual):
        # Generate the maps from their respective power spectra
        # For small scales - using the power spectrum for small scales
        small_randmap = curvedsky.rand_map(shape, wcs, power_small)
        
        # For large scales - using the power spectrum for large scales
        large_randmap = curvedsky.rand_map(shape, wcs, power_large)
        
        # Store in batch arrays
        small_batch[i] = small_randmap
        large_batch[i] = large_randmap
    
    # Append to full dataset
    small_scales.append(small_batch)
    large_scales.append(large_batch)
    
    # Print progress
    if (batch_idx + batch_size) % 5000 == 0 or (batch_idx + batch_size) >= num_pairs:
        current_count = batch_idx + batch_size
        print(f"Generated {current_count}/{num_pairs} pairs...")

# Final save of complete dataset
print("Saving complete dataset...")
small_scales_array = np.concatenate(small_scales, axis=0)
large_scales_array = np.concatenate(large_scales, axis=0)

small_scales_reshaped = small_scales_array.reshape(-1, 1, stamp_size_pixels, stamp_size_pixels)
large_scales_reshaped = large_scales_array.reshape(-1, 1, stamp_size_pixels, stamp_size_pixels)

np.save(f"{output_dir}/small_scales.npy", small_scales_reshaped)
np.save(f"{output_dir}/large_scales.npy", large_scales_reshaped)

print(np.shape(small_scales_reshaped))
print(np.shape(large_scales_reshaped))
# Plot a few examples
print("Plotting example pairs...")
num_examples = 5
plt.figure(figsize=(15, 6))

for i in range(num_examples):
    # Small scale
    plt.subplot(2, num_examples, i+1)
    plt.imshow(small_scales_array[i], cmap='viridis')
    plt.title(f"Small Scale {i+1}")
    plt.axis('off')
    
    # Large scale
    plt.subplot(2, num_examples, i+num_examples+1)
    plt.imshow(large_scales_array[i], cmap='viridis')
    plt.title(f"Large Scale {i+1}")
    plt.axis('off')

plt.tight_layout()
plt.savefig(f"{output_dir}/example_pairs.png", dpi=300)
plt.close()

print(f"Successfully generated {num_pairs} image pairs.")
print(f"Small scales shape: {small_scales_reshaped.shape}")
print(f"Large scales shape: {large_scales_reshaped.shape}")
print(f"Data saved to {output_dir}/") 