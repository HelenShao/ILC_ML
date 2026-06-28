import healpy as hp
from healpy.rotator import Rotator
import numpy as np
import torch
import pickle
import math
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
import pysm3
import pysm3.units as u
import warnings
warnings.filterwarnings("ignore")
import sys, os
import random
start_time = time.time()

# Add PartIII-project to the Python path
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/PartIII-Project"))
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/pysm_tests"))
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model"))
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"))
import data 

# Custom imports
from common_imports import *
from cmb_tools_main import *
import architecture
import common_vars
from common_vars import *
from functions import *
from single_model_evaluate import norm_stats_dict

sys.path.append('/scratch/gpfs/hshao/projectron/')
import reprojection.reprojector as reprojector

from pixell import enmap, utils, enplot
from pixell import reproject
from reprojection import reprojector
from pixell import utils, curvedsky,enplot

# Misc
mode = 'Tensor'
seed = 4
np.random.seed(seed)
unit = r"$\mu K$"
mollview_min=-10 # mollview colorbar
mollview_max=10
fg_exp_num = 1        # F.G experiment number

# Map params
nside = 1024 # Set the resolution
res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
stamp_size_pixels = 128 # int(10 * 60 / res_arcmin)  # Pixels in 10 degrees
taper_width_pixels = 5  # Choose 5 pixels as taper width
pad_width_pixels = 0   # No additional padding

# Define the multipole range you want to keep
lmin = 0
if nside*2 < 2000:
    lmax = nside*2
else:
    lmax=2000
N_freq = 2
N_constraints = 1 # 1 constraint on weights' sum for ILC/HILC

bILC_frac = 0.05
ell_hp = np.arange(lmax+1)
cl_scaling_hp = ell_hp * (ell_hp + 1) / (2 * np.pi)

# Given a fractional bILC bias tolerance, compute num modes to use per band
#delta_ell = int(np.abs(N_constraints-N_freq)/bILC_frac)
delta_ell = 50 # comment this if want to use optimized value
N_ell_bands = int(lmax / delta_ell) # Number of ell bins to use

# Instrument beam (apply externally using hp.smoothing instead of fwhm=True, Gaussian model)
# Depends on frequency channel used (see table 1 in Fiona's HILC paper) (converted arcmin to radians)
SO_beams   = np.array([2.2, 1.4, 1.0, 0.9])
beams_fwhm = SO_beams * np.pi/(60*180)
null_beams = np.pi/beams_fwhm

common_fwhm   = 0.9  * np.pi/(60*180)
null_common_beam_ells = 2*np.pi/common_fwhm

# Instrumental noise params
SO_noise = np.array([5.8, 6.3, 15, 37]) # muK arcmin

#white_noise_eps = 2.3e-5 # (K arcmin)^2 (Planck) (in pixel space. nside = 2048, pixel res = 1.72 ->  2.3e−5 K arcmin / 1.72 arcmin = 1.33e-5 K)
white_noise_eps_1 = 0.00021 # K arcmin, 70 GHz
white_noise_eps_2 = 7.74e-5 # K arcmin, 100 GHz

# Directory name
fg_exp_num = 1        # F.G experiment number
bias_exp_num = 1      # Bias tolerance experiment number
directory = f'./cmb_random_draw'
check_mkdir(directory)

def generate_rand_map(res_arcmin, theory_cl, stamp_size_pixels, seed=42):
    # Define box parameters
    width_degrees = res_arcmin/60 * stamp_size_pixels/2
    pix_size = res_arcmin
    box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
    shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

    # Design power spectrum and draw rand map in patch
    np.random.seed(seed)
    # ells = np.arange(lmax)[2:]
    # powerspectrum = 1/ells**2
    rand_map = curvedsky.rand_map(shape, wcs, theory_cl)

    return rand_map

theory_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"  # Your existing CAMB output file
ell, DlTT, DlEE, DlBB, DlTE = np.loadtxt(theory_file, usecols=(0,1,2,3,4), unpack=True)
ell, DlTT, DlEE, DlBB, DlTE = ell[:lmax+1], DlTT[:lmax+1], DlEE[:lmax+1], DlBB[:lmax+1], DlTE[:lmax+1]
cl_scaling = ell * (ell + 1) / (2 * np.pi)

# Compute C_ell values
cl_tt = DlTT / cl_scaling
cl_ee = DlEE / cl_scaling
cl_bb = DlBB / cl_scaling
cl_te = DlTE / cl_scaling

# Set the first two elements of each array to 0
cl_tt[0] = 0.0
cl_ee[0] = 0.0
cl_bb[0] = 0.0
cl_te[0] = 0.0

nside=1024
res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes, fiona's paper: 0.9 arcmin per pixel
stamp_size_pixels = 128 # int(7 * 60 / res_arcmin)  # Pixels in ~7 degrees
print("pixel resolution: ", res_arcmin)
pix_size = res_arcmin

# First, test timing for a single patch
print("Testing generation speed...")
test_start = time.time()
test_patch = generate_rand_map(res_arcmin, cl_bb, stamp_size_pixels, seed=42)
single_patch_time = time.time() - test_start
print(f"Single patch generation time: {single_patch_time:.3f} seconds")

# Estimate total time for different numbers of patches
num_patches = 192000
estimated_total_time = num_patches * single_patch_time
estimated_hours = estimated_total_time / 3600
estimated_minutes = estimated_total_time / 60

print(f"\nTime estimates:")
print(f"  1,000 patches: {1000 * single_patch_time / 60:.1f} minutes")
print(f"  10,000 patches: {10000 * single_patch_time / 60:.1f} minutes")
print(f"  50,000 patches: {50000 * single_patch_time / 3600:.1f} hours")
print(f"  192,000 patches: {estimated_hours:.1f} hours ({estimated_minutes:.0f} minutes)")

print(f"\nGenerating {num_patches} CMB patches...")

# Pre-allocate array for all patches
all_patches = np.zeros((num_patches, stamp_size_pixels, stamp_size_pixels), dtype=np.float32)

# Generate patches efficiently - reduce batch size and optimize
batch_size = 100  # Smaller batches for better memory management
num_batches = num_patches // batch_size

# Check if we should reduce the number for testing
if num_patches > 10000:
    print(f"WARNING: {num_patches} patches will take a very long time!")
    print("Consider reducing to 10,000-50,000 patches for testing first.")
    response = input("Continue with full generation? (y/n): ")
    if response.lower() != 'y':
        num_patches = 10000
        print(f"Reducing to {num_patches} patches for testing...")
        all_patches = np.zeros((num_patches, stamp_size_pixels, stamp_size_pixels), dtype=np.float32)
        num_batches = num_patches // batch_size

start_time = time.time()
for batch_idx in tqdm(range(num_batches), desc="Generating batches"):
    batch_start_time = time.time()
    start_idx = batch_idx * batch_size
    
    # Generate batch of patches with different seeds
    for i in range(batch_size):
        patch_idx = start_idx + i
        # Use different seed for each patch to ensure independence
        seed = patch_idx + 42  # Add offset to avoid seed=0
        patch = generate_rand_map(res_arcmin, cl_bb, stamp_size_pixels, seed=seed)
        all_patches[patch_idx] = patch.astype(np.float32)
    
    # Print progress every 10 batches for more frequent updates
    if (batch_idx + 1) % 10 == 0:
        batch_time = time.time() - batch_start_time
        elapsed = time.time() - start_time
        patches_done = (batch_idx + 1) * batch_size
        rate = patches_done / elapsed
        eta = (num_patches - patches_done) / rate / 60  # ETA in minutes
        print(f"Batch {batch_idx+1}/{num_batches}: {patches_done}/{num_patches} patches ({rate:.1f} patches/sec, ETA: {eta:.1f} min)")

# Handle any remaining patches
remaining = num_patches % batch_size
if remaining > 0:
    start_idx = num_batches * batch_size
    for i in range(remaining):
        patch_idx = start_idx + i
        seed = patch_idx + 42
        patch = generate_rand_map(res_arcmin, cl_bb, stamp_size_pixels, seed=seed)
        all_patches[patch_idx] = patch.astype(np.float32)

total_time = time.time() - start_time
print(f"Generated {num_patches} patches in {total_time:.1f} seconds ({num_patches/total_time:.1f} patches/sec)")

# Save to numpy file
output_file = f"{directory}/cmb_bb_patches_{num_patches}_{stamp_size_pixels}x{stamp_size_pixels}_nside{nside}.npy"
print(f"Saving patches to: {output_file}")
np.save(output_file, all_patches)

print(f"Successfully saved {num_patches} CMB BB patches")
print(f"Patch shape: {all_patches.shape}")
print(f"File size: {os.path.getsize(output_file) / (1024**3):.2f} GB")
print(f"Patch statistics: min={all_patches.min():.2e}, max={all_patches.max():.2e}, std={all_patches.std():.2e}")

# Test: load one patch and verify
test_patch = all_patches[0]
print(f"Sample patch shape: {test_patch.shape}")
print(f"Sample patch range: [{test_patch.min():.2e}, {test_patch.max():.2e}]")