#!/usr/bin/env python3
"""
Generate a single primary CMB B-mode patch for ILC analysis.
This patch will be added to all frequency channels to create realistic observations.
"""

import healpy as hp
import numpy as np
import math
import time
import sys
import os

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

sys.path.append('/scratch/gpfs/hshao/projectron/')
import reprojection.reprojector as reprojector

from pixell import enmap, utils, enplot
from pixell import reproject
from reprojection import reprojector
from pixell import utils, curvedsky, enplot

def generate_primary_cmb_patch(res_arcmin, theory_cl, stamp_size_pixels, seed=42):
    """Generate a single primary CMB B-mode patch."""
    # Define box parameters
    width_degrees = res_arcmin/60 * stamp_size_pixels/2
    pix_size = res_arcmin
    box = np.array([[-width_degrees, width_degrees], [width_degrees, -width_degrees]]) * utils.degree
    shape, wcs = enmap.geometry(pos=box, res=res_arcmin * utils.arcmin, proj='car')

    # Generate random CMB B-mode map in patch
    np.random.seed(seed)
    cmb_patch = curvedsky.rand_map(shape, wcs, theory_cl)
    
    return cmb_patch

def main():
    """Generate and save a single primary CMB B-mode patch."""
    print("="*80)
    print("GENERATING PRIMARY CMB B-MODE PATCH")
    print("="*80)
    
    # Map parameters (matching your dust filament analysis)
    nside = 1024
    res_arcmin = int(hp.nside2resol(nside, arcmin=True))
    stamp_size_pixels = 128
    lmax = 2000 if nside*2 >= 2000 else nside*2
    
    print(f"Map parameters:")
    print(f"  Nside: {nside}")
    print(f"  Resolution: {res_arcmin} arcmin")
    print(f"  Patch size: {stamp_size_pixels}x{stamp_size_pixels} pixels")
    print(f"  lmax: {lmax}")
    
    # Load theory power spectrum
    theory_file = "/scratch/gpfs/hshao/pysm_tests/CAMB_fiducial_cosmo_scalCls.dat"
    print(f"Loading theory file: {theory_file}")
    
    ell, DlTT, DlEE, DlBB, DlTE = np.loadtxt(theory_file, usecols=(0,1,2,3,4), unpack=True)
    ell, DlTT, DlEE, DlBB, DlTE = ell[:lmax+1], DlTT[:lmax+1], DlEE[:lmax+1], DlBB[:lmax+1], DlTE[:lmax+1]
    cl_scaling = ell * (ell + 1) / (2 * np.pi)
    
    # Compute C_ell values for B-mode
    cl_bb = DlBB / cl_scaling
    cl_bb[0] = 0.0  # Set monopole to zero
    
    print(f"Theory spectrum loaded: {len(cl_bb)} multipoles")
    print(f"B-mode power spectrum range: [{cl_bb[2:].min():.2e}, {cl_bb[2:].max():.2e}]")
    
    # Generate the primary CMB patch
    print(f"\nGenerating primary CMB B-mode patch...")
    start_time = time.time()
    
    cmb_patch = generate_primary_cmb_patch(res_arcmin, cl_bb, stamp_size_pixels, seed=42)
    
    generation_time = time.time() - start_time
    print(f"Patch generated in {generation_time:.3f} seconds")
    
    # Convert to float32 for consistency with your data
    cmb_patch = cmb_patch.astype(np.float32)
    
    print(f"Patch shape: {cmb_patch.shape}")
    print(f"Patch statistics:")
    print(f"  Min: {cmb_patch.min():.2e}")
    print(f"  Max: {cmb_patch.max():.2e}")
    print(f"  Mean: {cmb_patch.mean():.2e}")
    print(f"  Std: {cmb_patch.std():.2e}")
    
    # Save the patch
    output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "primary_cmb_bmode_patch.npy")
    np.save(output_file, cmb_patch)
    
    print(f"\n{'='*80}")
    print("PRIMARY CMB PATCH SAVED")
    print(f"{'='*80}")
    print(f"Saved to: {output_file}")
    print(f"File size: {os.path.getsize(output_file) / (1024**2):.2f} MB")
    print(f"Shape: {cmb_patch.shape}")
    print(f"Data type: {cmb_patch.dtype}")
    
    print(f"\nThis patch will be added to all frequency channels for ILC analysis.")
    print(f"Keep this file constant for all future analyses!")

if __name__ == "__main__":
    main()
