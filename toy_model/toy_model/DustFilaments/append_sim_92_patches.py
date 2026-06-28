#!/usr/bin/env python3
"""
Script to process simulation 92 FITS file and append its patches to existing calibrated_51_100 files.
"""

import os
import numpy as np
import healpy as hp
from astropy.io import fits
import glob
import sys

# Add PartIII-project to the Python path
sys.path.append(os.path.abspath("/scratch/gpfs/hshao/PartIII-Project"))
from cmb_tools_main import *

sys.path.append(os.path.abspath("/scratch/gpfs/hshao/pysm_tests"))

sys.path.append(os.path.abspath("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"))
import data 
sys.path.append('/scratch/gpfs/hshao/projectron/')
import reprojection.reprojector as reprojector

from pixell import enmap, utils, enplot
from pixell import reproject
from reprojection import reprojector
from pixell import enmap,utils,curvedsky,enplot

# Global containers for patches
all_patches_small = []
all_patches_large = []

# Constants
ell_cutoff = 200
lmax = 2000
nside = 1024
res_arcmin = int(hp.nside2resol(nside, arcmin=True))
stamp_size_pixels = 128
taper_width_pixels = 5
pad_width_pixels = 0

def filter_healpy(original_map, cutoff, lmax, filter_dir="high_ell"):
    """Filter a HEALPix map into large or small scales."""
    alm = hp.map2alm(original_map, lmax=lmax)

    # Create a mask in harmonic space
    ell_max = hp.Alm.getlmax(len(alm))
    ell, _ = hp.Alm.getlm(lmax=ell_max)

    # lower modes are masked out
    if filter_dir in ["high_ell", "small_scale"]:
        alm[ell < cutoff] = 0

    # higher modes are masked out
    elif filter_dir in ["low_ell", "large_scale"]:
        alm[ell > cutoff] = 0

    # Convert back to a HEALPix map
    filtered_map = hp.sphtfunc.alm2map(alm, nside=nside)

    return filtered_map

def process_sim_92_fits_file(filepath):
    """Process simulation 92 FITS file and extract patches."""
    print(f"\n{'='*80}")
    print(f"Processing simulation 92: {os.path.basename(filepath)}")
    print(f"{'='*80}")
    
    try:
        TQU_maps = hp.read_map(filepath, field=(0,1,2))
        
        # Get basic information
        nside = hp.get_nside(TQU_maps[0])
        npix = hp.nside2npix(nside)
        if nside*2 < 2000:
            lmax = nside*2
        else:
            lmax=2000
        print(f"\nBasic Information:")
        print(f"Nside: {nside}")
        print(f"Number of pixels: {npix}")
        print(f"lmax: {lmax}")
        
        # 1. Compute alms using healpy
        print("Computing alms...")
        almT, almE, almB = hp.map2alm(TQU_maps, lmax=lmax, pol=True)
        
        # 2. Generate B map
        print("Generating B map...")
        B_map = hp.alm2map(almB, nside=nside)
        
        # 3. Filter the map into large and small scales
        print("Filtering maps into large and small scales...")
        cmb_small = filter_healpy(B_map, ell_cutoff, lmax, filter_dir="high_ell")
        cmb_large = filter_healpy(B_map, ell_cutoff, lmax, filter_dir="low_ell")
        
        # 4. Project each map to patches
        print("Projecting maps to patches...")
        
        # Set up CAR projection parameters
        nside = hp.get_nside(TQU_maps[0])
        print(f"Nside: {nside}")
        print(f"Number of pixels: {npix}")

        if nside*2 < 2000:
            lmax = nside*2
        else:
            lmax=2000

        print("lmax: ", lmax)

        res_arcmin = int(hp.nside2resol(nside, arcmin=True))
        stamp_size_pixels = 128
        taper_width_pixels = 5
        pad_width_pixels = 0

        shape, wcs = enmap.fullsky_geometry(res=res_arcmin * utils.arcmin)
        pix_size = res_arcmin

        print(res_arcmin)
        print(hp.nside2resol(nside, arcmin=True))
        print(wcs)
        
        # Initialize reprojector
        reproj = reprojector.reprojection(
            res=res_arcmin,
            stamp_side=stamp_size_pixels,
            taper_width=taper_width_pixels,
            pad_width=pad_width_pixels,
            verbose=True,
        )
        
        # Generate grid
        xgrid = reproj.get_xgrid()
        
        # Car projection for large scale
        print("Projecting large scale map...")
        cmb_large_car = reproject.healpix2map(cmb_large, shape, wcs)
        
        # Divide the CAR map into patches
        patches_cmb_large = reproj.projectToPatches(cmb_large_car, order=3)
        
        # Car projection for small scales
        print("Projecting small scale map...")
        cmb_small_car = reproject.healpix2map(cmb_small, shape, wcs)
        
        # Divide the CAR map into patches
        patches_cmb_small = reproj.projectToPatches(cmb_small_car, order=3)
        
        # 5. Iterate through patches and append to containers
        print("Extracting patches...")
        
        # Process small scale patches
        count_small = 0
        for i in range(1, patches_cmb_small.shape[0] - 1):  
            for j in range(patches_cmb_small.shape[1]):  
                image_small = patches_cmb_small[i, j] 
                if not np.any(image_small):
                    print(f"  Skipping null patch at row {i}, column {j}.")
                    continue
                all_patches_small.append(image_small)
                count_small += 1
        
        count_large = 0
        # Process patches, excluding first and last row
        for i in range(1, patches_cmb_large.shape[0] - 1):  
            for j in range(patches_cmb_large.shape[1]):  
                image_large = patches_cmb_large[i, j] 
                if not np.any(image_large):
                    print(f"  Skipping null patch at row {i}, column {j}.")
                    continue
                all_patches_large.append(image_large)
                count_large += 1
        
        print(f"Small scale patches count: {count_small}")
        print(f"Large scale patches count: {count_large}")
        
        # Check if patches count is 1280 for both small and large patches
        if count_small != 1280 or count_large != 1280:
            print(f"WARNING: Expected 1280 patches, got {count_small} small and {count_large} large")
            # Record to text file
            with open("patch_count_errors.txt", "a") as f:
                f.write(f"Sim 92: {os.path.basename(filepath)} - Small: {count_small}, Large: {count_large}\n")
        
        print(f"Small scale patches shape: {np.array(all_patches_small).shape}")
        print(f"Large scale patches shape: {np.array(all_patches_large).shape}")
        print(f"Completed processing: {os.path.basename(filepath)}")
                
    except Exception as e:
        print(f"Error processing file {filepath}: {e}")

def find_sim_92_fits_file(base_dir):
    """Find simulation 92 FITS file."""
    all_files = []
    
    # Look for sim_92_* directories
    subdirs = glob.glob(os.path.join(base_dir, "sim_92_*"))
    
    print(f"Found {len(subdirs)} subdirectories for simulation 92")
    
    for subdir in subdirs:
        # Look for FITS files in each subdirectory
        fits_files = glob.glob(os.path.join(subdir, "*.fits"))
        if fits_files:
            all_files.extend(fits_files)
            print(f"  {os.path.basename(subdir)}: {len(fits_files)} FITS files")
        else:
            print(f"Warning: No FITS files found in {subdir}")
    
    return sorted(all_files)

def main():
    """Main function to process simulation 92 and append to existing files."""
    
    # Directory containing the subdirectories with FITS files
    data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/test_output"
    
    # Find simulation 92 FITS file
    sim_92_files = find_sim_92_fits_file(data_dir)
    
    if not sim_92_files:
        print("No simulation 92 FITS files found!")
        return
    
    print(f"\nFound {len(sim_92_files)} simulation 92 FITS files to process")
    for f in sim_92_files:
        print(f"  {os.path.basename(f)}")
    
    # Process simulation 92 file
    for filepath in sim_92_files:
        process_sim_92_fits_file(filepath)
    
    # Convert to numpy arrays
    sim_92_patches_small = np.array(all_patches_small)
    sim_92_patches_large = np.array(all_patches_large)
    
    print(f"\nSimulation 92 patches shapes:")
    print(f"Small scale: {sim_92_patches_small.shape}")
    print(f"Large scale: {sim_92_patches_large.shape}")
    
    # Load existing files and append new data
    output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    existing_small_path = os.path.join(output_dir, "calibrated_51_100_all_patches_small.npy")
    existing_large_path = os.path.join(output_dir, "calibrated_51_100_all_patches_large.npy")
    
    if os.path.exists(existing_small_path) and os.path.exists(existing_large_path):
        print("\nLoading existing patch files...")
        existing_small = np.load(existing_small_path)
        existing_large = np.load(existing_large_path)
        
        print(f"Existing small scale patches shape: {existing_small.shape}")
        print(f"Existing large scale patches shape: {existing_large.shape}")
        
        # Concatenate existing and new data
        combined_small = np.concatenate([existing_small, sim_92_patches_small], axis=0)
        combined_large = np.concatenate([existing_large, sim_92_patches_large], axis=0)
        
        print(f"Combined small scale patches shape: {combined_small.shape}")
        print(f"Combined large scale patches shape: {combined_large.shape}")
        
        # Save the combined arrays
        np.save(existing_small_path, combined_small)
        np.save(existing_large_path, combined_large)
        
        print(f"Appended simulation 92 patches to existing files")
    else:
        print("Existing patch files not found!")
        return
    
    print(f"\n{'='*80}")
    print("SIMULATION 92 APPENDED SUCCESSFULLY!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main() 