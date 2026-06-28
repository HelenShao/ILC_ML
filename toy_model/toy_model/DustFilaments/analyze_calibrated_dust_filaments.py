#!/usr/bin/env python3
"""
Script to analyze calibrated DustFilaments FITS files and extract patches for small and large scale CMB.
Processes files from subdirectories sim_i_k where i ranges from X to Y and k is a random population seed.
"""

import os
import numpy as np
import healpy as hp
from astropy.io import fits
import glob
import sys
import argparse
from tqdm import tqdm

# TEST MODE: Set to False to process all files, True to process only first 2 files
TEST_MODE = False

# Parse command line arguments
parser = argparse.ArgumentParser(description='Process DustFilaments simulations for a specified range')
parser.add_argument('start_sim', type=int, help='Starting simulation number (X)')
parser.add_argument('end_sim', type=int, help='Ending simulation number (Y)')
args = parser.parse_args()

# Extract simulation range from command line arguments
START_SIM = args.start_sim
END_SIM = args.end_sim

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
ell_cutoff = 200  # Set this constant at beginning of script
lmax = 2000
nside = 1024
res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes, fiona's paper: 0.9 arcmin per pixel
stamp_size_pixels = 128
taper_width_pixels = 5
pad_width_pixels = 0   # No additional padding

def filter_healpy(original_map, cutoff, lmax, filter_dir="high_ell"):
    """Filter a HEALPix map into large or small scales."""
    alm = hp.map2alm(original_map, lmax=lmax)

    # Create a mask in harmonic space
    ell_max = hp.Alm.getlmax(len(alm))  # Get lmax from alm length
    ell, _ = hp.Alm.getlm(lmax=ell_max)  # Get ell values

    # lower modes are masked out
    if filter_dir in ["high_ell", "small_scale"]:
        alm[ell < cutoff] = 0

    # higher modes are masked out
    elif filter_dir in ["low_ell", "large_scale"]:
        alm[ell > cutoff] = 0

    # Convert back to a HEALPix map
    filtered_map = hp.sphtfunc.alm2map(alm, nside=nside)

    return filtered_map

def compute_global_statistics(patches_array, scale_type):
    """Compute global pixel statistics across all patches."""
    print(f"\nComputing global statistics for {scale_type} scale patches...")
    
    # Flatten all patches to get all pixels
    all_pixels = patches_array.flatten()
    
    # Compute global statistics
    global_mean = np.mean(all_pixels)
    global_std = np.std(all_pixels)
    global_min = np.min(all_pixels)
    global_max = np.max(all_pixels)
    
    print(f"Global {scale_type} scale statistics:")
    print(f"Mean: {global_mean:.2e}")
    print(f"Std: {global_std:.2e}")
    print(f"Min: {global_min:.2e}")
    print(f"Max: {global_max:.2e}")
    print(f"Total number of pixels: {len(all_pixels):,}")
    
    return {
        'mean': global_mean,
        'std': global_std,
        'min': global_min,
        'max': global_max,
        'total_pixels': len(all_pixels)
    }

def process_fits_file(filepath, file_index, total_files):
    """Process a single FITS file and extract patches."""
    print(f"\n{'='*80}")
    print(f"Processing file {file_index}/{total_files}: {os.path.basename(filepath)}")
    print(f"{'='*80}")
    
    try:
        TQU_maps = hp.read_map(filepath, field=(0,1,2))  # Read T, Q, U maps
        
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
        B_map = hp.alm2map(almB, nside=nside)  # B-mode map
        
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

        # Define the multipole range you want to keep
        if nside*2 < 2000:
            lmax = nside*2
        else:
            lmax=2000

        print("lmax: ", lmax)

        res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes, fiona's paper: 0.9 arcmin per pixel
        stamp_size_pixels = 128 # int(7 * 60 / res_arcmin)  # Pixels in ~7 degrees
        taper_width_pixels = 5  # Choose 5 pixels as taper width
        pad_width_pixels = 0   # No additional padding

        shape, wcs = enmap.fullsky_geometry(res=res_arcmin * utils.arcmin)
        pix_size = res_arcmin

        print(res_arcmin)
        print(hp.nside2resol(nside, arcmin=True))
        print(wcs)
        
        # Initialize reprojector
        reproj = reprojector.reprojection(
            res=res_arcmin,                   # Resolution in arcminutes
            stamp_side=stamp_size_pixels,     # Patch size in pixels (10 degrees)
            taper_width=taper_width_pixels,   # Taper width in pixels
            pad_width=pad_width_pixels,       # Padding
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
        
        print(f"Small scale patches count at {file_index}: {count_small}")
        print(f"Large scale patches count at {file_index}: {count_large}")
        
        # Check if patches count is 1280 for both small and large patches
        if count_small != 1280 or count_large != 1280:
            print(f"WARNING: Expected 1280 patches, got {count_small} small and {count_large} large")
            # Record to text file
            with open("patch_count_errors.txt", "a") as f:
                f.write(f"File {file_index}: {os.path.basename(filepath)} - Small: {count_small}, Large: {count_large}\n")
        
        print(f"Total small scale patches at {file_index}: {np.array(all_patches_small).shape}")
        print(f"Total large scale patches at {file_index}: {np.array(all_patches_large).shape}")
        print(f"Completed processing: {os.path.basename(filepath)}")
                
    except Exception as e:
        print(f"Error processing file {filepath}: {e}")

def find_all_fits_files(base_dir):
    """Find all FITS files in subdirectories matching sim_*_pop* pattern for simulations X-Y."""
    all_files = []
    
    # Get all subdirectories that match the pattern sim_*_pop* for simulations X-Y
    subdirs = glob.glob(os.path.join(base_dir, "sim_*_pop*"))
    
    # Filter to only include simulations X-Y
    filtered_subdirs = []
    found_sim_nums = []
    for subdir in subdirs:
        # Extract simulation number from directory name
        dirname = os.path.basename(subdir)
        if dirname.startswith("sim_"):
            try:
                # Extract the number after "sim_"
                sim_num = int(dirname.split("_")[1])
                if START_SIM <= sim_num <= END_SIM:
                    filtered_subdirs.append(subdir)
                    found_sim_nums.append(sim_num)
            except (ValueError, IndexError):
                # Skip directories that don't match the expected pattern
                continue
    
    # Debug: Check for missing simulation numbers
    expected_sims = list(range(START_SIM, END_SIM + 1))
    missing_sims = [sim for sim in expected_sims if sim not in found_sim_nums]
    if missing_sims:
        print(f"WARNING: Missing simulation directories for: {missing_sims}")
    else:
        print(f"All expected simulations {START_SIM}-{END_SIM} found")
    
    print(f"Found {len(filtered_subdirs)} subdirectories for simulations {START_SIM}-{END_SIM}")
    
    # Debug: Print all found subdirectories
    print("Found subdirectories:")
    for subdir in sorted(filtered_subdirs):
        print(f"  {os.path.basename(subdir)}")
    
    for subdir in filtered_subdirs:
        # Look for FITS files in each subdirectory
        fits_files = glob.glob(os.path.join(subdir, "*.fits"))
        if fits_files:
            all_files.extend(fits_files)
            print(f"  {os.path.basename(subdir)}: {len(fits_files)} FITS files")
        else:
            print(f"Warning: No FITS files found in {subdir}")
    
    print(f"Total FITS files found: {len(all_files)}")
    return sorted(all_files)

def main():
    """Main function to process all calibrated DustFilaments files."""
    # Directory containing the subdirectories with FITS files
    data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/test_output"
    
    # Find all FITS files in subdirectories
    all_files = find_all_fits_files(data_dir)
    
    print(f"\nFound {len(all_files)} FITS files to process")
    print("Files to be processed:")
    for f in all_files:
        print(f"  {os.path.basename(f)}")
    
    # Choose files to process based on TEST_MODE
    if TEST_MODE:
        print(f"\n{'='*80}")
        print("TEST MODE: Processing only first 2 files")
        print(f"{'='*80}")
        files_to_process = all_files[:2]
        output_prefix = f"test_calibrated_{START_SIM}_{END_SIM}_"
    else:
        print(f"\n{'='*80}")
        print(f"FULL MODE: Processing simulations {START_SIM}-{END_SIM}")
        print(f"{'='*80}")
        files_to_process = all_files
        output_prefix = f"calibrated_{START_SIM}_{END_SIM}_"
    
    print(f"Files to be processed:")
    for f in files_to_process:
        print(f"  {os.path.basename(f)}")
    
    # Process each file with tqdm progress bar
    print(f"\nStarting processing of {len(files_to_process)} files...")
    for i, filepath in enumerate(tqdm(files_to_process, desc="Processing FITS files", unit="file")):
        process_fits_file(filepath, i+1, len(files_to_process))
    
    # 6. Save the containers as numpy files
    print(f"\n{'='*80}")
    print("Saving results")
    print(f"{'='*80}")
    
    # Convert to numpy arrays
    all_patches_small_array = np.array(all_patches_small)
    all_patches_large_array = np.array(all_patches_large)
    
    # Print shapes
    print(f"New small scale patches shape: {all_patches_small_array.shape}")
    print(f"New large scale patches shape: {all_patches_large_array.shape}")
    
    # Save the arrays in the specified directory
    output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load existing files and append new data
    small_file_path = os.path.join(output_dir, f'{output_prefix}all_patches_small.npy')
    large_file_path = os.path.join(output_dir, f'{output_prefix}all_patches_large.npy')
    
    # Check if existing files exist and load them
    if os.path.exists(small_file_path) and os.path.exists(large_file_path):
        print("Loading existing patch files...")
        existing_small = np.load(small_file_path)
        existing_large = np.load(large_file_path)
        
        print(f"Existing small scale patches shape: {existing_small.shape}")
        print(f"Existing large scale patches shape: {existing_large.shape}")
        
        # Concatenate existing and new data
        combined_small = np.concatenate([existing_small, all_patches_small_array], axis=0)
        combined_large = np.concatenate([existing_large, all_patches_large_array], axis=0)
        
        print(f"Combined small scale patches shape: {combined_small.shape}")
        print(f"Combined large scale patches shape: {combined_large.shape}")
        
        # Save the combined arrays
        np.save(small_file_path, combined_small)
        np.save(large_file_path, combined_large)
        
        print(f"Appended new data to existing {output_prefix}all_patches_small.npy and {output_prefix}all_patches_large.npy")
    else:
        print("No existing patch files found. Creating new files...")
        np.save(small_file_path, all_patches_small_array)
        np.save(large_file_path, all_patches_large_array)
        print(f"Created new {output_prefix}all_patches_small.npy and {output_prefix}all_patches_large.npy")
    
    print(f"Files saved in {output_dir}")
    
    # 7. Compute global pixel statistics
    print(f"\n{'='*80}")
    print("Computing global pixel statistics")
    print(f"{'='*80}")
    
    # Use combined data for statistics if it exists, otherwise use new data only
    if os.path.exists(small_file_path) and os.path.exists(large_file_path):
        # Load the combined data for statistics
        combined_small = np.load(small_file_path)
        combined_large = np.load(large_file_path)
        
        print("Computing statistics on combined dataset (existing + new data)...")
        small_stats = compute_global_statistics(combined_small, "small")
        large_stats = compute_global_statistics(combined_large, "large")
    else:
        # Use only new data for statistics
        print("Computing statistics on new data only...")
        small_stats = compute_global_statistics(all_patches_small_array, "small")
        large_stats = compute_global_statistics(all_patches_large_array, "large")
    
    # Save statistics to .npz file
    np.savez(os.path.join(output_dir, f'{output_prefix}global_pixel_statistics.npz'), 
             small_scale_stats=small_stats,
             large_scale_stats=large_stats)
    
    print(f"\nSaved {output_prefix}global_pixel_statistics.npz in {output_dir}")
    
    if TEST_MODE:
        print(f"\n{'='*80}")
        print("TEST MODE COMPLETED SUCCESSFULLY!")
        print("To run the full dataset, set TEST_MODE = False at the top of the script")
        print(f"{'='*80}")
    else:
        print(f"\n{'='*80}")
        print(f"FULL DATASET PROCESSING COMPLETED for simulations {START_SIM}-{END_SIM}!")
        print(f"{'='*80}")

if __name__ == "__main__":
    main() 