#!/usr/bin/env python3
"""
Script to analyze calibrated DustFilaments FITS files and extract patches for small and large scale CMB.
Processes files from subdirectories sim_i_k where i is specified by command line arguments.

Usage:
    python analyze_calibrated_dust_filaments_cli.py --start_sim START --end_sim END [--test_mode]
    
Example:
    python analyze_calibrated_dust_filaments_cli.py --start_sim 1 --end_sim 50
    python analyze_calibrated_dust_filaments_cli.py --start_sim 51 --end_sim 100 --test_mode
"""

import os
import numpy as np
import healpy as hp
from astropy.io import fits
import glob
import sys
import argparse
from tqdm import tqdm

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
        for i in range(1, patches_cmb_small.shape[0] - 1):  
            for j in range(patches_cmb_small.shape[1]):  
                image_small = patches_cmb_small[i, j] 
                if not np.any(image_small):
                    print(f"  Skipping null patch at row {i}, column {j}.")
                    continue
                all_patches_small.append(image_small)
        
        # Process patches, excluding first and last row
        for i in range(1, patches_cmb_large.shape[0] - 1):  
            for j in range(patches_cmb_large.shape[1]):  
                image_large = patches_cmb_large[i, j] 
                if not np.any(image_large):
                    print(f"  Skipping null patch at row {i}, column {j}.")
                    continue
                all_patches_large.append(image_large)
        
        print(f"Added {len([p for p in patches_cmb_small.flatten() if np.any(p)])} small scale patches")
        print(f"Added {len([p for p in patches_cmb_large.flatten() if np.any(p)])} large scale patches")
        print(f"Completed processing: {os.path.basename(filepath)}")
                
    except Exception as e:
        print(f"Error processing file {filepath}: {e}")

def find_all_fits_files(base_dir, start_sim, end_sim):
    """Find all FITS files in subdirectories matching sim_*_pop* pattern for specified simulation range."""
    all_files = []
    
    # Get all subdirectories that match the pattern sim_*_pop* for specified simulation range
    subdirs = glob.glob(os.path.join(base_dir, "sim_*_pop*"))
    
    # Filter to only include simulations in the specified range
    filtered_subdirs = []
    for subdir in subdirs:
        # Extract simulation number from directory name
        dirname = os.path.basename(subdir)
        if dirname.startswith("sim_"):
            try:
                # Extract the number after "sim_"
                sim_num = int(dirname.split("_")[1])
                if start_sim <= sim_num <= end_sim:
                    filtered_subdirs.append(subdir)
            except (ValueError, IndexError):
                # Skip directories that don't match the expected pattern
                continue
    
    print(f"Found {len(filtered_subdirs)} subdirectories for simulations {start_sim}-{end_sim}")
    
    for subdir in filtered_subdirs:
        # Look for FITS files in each subdirectory
        fits_files = glob.glob(os.path.join(subdir, "*.fits"))
        if fits_files:
            all_files.extend(fits_files)
        else:
            print(f"Warning: No FITS files found in {subdir}")
    
    return sorted(all_files)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Process calibrated DustFilaments FITS files for specified simulation range",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_calibrated_dust_filaments_cli.py --start_sim 0 --end_sim 50
  python analyze_calibrated_dust_filaments_cli.py --start_sim 51 --end_sim 100 --test_mode
  python analyze_calibrated_dust_filaments_cli.py --start_sim 101 --end_sim 150 --test_mode
        """
    )
    
    parser.add_argument(
        '--start_sim', 
        type=int, 
        required=True,
        help='Starting simulation number (inclusive)'
    )
    
    parser.add_argument(
        '--end_sim', 
        type=int, 
        required=True,
        help='Ending simulation number (inclusive)'
    )
    
    parser.add_argument(
        '--test_mode', 
        action='store_true',
        help='Run in test mode (process only first 2 files)'
    )
    
    return parser.parse_args()

def main():
    """Main function to process all calibrated DustFilaments files."""
    # Parse command line arguments
    args = parse_arguments()
    
    # Validate arguments
    if args.start_sim < 0:
        print("Error: start_sim must be non-negative")
        sys.exit(1)
    
    if args.end_sim < args.start_sim:
        print("Error: end_sim must be greater than or equal to start_sim")
        sys.exit(1)
    
    # Set test mode based on command line argument
    TEST_MODE = args.test_mode
    
    print(f"\n{'='*80}")
    print(f"Processing simulations {args.start_sim} to {args.end_sim}")
    if TEST_MODE:
        print("TEST MODE: Processing only first 2 files")
    else:
        print("FULL MODE: Processing all files")
    print(f"{'='*80}")
    
    # Directory containing the subdirectories with FITS files
    data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/test_output"
    
    # Find all FITS files in subdirectories for the specified range
    all_files = find_all_fits_files(data_dir, args.start_sim, args.end_sim)
    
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
        output_prefix = f"test_sim{args.start_sim}-{args.end_sim}_calibrated_"
    else:
        print(f"\n{'='*80}")
        print("FULL MODE: Processing all files")
        print(f"{'='*80}")
        files_to_process = all_files
        output_prefix = f"sim{args.start_sim}-{args.end_sim}_calibrated_"
    
    print(f"Files to be processed:")
    for f in files_to_process:
        print(f"  {os.path.basename(f)}")
    
    # Process each file with tqdm progress bar
    print(f"\nStarting processing of {len(files_to_process)} files...")
    for i, filepath in enumerate(tqdm(files_to_process, desc="Processing FITS files", unit="file")):
        process_fits_file(filepath, i+1, len(files_to_process))
    
    # 6. Convert to numpy arrays and print shapes
    print(f"\n{'='*80}")
    print("Processing results")
    print(f"{'='*80}")
    
    # Convert to numpy arrays
    all_patches_small_array = np.array(all_patches_small)
    all_patches_large_array = np.array(all_patches_large)
    
    # Print shapes
    print(f"Small scale patches shape: {all_patches_small_array.shape}")
    print(f"Large scale patches shape: {all_patches_large_array.shape}")
    
    # 7. Compute global pixel statistics
    print(f"\n{'='*80}")
    print("Computing global pixel statistics")
    print(f"{'='*80}")
    
    # Use new data for statistics
    print("Computing statistics on processed data...")
    small_stats = compute_global_statistics(all_patches_small_array, "small")
    large_stats = compute_global_statistics(all_patches_large_array, "large")
    
    print(f"\nStatistics computed for simulations {args.start_sim}-{args.end_sim}")
    
    if TEST_MODE:
        print(f"\n{'='*80}")
        print("TEST MODE COMPLETED SUCCESSFULLY!")
        print("To run the full dataset, remove the --test_mode flag")
        print(f"{'='*80}")
    else:
        print(f"\n{'='*80}")
        print(f"FULL DATASET PROCESSING COMPLETED FOR SIMULATIONS {args.start_sim}-{args.end_sim}!")
        print(f"{'='*80}")

if __name__ == "__main__":
    main() 