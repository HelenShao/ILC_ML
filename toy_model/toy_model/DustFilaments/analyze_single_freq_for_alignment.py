#!/usr/bin/env python3
"""
Script to process single-frequency DustFilaments FITS files and extract patches for alignment verification.
This script processes files at a single frequency and saves both small and large scale patches
to compare with previously processed data.

Usage:
    python analyze_single_freq_for_alignment.py --sim_num SIM_NUM --freq FREQ
    
Example:
    python analyze_single_freq_for_alignment.py --sim_num 1 --freq 220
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
res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes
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

        res_arcmin = int(hp.nside2resol(nside, arcmin=True)) # nside resolution in arcminutes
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
        
        print(f"Small scale patches count: {count_small}")
        print(f"Large scale patches count: {count_large}")
        print(f"Total small scale patches: {len(all_patches_small)}")
        print(f"Total large scale patches: {len(all_patches_large)}")
        print(f"Completed processing: {os.path.basename(filepath)}")
                
    except Exception as e:
        print(f"Error processing file {filepath}: {e}")

def find_fits_file_for_simulation(base_dir, sim_num, frequency):
    """Find FITS file for specific simulation and frequency."""
    # Look for the specific simulation directory
    sim_dir_pattern = f"sim_{sim_num}_pop*"
    sim_dirs = glob.glob(os.path.join(base_dir, sim_dir_pattern))
    
    if not sim_dirs:
        print(f"Error: No directory found for simulation {sim_num}")
        return None
    
    if len(sim_dirs) > 1:
        print(f"Warning: Multiple directories found for simulation {sim_num}: {sim_dirs}")
        # Use the first one
        sim_dir = sim_dirs[0]
    else:
        sim_dir = sim_dirs[0]
    
    print(f"Found simulation directory: {os.path.basename(sim_dir)}")
    
    # Look for FITS file with the specified frequency
    freq_pattern = f"*_f{frequency}p0.fits"
    fits_files = glob.glob(os.path.join(sim_dir, freq_pattern))
    
    if not fits_files:
        print(f"Error: No {frequency} GHz FITS file found in {sim_dir}")
        return None
    
    if len(fits_files) > 1:
        print(f"Warning: Multiple {frequency} GHz files found: {fits_files}")
        # Use the first one
        fits_file = fits_files[0]
    else:
        fits_file = fits_files[0]
    
    print(f"Found FITS file: {os.path.basename(fits_file)}")
    return fits_file

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Process single-frequency DustFilaments FITS file for alignment verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_single_freq_for_alignment.py --sim_num 1 --freq 220
  python analyze_single_freq_for_alignment.py --sim_num 5 --freq 95
        """
    )
    
    parser.add_argument(
        '--sim_num', 
        type=int, 
        required=True,
        help='Simulation number to process'
    )
    
    parser.add_argument(
        '--freq', 
        type=int, 
        required=True,
        help='Frequency to process (e.g., 95, 145, 220, 270)'
    )
    
    return parser.parse_args()

def main():
    """Main function to process single-frequency DustFilaments file."""
    # Parse command line arguments
    args = parse_arguments()
    
    print(f"\n{'='*80}")
    print(f"Processing simulation {args.sim_num} at {args.freq} GHz for alignment verification")
    print(f"{'='*80}")
    
    # Directory containing the subdirectories with FITS files
    data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/multi_freq_output"
    
    # Find the specific FITS file
    fits_file = find_fits_file_for_simulation(data_dir, args.sim_num, args.freq)
    
    if fits_file is None:
        print("Error: Could not find the specified FITS file")
        sys.exit(1)
    
    print(f"\nProcessing file: {os.path.basename(fits_file)}")
    
    # Process the file
    process_fits_file(fits_file, 1, 1)
    
    # Convert to numpy arrays
    print(f"\n{'='*80}")
    print("Processing results")
    print(f"{'='*80}")
    
    all_patches_small_array = np.array(all_patches_small)
    all_patches_large_array = np.array(all_patches_large)
    
    print(f"Small scale patches shape: {all_patches_small_array.shape}")
    print(f"Large scale patches shape: {all_patches_large_array.shape}")
    
    # Save the arrays
    print(f"\n{'='*80}")
    print("Saving results")
    print(f"{'='*80}")
    
    output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save with descriptive names
    small_file = os.path.join(output_dir, f'test_sim{args.sim_num}_freq{args.freq}_small_patches.npy')
    large_file = os.path.join(output_dir, f'test_sim{args.sim_num}_freq{args.freq}_large_patches.npy')
    
    np.save(small_file, all_patches_small_array)
    np.save(large_file, all_patches_large_array)
    
    print(f"Saved small scale patches: {small_file}")
    print(f"Saved large scale patches: {large_file}")
    print(f"Small patches shape: {all_patches_small_array.shape}")
    print(f"Large patches shape: {all_patches_large_array.shape}")
    
    print(f"\n{'='*80}")
    print("ALIGNMENT VERIFICATION INSTRUCTIONS")
    print(f"{'='*80}")
    print("Now you can compare these patches with your existing data:")
    print(f"1. Load the test patches: {small_file} and {large_file}")
    print("2. Load your existing patches from /tigress/hshao/DustFilaments_data/concatenated_patches/")
    print(f"3. Compare the first {all_patches_small_array.shape[0]} patches from each")
    print("4. They should be identical if alignment is correct!")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
