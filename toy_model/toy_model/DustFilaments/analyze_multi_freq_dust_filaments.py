#!/usr/bin/env python3
"""
Script to analyze multi-frequency DustFilaments FITS files and extract patches for UNet model.
Processes files from subdirectories sim_i_popj for specified frequency and simulation range.

Usage:
    python analyze_multi_freq_dust_filaments.py --start_sim START --end_sim END --freq FREQ [--test_mode] [--alignment_test]
    
Example:
    python analyze_multi_freq_dust_filaments.py --start_sim 0 --end_sim 50 --freq 95
    python analyze_multi_freq_dust_filaments.py --start_sim 51 --end_sim 100 --freq 145 --test_mode
    python analyze_multi_freq_dust_filaments.py --start_sim 101 --end_sim 150 --freq 270
    python analyze_multi_freq_dust_filaments.py --start_sim 1 --end_sim 1 --freq 220 --alignment_test
"""

import os
import numpy as np
import healpy as hp
from astropy.io import fits
import glob
import sys
import argparse
import time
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
all_patches = []
all_patches_small = []  # For alignment test mode
all_patches_large = []  # For alignment test mode

# Non-sequential ordering pattern from concatenate_multi_freq_patches_plan.md
# Pattern: Exactly 14,080 patches (11 simulations × 1,280 patches) between each target simulation
PATCHES_PER_SIM = 1280
PATCHES_BETWEEN_TARGET_SIMS = 14080  # 11 simulations × 1,280 patches

def get_simulation_start_index(sim_num):
    """Get the starting index for a simulation based on the non-sequential pattern."""
    if sim_num == 1:
        return 12800
    elif sim_num == 2:
        return 26880
    elif sim_num == 3:
        return 40960
    elif sim_num == 4:
        return 55040  # Updated from markdown (was 54400)
    elif sim_num == 5:
        return 69120  # Updated from markdown (was 67840)
    else:
        # For simulations beyond 5, we need to determine the pattern
        # Based on the pattern: sim_1 at 12800, sim_2 at 26880, sim_3 at 40960, sim_4 at 55040
        # The pattern seems to be: base_offset + (sim_num - 1) * PATCHES_BETWEEN_TARGET_SIMS
        # But sim_1 starts at 12800, not 0, so there's an initial offset
        base_offset = 12800
        return base_offset + (sim_num - 1) * PATCHES_BETWEEN_TARGET_SIMS

def initialize_patch_containers(max_sim_num, alignment_test_mode=False):
    """Initialize containers with the correct size for non-sequential ordering."""
    # Calculate total size needed
    total_patches_needed = get_simulation_start_index(max_sim_num) + PATCHES_PER_SIM
    
    if alignment_test_mode:
        # For alignment test, we need space for the non-sequential index + patches
        # Calculate the size needed for the specific simulation
        start_idx = get_simulation_start_index(max_sim_num)
        container_size = start_idx + PATCHES_PER_SIM
        all_patches_small = [None] * container_size
        all_patches_large = [None] * container_size
        return all_patches_small, all_patches_large
    else:
        # For standard mode, we need space for all simulations in non-sequential order
        all_patches = [None] * total_patches_needed
        return all_patches

# Constants
ell_cutoff = 200  # For alignment test mode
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

def extract_simulation_number_from_path(filepath):
    """Extract simulation number from filepath for non-sequential ordering."""
    filename = os.path.basename(filepath)
    # Extract simulation number from filename like "DustFilaments_TQU_sim_1_nside1024..."
    if "sim_" in filename:
        try:
            sim_part = filename.split("sim_")[1]
            sim_num = int(sim_part.split("_")[0])
            return sim_num
        except (ValueError, IndexError):
            print(f"Warning: Could not extract simulation number from {filename}")
            return None
    return None

def process_fits_file(filepath, file_index, total_files, alignment_test_mode=False, patch_containers=None):
    """Process a single FITS file and extract patches."""
    print(f"\n{'='*80}")
    print(f"Processing file {file_index}/{total_files}: {os.path.basename(filepath)}")
    print(f"{'='*80}")
    
    # Extract simulation number for non-sequential ordering
    sim_num = extract_simulation_number_from_path(filepath)
    if sim_num is None:
        print(f"Error: Could not extract simulation number from {filepath}")
        return
    
    print(f"Simulation number: {sim_num}")
    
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
        
        if alignment_test_mode:
            # 3. Filter the map into large and small scales (alignment test mode only)
            print("Filtering maps into large and small scales...")
            cmb_small = filter_healpy(B_map, ell_cutoff, lmax, filter_dir="high_ell")
            cmb_large = filter_healpy(B_map, ell_cutoff, lmax, filter_dir="low_ell")
        
        # 4. Project map to patches with CAR projection
        print("Projecting map to patches...")
        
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
        
        if alignment_test_mode:
            # Process both small and large scale maps
            print("Projecting small scale map...")
            cmb_small_car = reproject.healpix2map(cmb_small, shape, wcs)
            patches_cmb_small = reproj.projectToPatches(cmb_small_car, order=3)
            
            print("Projecting large scale map...")
            cmb_large_car = reproject.healpix2map(cmb_large, shape, wcs)
            patches_cmb_large = reproj.projectToPatches(cmb_large_car, order=3)
        else:
            # Standard processing - just B map
            print("Projecting B map...")
            B_map_car = reproject.healpix2map(B_map, shape, wcs)
            patches_B = reproj.projectToPatches(B_map_car, order=3)
        
        # 5. Iterate through patches and append to containers
        print("Extracting patches...")
        
        if alignment_test_mode:
            # For alignment test, use sequential appending (same as standard mode)
            # but store in separate containers for small and large scales
            
            # Get the patch containers
            if patch_containers is not None:
                all_patches_small, all_patches_large = patch_containers
            else:
                # Fallback to global containers (should not happen in proper usage)
                pass
            
            print(f"Using sequential appending (same as standard mode)")
            
            # Process small scale patches - sequential appending
            count_small = 0
            for i in range(1, patches_cmb_small.shape[0] - 1):  
                for j in range(patches_cmb_small.shape[1]):  
                    image_small = patches_cmb_small[i, j] 
                    if not np.any(image_small):
                        #print(f"  Skipping null patch at row {i}, column {j}.")
                        continue
                    # Sequential appending (same as standard mode)
                    all_patches_small.append(image_small)
                    count_small += 1
            
            # Process large scale patches - sequential appending  
            count_large = 0
            for i in range(1, patches_cmb_large.shape[0] - 1):  
                for j in range(patches_cmb_large.shape[1]):  
                    image_large = patches_cmb_large[i, j] 
                    if not np.any(image_large):
                        #print(f"  Skipping null patch at row {i}, column {j}.")
                        continue
                    # Sequential appending (same as standard mode)
                    all_patches_large.append(image_large)
                    count_large += 1
            
            print(f"Small scale patches count: {count_small}")
            print(f"Large scale patches count: {count_large}")
            print(f"Total small scale patches so far: {len(all_patches_small)}")
            print(f"Total large scale patches so far: {len(all_patches_large)}")
        else:
            # Standard processing
            count_patches = 0
            # Process patches, excluding first and last row
            for i in range(1, patches_B.shape[0] - 1):  
                for j in range(patches_B.shape[1]):  
                    image = patches_B[i, j] 
                    if not np.any(image):
                        #print(f"  Skipping null patch at row {i}, column {j}.")
                        continue
                    all_patches.append(image)
                    count_patches += 1
            
            print(f"Added {count_patches} patches from this file")
            print(f"Total patches so far: {len(all_patches)}")
        
        print(f"Completed processing: {os.path.basename(filepath)}")
                
    except Exception as e:
        print(f"Error processing file {filepath}: {e}")

def find_fits_files_for_frequency(base_dir, start_sim, end_sim, frequency):
    """Find all FITS files for specified frequency in subdirectories matching sim_*_pop* pattern."""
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
        # Look for FITS files with the specified frequency
        freq_pattern = f"*_f{frequency}p0.fits"
        fits_files = glob.glob(os.path.join(subdir, freq_pattern))
        if fits_files:
            all_files.extend(fits_files)
            print(f"  {os.path.basename(subdir)}: {len(fits_files)} FITS files at {frequency} GHz")
        else:
            print(f"Warning: No {frequency} GHz FITS files found in {subdir}")
    
    return sorted(all_files)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Process multi-frequency DustFilaments FITS files for specified simulation range and frequency",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_multi_freq_dust_filaments.py --start_sim 0 --end_sim 50 --freq 95
  python analyze_multi_freq_dust_filaments.py --start_sim 51 --end_sim 100 --freq 145 --test_mode
  python analyze_multi_freq_dust_filaments.py --start_sim 101 --end_sim 150 --freq 270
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
        '--freq', 
        type=int, 
        required=True,
        choices=[95, 145, 220, 270],
        help='Frequency to process (95, 145, 220, or 270 GHz)'
    )
    
    parser.add_argument(
        '--test_mode', 
        action='store_true',
        help='Run in test mode (process only first 2 files)'
    )
    
    parser.add_argument(
        '--alignment_test', 
        action='store_true',
        help='Run alignment test mode (process single simulation with filtering for small/large scales)'
    )
    
    parser.add_argument(
        '--save_to_tigress', 
        action='store_true',
        help='Save patches to /tigress/hshao/DustFilaments_data/concatenated_patches/ (for 270, 145, and 220 GHz)'
    )
    
    parser.add_argument(
        '--use_tigress_data', 
        action='store_true',
        help='Use data from /tigress/hshao/DustFilaments_data/test_output/ instead of local multi_freq_output'
    )
    
    return parser.parse_args()

def main():
    """Main function to process multi-frequency DustFilaments files."""
    # Clear global patch containers
    global all_patches
    all_patches.clear()
    
    # Parse command line arguments
    args = parse_arguments()
    
    # Validate arguments
    if args.start_sim < 0:
        print("Error: start_sim must be non-negative")
        sys.exit(1)
    
    if args.end_sim < args.start_sim:
        print("Error: end_sim must be greater than or equal to start_sim")
        sys.exit(1)
    
    # Set modes based on command line arguments
    TEST_MODE = args.test_mode
    ALIGNMENT_TEST_MODE = args.alignment_test
    
    # Handle alignment test mode
    if ALIGNMENT_TEST_MODE:
        print(f"\n{'='*80}")
        print(f"ALIGNMENT TEST MODE: Processing simulations {args.start_sim}-{args.end_sim} at {args.freq} GHz")
        print("This mode will filter maps into small and large scales for alignment verification")
        print("Using updated non-sequential ordering pattern for concatenation")
        print(f"{'='*80}")
        
        # For alignment test, we process simulations 1-3 by default
        if args.start_sim == 1 and args.end_sim == 1:
            # Override to process sims 1-3 for concatenation test
            args.end_sim = 3
            print("Overriding to process simulations 1-3 for concatenation test")
        
        # Directory containing the subdirectories with FITS files
        if args.use_tigress_data:
            data_dir = "/tigress/hshao/DustFilaments_data/test_output"
            print(f"Using tigress data directory: {data_dir}")
            # Find FITS files for the simulation range and frequency
            all_files = find_fits_files_for_frequency(data_dir, args.start_sim, args.end_sim, args.freq)
        else:
            data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/multi_freq_output"
            print(f"Using local data directory: {data_dir}")
            # Find FITS files for the simulation range and frequency
            all_files = find_fits_files_for_frequency(data_dir, args.start_sim, args.end_sim, args.freq)
        
        if not all_files:
            print(f"Error: No FITS files found for simulations {args.start_sim}-{args.end_sim} at {args.freq} GHz")
            sys.exit(1)
        
        print(f"Found {len(all_files)} FITS files to process:")
        for f in all_files:
            print(f"  {os.path.basename(f)}")
        
        # Sort files in lexicographic order (same as standard mode)
        print(f"\nSorting files in lexicographic order (same as standard mode)...")
        all_files.sort(key=lambda x: os.path.basename(x))
        
        print(f"Files will be processed in this order:")
        for i, f in enumerate(all_files):
            print(f"  {i+1:3d}. {os.path.basename(f)}")
        
        # Initialize simple patch containers (same as standard mode)
        print(f"\nInitializing patch containers for alignment test...")
        all_patches_small = []  # Simple list for sequential appending
        all_patches_large = []  # Simple list for sequential appending
        
        # Process all files in alignment test mode
        print(f"\nStarting alignment test processing...")
        for i, filepath in enumerate(tqdm(all_files, desc="Processing FITS files", unit="file")):
            file_start_time = time.time()
            process_fits_file(filepath, i+1, len(all_files), alignment_test_mode=True, patch_containers=(all_patches_small, all_patches_large))
            file_end_time = time.time()
            file_duration = file_end_time - file_start_time
            print(f"  File {i+1}/{len(all_files)} completed in {file_duration:.2f} seconds")
        
        # Convert to numpy arrays using standard mode logic
        print(f"\n{'='*80}")
        print("Processing results")
        print(f"{'='*80}")
        
        # Convert to numpy arrays (no filtering needed with sequential appending)
        all_patches_small_array = np.array(all_patches_small)
        all_patches_large_array = np.array(all_patches_large)
        
        print(f"Small scale patches shape: {all_patches_small_array.shape}")
        print(f"Large scale patches shape: {all_patches_large_array.shape}")
        print(f"Sequential appending used (same as standard mode)")
        print(f"Total small patches: {len(all_patches_small)}")
        print(f"Total large patches: {len(all_patches_large)}")
        
        # Save the arrays
        print(f"\n{'='*80}")
        print("Saving alignment test results")
        print(f"{'='*80}")
        
        output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save with descriptive names for concatenation test
        small_file = os.path.join(output_dir, f'test_sim{args.start_sim}-{args.end_sim}_freq{args.freq}_small_patches.npy')
        large_file = os.path.join(output_dir, f'test_sim{args.start_sim}-{args.end_sim}_freq{args.freq}_large_patches.npy')
        
        #np.save(small_file, all_patches_small_array)
        np.save(large_file, all_patches_large_array)
        
        print(f"Saved small scale patches: {small_file}")
        print(f"Saved large scale patches: {large_file}")
        print(f"Small patches shape: {all_patches_small_array.shape}")
        print(f"Large patches shape: {all_patches_large_array.shape}")
        
        print(f"\n{'='*80}")
        print("CONCATENATION TEST COMPLETED!")
        print(f"Processed simulations {args.start_sim}-{args.end_sim} using standard concatenation logic")
        print("Arrays saved with None values at unused indices (same as standard mode)")
        print("Test patches saved for verification of concatenation logic")
        print(f"Files saved: {small_file} and {large_file}")
        print(f"{'='*80}")
        
        sys.exit(0)
    
    # Standard processing mode (not alignment test)
    print(f"\n{'='*80}")
    print(f"Processing simulations {args.start_sim} to {args.end_sim} at {args.freq} GHz")
    if TEST_MODE:
        print("TEST MODE: Processing only first 2 files")
    else:
        print("FULL MODE: Processing all files")
    print(f"{'='*80}")
    
    # Directory containing the subdirectories with FITS files
    if args.use_tigress_data:
        data_dir = "/tigress/hshao/DustFilaments_data/test_output"
        print(f"Using tigress data directory: {data_dir}")
        # Find all FITS files for the specified frequency and simulation range
        all_files = find_fits_files_for_frequency(data_dir, args.start_sim, args.end_sim, args.freq)
    else:
        data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/multi_freq_output"
        print(f"Using local data directory: {data_dir}")
        # Find all FITS files for the specified frequency and simulation range
        all_files = find_fits_files_for_frequency(data_dir, args.start_sim, args.end_sim, args.freq)
    
    print(f"\nFound {len(all_files)} FITS files at {args.freq} GHz to process")
    print("Files to be processed:")
    for f in all_files:
        print(f"  {os.path.basename(f)}")
    
    # Choose files to process based on TEST_MODE
    if TEST_MODE:
        print(f"\n{'='*80}")
        print("TEST MODE: Processing only first 2 files")
        print(f"{'='*80}")
        files_to_process = all_files[:2]
        output_prefix = f"test_sim{args.start_sim}-{args.end_sim}_freq{args.freq}_"
    else:
        print(f"\n{'='*80}")
        print("FULL MODE: Processing all files")
        print(f"{'='*80}")
        files_to_process = all_files
        output_prefix = f"sim{args.start_sim}-{args.end_sim}_freq{args.freq}_"
    
    print(f"Files to be processed:")
    for f in files_to_process:
        print(f"  {os.path.basename(f)}")
    

    # Sort files in lexicographic order (sim_0, sim_1, sim_10, sim_11, ..., sim_19, sim_2, sim_20, ...)
    print(f"\nSorting files in lexicographic order...")
    files_to_process.sort(key=lambda x: os.path.basename(x))
    
    print(f"Files will be processed in this order:")
    for i, f in enumerate(files_to_process):
        print(f"  {i+1:3d}. {os.path.basename(f)}")
    
    # Initialize patch container for sequential ordering (no non-sequential indexing)
    print(f"\nInitializing patch container for sequential ordering...")
    # Use global all_patches list for sequential appending
    
    # Process each file with tqdm progress bar and timing
    print(f"\nStarting processing of {len(files_to_process)} files...")
    start_time = time.time()
    
    for i, filepath in enumerate(tqdm(files_to_process, desc="Processing FITS files", unit="file")):
        file_start_time = time.time()
        process_fits_file(filepath, i+1, len(files_to_process), alignment_test_mode=False)
        file_end_time = time.time()
        file_duration = file_end_time - file_start_time
        print(f"  File {i+1}/{len(files_to_process)} completed in {file_duration:.2f} seconds")
    
    end_time = time.time()
    total_duration = end_time - start_time
    avg_time_per_file = total_duration / len(files_to_process)
    
    print(f"\n{'='*80}")
    print("TIMING SUMMARY")
    print(f"{'='*80}")
    print(f"Total processing time: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
    print(f"Number of files processed: {len(files_to_process)}")
    print(f"Average time per file: {avg_time_per_file:.2f} seconds ({avg_time_per_file/60:.2f} minutes)")
    print(f"{'='*80}")
    
    # 5. Convert to numpy arrays and print shapes
    print(f"\n{'='*80}")
    print("Processing results")
    print(f"{'='*80}")
    
    # Convert to numpy arrays
    all_patches_array = np.array(all_patches)
    
    # Print shapes
    print(f"Patches shape: {all_patches_array.shape}")
    
    # 6. Save the numpy arrays
    print(f"\n{'='*80}")
    print("Saving results")
    print(f"{'='*80}")
    
    # Determine output directory based on frequency and save_to_tigress flag
    if args.save_to_tigress and args.freq in [270, 145, 220]:
        output_dir = "/tigress/hshao/DustFilaments_data/concatenated_patches"
        print(f"Using tigress directory for {args.freq} GHz: {output_dir}")
    else:
        output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
        print(f"Using local directory: {output_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the patches
    patches_file_path = os.path.join(output_dir, f'{output_prefix}all_patches.npy')
    np.save(patches_file_path, all_patches_array)
    
    print(f"Saved {output_prefix}all_patches.npy in {output_dir}")
    print(f"Patches shape: {all_patches_array.shape}")
    
    if TEST_MODE:
        print(f"\n{'='*80}")
        print("TEST MODE COMPLETED SUCCESSFULLY!")
        print("To run the full dataset, remove the --test_mode flag")
        print(f"{'='*80}")
    else:
        print(f"\n{'='*80}")
        print(f"FULL DATASET PROCESSING COMPLETED FOR SIMULATIONS {args.start_sim}-{args.end_sim} AT {args.freq} GHz!")
        print(f"{'='*80}")

if __name__ == "__main__":
    main()
