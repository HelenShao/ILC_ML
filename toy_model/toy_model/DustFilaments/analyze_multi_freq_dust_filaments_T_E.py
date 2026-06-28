#!/usr/bin/env python3
"""
Script to analyze multi-frequency DustFilaments FITS files and extract T and E mode patches.
Processes files from subdirectories sim_i_popj for specified frequency and simulation range.

Usage:
    python analyze_multi_freq_dust_filaments_T_E.py --start_sim START --end_sim END --freq FREQ [--test_mode]
    
Example:
    python analyze_multi_freq_dust_filaments_T_E.py --start_sim 0 --end_sim 50 --freq 95
    python analyze_multi_freq_dust_filaments_T_E.py --start_sim 51 --end_sim 100 --freq 145 --test_mode
    python analyze_multi_freq_dust_filaments_T_E.py --start_sim 101 --end_sim 150 --freq 270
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
from pixell import enmap, utils, curvedsky, enplot

# Global containers for patches
E_all_patches = []
T_all_patches = []

# Constants
NSIDE = 1024
RES_ARCMIN = int(hp.nside2resol(NSIDE, arcmin=True))
STAMP_SIZE_PIXELS = 128
TAPER_WIDTH_PIXELS = 5
PAD_WIDTH_PIXELS = 0

def extract_simulation_number_from_path(filepath):
    """Extract simulation number from filepath."""
    filename = os.path.basename(filepath)
    if "sim_" in filename:
        try:
            sim_part = filename.split("sim_")[1]
            sim_num = int(sim_part.split("_")[0])
            return sim_num
        except (ValueError, IndexError):
            print(f"Warning: Could not extract simulation number from {filename}")
            return None
    return None

def process_fits_file(filepath, file_index, total_files):
    """Process a single FITS file and extract T and E mode patches."""
    print(f"\n{'='*80}")
    print(f"Processing file {file_index}/{total_files}: {os.path.basename(filepath)}")
    print(f"{'='*80}")
    
    sim_num = extract_simulation_number_from_path(filepath)
    if sim_num is None:
        print(f"Error: Could not extract simulation number from {filepath}")
        return
    
    print(f"Simulation number: {sim_num}")
    
    try:
        TQU_maps = hp.read_map(filepath, field=(0,1,2))
        
        lmax = min(NSIDE * 2, 2000)
        print(f"\nBasic Information:")
        print(f"Nside: {NSIDE}")
        print(f"lmax: {lmax}")
        
        print("Computing alms...")
        almT, almE, almB = hp.map2alm(TQU_maps, lmax=lmax, pol=True)
        
        print("Generating T map...")
        T_map = hp.alm2map(almT, nside=NSIDE)

        print("Generating E map...")
        E_map = hp.alm2map(almE, nside=NSIDE)
        
        print("Projecting maps to patches...")
        shape, wcs = enmap.fullsky_geometry(res=RES_ARCMIN * utils.arcmin)
        
        reproj = reprojector.reprojection(
            res=RES_ARCMIN,
            stamp_side=STAMP_SIZE_PIXELS,
            taper_width=TAPER_WIDTH_PIXELS,
            pad_width=PAD_WIDTH_PIXELS,
            verbose=True,
        )
        
        xgrid = reproj.get_xgrid()
        
        print("Projecting E map...")
        E_map_car = reproject.healpix2map(E_map, shape, wcs)
        patches_E = reproj.projectToPatches(E_map_car, order=3)

        print("Projecting T map...")
        T_map_car = reproject.healpix2map(T_map, shape, wcs)
        patches_T = reproj.projectToPatches(T_map_car, order=3)
        
        print("Extracting patches...")
        count_patches = 0
        for i in range(1, patches_E.shape[0] - 1):  
            for j in range(patches_E.shape[1]):  
                E_image = patches_E[i, j] 
                T_image = patches_T[i, j]
                if not np.any(E_image):
                    continue
                E_all_patches.append(E_image)
                T_all_patches.append(T_image)
                count_patches += 1
        
        print(f"Added {count_patches} patches from this file")
        print(f"Total E patches so far: {len(E_all_patches)}")
        print(f"Total T patches so far: {len(T_all_patches)}")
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
        description="Process multi-frequency DustFilaments FITS files and extract T and E mode patches",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_multi_freq_dust_filaments_T_E.py --start_sim 0 --end_sim 50 --freq 95
  python analyze_multi_freq_dust_filaments_T_E.py --start_sim 51 --end_sim 100 --freq 145 --test_mode
  python analyze_multi_freq_dust_filaments_T_E.py --start_sim 101 --end_sim 150 --freq 270 --save_to_tigress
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
        '--save_to_tigress', 
        action='store_true',
        help='Save patches to /tigress/hshao/DustFilaments_data/concatenated_patches_T_E/'
    )
    
    parser.add_argument(
        '--use_tigress_data', 
        action='store_true',
        help='Use data from /tigress/hshao/DustFilaments_data/test_output/ instead of local multi_freq_output'
    )
    
    return parser.parse_args()

def main():
    """Main function to process multi-frequency DustFilaments files."""
    global E_all_patches, T_all_patches
    E_all_patches.clear()
    T_all_patches.clear()
    
    args = parse_arguments()
    
    if args.start_sim < 0:
        print("Error: start_sim must be non-negative")
        sys.exit(1)
    
    if args.end_sim < args.start_sim:
        print("Error: end_sim must be greater than or equal to start_sim")
        sys.exit(1)
    
    TEST_MODE = args.test_mode
    
    print(f"\n{'='*80}")
    print(f"Processing simulations {args.start_sim} to {args.end_sim} at {args.freq} GHz")
    if TEST_MODE:
        print("TEST MODE: Processing only first 2 files")
    else:
        print("FULL MODE: Processing all files")
    print(f"{'='*80}")
    
    if args.use_tigress_data:
        data_dir = "/tigress/hshao/DustFilaments_data/test_output"
        print(f"Using tigress data directory: {data_dir}")
    else:
        data_dir = "/scratch/gpfs/hshao/ILC_ML/DustFilaments/nside1024/calibrated_sims/multi_freq_output"
        print(f"Using local data directory: {data_dir}")
    
    all_files = find_fits_files_for_frequency(data_dir, args.start_sim, args.end_sim, args.freq)
    
    print(f"\nFound {len(all_files)} FITS files at {args.freq} GHz to process")
    
    if TEST_MODE:
        files_to_process = all_files[:2]
        output_prefix = f"test_sim{args.start_sim}-{args.end_sim}_freq{args.freq}"
    else:
        files_to_process = all_files
        output_prefix = f"sim{args.start_sim}-{args.end_sim}_freq{args.freq}"
    
    files_to_process.sort(key=lambda x: os.path.basename(x))
    
    print(f"\nFiles will be processed in this order:")
    for i, f in enumerate(files_to_process):
        print(f"  {i+1:3d}. {os.path.basename(f)}")
    
    print(f"\nStarting processing of {len(files_to_process)} files...")
    start_time = time.time()
    
    for i, filepath in enumerate(tqdm(files_to_process, desc="Processing FITS files", unit="file")):
        file_start_time = time.time()
        process_fits_file(filepath, i+1, len(files_to_process))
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
    
    print(f"\n{'='*80}")
    print("Processing results")
    print(f"{'='*80}")
    
    E_patches_array = np.array(E_all_patches)
    T_patches_array = np.array(T_all_patches)
    
    print(f"E patches shape: {E_patches_array.shape}")
    print(f"T patches shape: {T_patches_array.shape}")
    
    print(f"\n{'='*80}")
    print("Saving results")
    print(f"{'='*80}")
    
    if args.save_to_tigress:
        output_dir = "/tigress/hshao/DustFilaments_data/concatenated_patches_T_E"
        print(f"Using tigress directory for {args.freq} GHz: {output_dir}")
    else:
        output_dir = "/scratch/gpfs/hshao/ILC_ML/toy_model/DustFilaments"
        print(f"Using local directory: {output_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    E_patches_file = os.path.join(output_dir, f'{output_prefix}_E_patches.npy')
    T_patches_file = os.path.join(output_dir, f'{output_prefix}_T_patches.npy')
    
    np.save(E_patches_file, E_patches_array)
    np.save(T_patches_file, T_patches_array)
    
    print(f"Saved E patches: {E_patches_file}")
    print(f"Saved T patches: {T_patches_file}")
    print(f"E patches shape: {E_patches_array.shape}")
    print(f"T patches shape: {T_patches_array.shape}")
    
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
