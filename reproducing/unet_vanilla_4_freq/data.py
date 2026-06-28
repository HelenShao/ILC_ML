import healpy as hp
import math
import numpy as np
import random
import torch
import matplotlib.pyplot as plt
from common_imports import *
from tqdm import tqdm
import time
import pysm3
import pysm3.units as u
import warnings
import pickle
from common_vars import *
from astropy.coordinates import Galactic
import astropy.units as u
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms import ToTensor
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F

warnings.filterwarnings("ignore")

start_time = time.time()

# Add PartIII-project to the Python path
sys.path.append(os.path.abspath("../PartIII-Project"))
from cmb_tools_main import *

#sys.path.append('/scratch/gpfs/hshao/projectron/')
#import reprojection.reprojector as reprojector

from pixell import enmap, utils, enplot
from pixell import reproject
#from reprojection import reprojector
from pixell import enmap,utils,curvedsky,enplot

sys.path.append(os.path.abspath("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"))

# Misc
seed = 4
np.random.seed(seed)
unit = r"$\mu K$"

# FGs
freq_obs = [93., 143., 220., 280.] # GHz
freq_names = [f'{freq}GHz' for freq in freq_obs]
fg_models = ["d1", "s1", "a2"]

# Map params
nside = 2048 # Set the resolution

# Define the multipole range you want to keep
lmin = 0
lmax = nside*2
N_freq = 2
N_constraints = 1 # 1 constraint on weights' sum for ILC/HILC

ell_hp = np.arange(lmax+1)
cl_scaling_hp = ell_hp * (ell_hp + 1) / (2 * np.pi)

# Directory name
directory = f'./multi_freq_patches'
check_mkdir(directory)

def gen_patches_2(map, nside, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, freq):
    # CAR Projection
    shape, wcs = enmap.fullsky_geometry(res=res_arcmin * utils.arcmin)
    car_map = reproject.healpix2map(map, shape, wcs)
    print("CAR Map shape: ", car_map.shape)
    
    # Initialize the reprojection class
    reproj = reprojector.reprojection(
        res=res_arcmin,                   # Resolution in arcminutes
        stamp_side=stamp_size_pixels,     # Patch size in pixels (10 degrees)
        taper_width=taper_width_pixels,   # Taper width in pixels
        pad_width=pad_width_pixels,       # Padding
        verbose=True,
    )
    
    # Generate grid
    xgrid = reproj.get_xgrid()
    
    # Divide the CAR map into patches
    patches = reproj.projectToPatches(car_map, order=3)

    # Visualize patches
    print("Patches shape: ", patches.shape)
    visualize_patches_all(patches, freq)
    
    return car_map, make_tensor(patches)

# Function to generate image indices
def generate_indices(row_counts, start_row):
    indices = []
    for i, count in enumerate(row_counts):
        row_indices = [(start_row + i, j) for j in range(count)]
        indices.extend(row_indices)
    return indices

# Function to split each row into halves
def split_rows(row_counts):
    first_half = []
    second_half = []
    for count in row_counts:
        half = count // 2
        first_half.append(half)
        second_half.append(count - half)
    return np.array(first_half), np.array(second_half)

# Function to generate subarrays and corresponding indices
def generate_subarrays_and_indices(row_counts, start_row):
    left_subarray_indices = []
    right_subarray_indices = []

    for i, count in enumerate(row_counts):
        half = count // 2
        left_indices = [(start_row + i, j) for j in range(half)]
        right_indices = [(start_row + i, j) for j in range(half, count)]

        left_subarray_indices.extend(left_indices)
        right_subarray_indices.extend(right_indices)

    return left_subarray_indices, right_subarray_indices
    
# Function to print the size of arrays stored under keys containing "indices"
def print_indices_sizes(results):
    for half_key, half_value in results.items():
        for side_key, side_value in half_value.items():
            indices_size = len(side_value["indices"])
            print(f"Number of patches in {half_key} -> {side_key}: {indices_size}")

def patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels):
    
    # Initialize the reprojection class
    reproj = reprojector.reprojection(
        res=res_arcmin,                   # Resolution in arcminutes
        stamp_side=stamp_size_pixels,     # Patch size in pixels (10 degrees)
        taper_width=taper_width_pixels,   # Taper width in pixels
        pad_width=pad_width_pixels,       # Padding
        verbose=True,
    )
    
    # Generate grid
    xgrid = reproj.get_xgrid()

    # Divide the rows into two halves
    row_counts = reproj.num_xbatch
    num_rows = reproj.num_ybatch
    first_half_counts = row_counts[:int(num_rows/2)]
    second_half_counts = row_counts[int(num_rows/2):]

    # Generate indices for each half
    first_half_indices = generate_indices(first_half_counts, 0)
    second_half_indices = generate_indices(second_half_counts, len(first_half_counts))

    # Split each half into two arrays (first and second half of images per row)
    first_half_left, first_half_right = split_rows(first_half_counts)
    second_half_left, second_half_right = split_rows(second_half_counts)

    # Generate subarrays and indices for first and second halves
    first_half_left_indices, first_half_right_indices = generate_subarrays_and_indices(first_half_counts, 0)
    second_half_left_indices, second_half_right_indices = generate_subarrays_and_indices(second_half_counts, len(first_half_counts))

    # Store results in a dictionary (REMOVED POLES)
    results = {
        "first_half": {
            "left": {
                "counts": first_half_left,
                "indices": first_half_left_indices[2:]  # Remove first two pairs of indices
            },
            "right": {
                "counts": first_half_right,
                "indices": first_half_right_indices[2:]  # Remove first two pairs of indices
            }
        },
        "second_half": {
            "left": {
                "counts": second_half_left,
                "indices": second_half_left_indices[:-2]  # Remove last two pairs of indices
            },
            "right": {
                "counts": second_half_right,
                "indices": second_half_right_indices[:-2]  # Remove last two pairs of indices
            }
        }
    }

    return results

# Visualize patches 
def visualize_patches_all(patches, freq=93.0, label='Original', save=True):
    if np.size(patches.shape) == 4:
        num_rows, num_cols, img_height, img_width = patches.shape
        
        # Define grid dimensions
        grid_rows, grid_cols = num_rows, num_cols
    
    else:
        num_imgs, img_height, img_width = patches.shape

        # Define grid dimensions
        for i in range(2, math.isqrt(num_imgs) + 1):
            if num_imgs % i == 0:
                grid_rows, grid_cols = i, num_imgs // i  # Return the first pair of factors found
    
    # Reshape into a flat list of images
    images = patches.reshape(-1, img_height, img_width)
    
    # Create the figure
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(grid_cols, grid_rows))
    
    # Plot each image
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap='viridis')  # Display each image in grayscale
        ax.axis('off')  # Turn off the axes
        
    # Adjust spacing
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.suptitle(f"{freq} GHz | {label}")
    
    
    # Save the plot
    if save == True:
        save_plot(directory, f"patches_{freq}_{label}_all")
    else:
        plt.show()


def patches_to_quad(map, quadrant_names, index_mapping, label, 
                    nside, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, freq):

    """
    Extract patches for all quadrants of a map at a given frequency.
    
    Parameters:
        map: 2D array representing the input or target map.
        quadrant_names: List of quadrant labels (e.g., [("first_half", "left"), ...]).
        index_mapping: Dictionary mapping quadrants to patch indices.
        label: "input" or "target", for logging and saving purposes.
        nside, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels: Projection and patching parameters.
        freq: Frequency channel being processed.
    
    Returns:
        List of patches for all quadrants.
    """

    return_list = []
    for j, quadrant in enumerate(quadrant_names):
            # For input map (FHat) at given freq, get CAR projection + patches of each quadrant
            car_map, patches = gen_patches_2(map, nside, res_arcmin, stamp_size_pixels, 
                                             taper_width_pixels, pad_width_pixels, freq)

            # Select patches for given quad
            quadrant_name = quadrant_names[j]
            indices = index_mapping[quadrant_name[0]][quadrant_name[1]]["indices"]
            quad_patches = np.array([patches[row, col] for row, col in indices])
            
            return_list.append(quad_patches)

            # Save CAR projections
            print(f"saving {label} car map: freq {freq} // quad {j}")
            np.save(f"{directory}/CAR_Projections_{freq}_{label}_quad_{j}", np.array(car_map))

    return return_list

def create_dataset_2(input_maps, target_map, freq_obs, nside,
                    res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, directory):
    """
    Generate a dataset of patches from input and target maps, organized by frequency and quadrant.

    This function processes a list of input maps (`input_maps`) and a target map (`target_map`) 
    at various frequency channels (`freq_obs`). Each map is divided into patches, which are further 
    grouped into four quadrants: 
        - ("first_half", "left")
        - ("first_half", "right")
        - ("second_half", "left")
        - ("second_half", "right").
    
    For each frequency, the function extracts patches for both input and target maps, saves the 
    CAR (Cartesian) projections to disk, and returns a structured dataset.

    Parameters:
    ----------
    input_maps : list of 2D arrays
        List of input maps (e.g., Fhat maps) at different frequencies.
    
    target_map : 2D array
        The target map (e.g., ILC residual map) to process.
    
    freq_obs : list of floats
        List of frequency channels in GHz for which the patches are generated.
    
    nside : int
        HEALPix resolution parameter (e.g., used for sky maps).
    
    res_arcmin : float
        Angular resolution of the projection in arcminutes.
    
    stamp_size_pixels : int
        Size of each patch (stamp) in pixels.
    
    taper_width_pixels : int
        Width of the taper applied to patches, in pixels.
    
    pad_width_pixels : int
        Width of the padding added to patches, in pixels.
    
    directory : str
        Path to the directory where CAR projections will be saved.

    Returns:
    -------
    dataset : dict
        Dictionary containing the patches for input and target maps, organized by frequency and quadrant.
        The structure is as follows:
        {
            'freq1GHz': {
                'input': {
                    np.array([Q1_patches, Q2_patches, Q3_patches, Q4_patches])
                },
                'target': {
                    np.array([Q1_patches, Q2_patches, Q3_patches, Q4_patches])
                }
            },
            'freq2GHz': { ... },
            ...
        }

    Notes:
    -----
    - The patches for each quadrant are extracted using an index mapping created by the 
      `patch_to_quad_mapping` function.
    - CAR projections are saved as `.npy` files in the specified `directory` with filenames 
      indicating the frequency, label (input or target), and quadrant.

    Example:
    -------
    Assuming `input_maps` is a list of Fhat maps at 90GHz, 150GHz, and 220GHz, and 
    `target_map` is an ILC residual map:
    
    ```
    dataset = create_dataset_2(
        input_maps=input_maps, 
        target_map=target_map, 
        freq_obs=[90, 150, 220], 
        nside=512, 
        res_arcmin=2.0, 
        stamp_size_pixels=64, 
        taper_width_pixels=4, 
        pad_width_pixels=2, 
        directory="./output"
    )
    ```
    The output `dataset` will contain quadrant-organized patches for all frequency channels.
    """


    # Dict with index mapping
    index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels)
    
    # Count num of patches per quadrant (according to indices dict)
    print_indices_sizes(index_mapping)

    # Output dataset to store quads
    dataset = {f'{freq}GHz': {"input": {}, "target": {}} for freq in freq_obs}
    quadrant_names = [("first_half", "left"), ("first_half", "right"), 
                      ("second_half", "left"), ("second_half", "right")]
    
    for i, freq in enumerate(freq_obs):
        
        # Input (Fhat) patches
        label = "input"
        
        quad_patches_input = patches_to_quad(input_maps[i], quadrant_names, index_mapping, label,
                                             nside, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, freq)
        # label = "input"
        # quad_patches_input = []
        # for j, quadrant in enumerate(quadrant_names):
        #     # For input map (FHat) at given freq, get CAR projection + patches of each quadrant
        #     car_map, patches = gen_patches_2(input_maps[i], nside, res_arcmin, stamp_size_pixels, 
        #                                      taper_width_pixels, pad_width_pixels, freq)

        #     # Select patches for given quad
        #     quadrant_name = quadrant_names[j]
        #     indices = index_mapping[quadrant_name[0]][quadrant_name[1]]["indices"]
        #     quad_patches = np.array([patches[row, col] for row, col in indices])
            
        #     quad_patches_input.append(quad_patches)

        #     # Save CAR projections
        #     print(f"saving input car map: freq {freq} // quad {j}")
        #     np.save(f"{directory}/CAR_Projections_{freq}_Fhat_quad_{j}", np.array(car_map))
            
        # Target (ILC residual) patches
        label="target"
        quad_patches_output = patches_to_quad(target_map, quadrant_names, index_mapping, label, 
                                             nside, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, freq)
        
        # quad_patches_output = []
        # label="target"
        # for j, quadrant in enumerate(quadrant_names):
        #     # SAME FOR ALL FREQ: get CAR projection + patches of each quadrant of TARGET
        #     car_map, patches = gen_patches_2(target_map, nside, res_arcmin, stamp_size_pixels, 
        #                                      taper_width_pixels, pad_width_pixels, freq)

        #     # Select patches for given quad
        #     quadrant_name = quadrant_names[j]
        #     indices = index_mapping[quadrant_name[0]][quadrant_name[1]]["indices"]
        #     quad_patches = np.array([patches[row, col] for row, col in indices])
            
        #     quad_patches_output.append(quad_patches)
            
        #     # Save CAR projections
        #     print(f"saving target car map: freq {freq} // quad {j}")
        #     np.save(f"{directory}/CAR_Projections_{freq}_ILC_resid_quad_{j}", np.array(car_map))

        # Add lists as values to dict for given freq
        dataset[f'{freq}GHz']['input']  = quad_patches_input    
        dataset[f'{freq}GHz']['target'] = quad_patches_output    

    return dataset

from sklearn.model_selection import train_test_split

def organize_data_2(freq_channels, quadrant_patches, train_ratio=0.8, seed=4):
    """
    Organizes patch data into train, validation, and test splits.
    
    Args:
        freq_channels (list): List of frequency channel names (e.g., ['30GHz', '44GHz', ...]).
        quadrant_patches (dict): Dictionary with keys as frequency names and values as lists of 4 arrays
                                 corresponding to the 4 quadrants of patches.
                                 Example: {'30GHz': [quad1_patches, quad2_patches, quad3_patches, quad4_patches]}
        train_ratio (float): Proportion of data to use for training (validation is 1 - train_ratio).
    
    Returns:
        dict: Dictionary with keys 'train', 'val', and 'test', each containing a sub-dictionary
              for each frequency channel with the corresponding patches.
    """
    data_splits = {'train': {'input':{}, 'target':{}}, 'valid': {'input':{}, 'target':{}}, 'test': {'input':{}, 'target':{}}}
    train_val_input_list, test_input_list = [], []

    ##### input: 4 channels, 3 quads for train/valid, 1 quad for test
    for freq in freq_channels:
        # list of 4 arrays (per freq). each array is (X, Y, H, W), where X,Y = indices of patch, H,W = dim of patch
        input_patches  = quadrant_patches[freq]['input']
        
        # number of TOTAL patches per freq
        patches_per_freq = np.sum([x.shape[0] for x in input_patches]) 
        print(f"Total Number of patches in {freq} GHz channel: ", patches_per_freq)

        ##### TRAIN/VALID #####
        # Combine patches from first three quadrants
        train_val_input = np.concatenate(input_patches[:3], axis=0)
        print("train_val_input shape (flattened across quads): ", np.shape(train_val_input))
        train_val_input_per_freq = np.sum([x.shape[0] for x in input_patches[:3]]) 
        print(f"Train & val patches in {freq} GHz channel: ", train_val_input_per_freq)

        # Append to list of channels [freq1, freq2, freq3, freq4]
        train_val_input_list.append(train_val_input)

        ##### TESTING #####
        # Use patches from the last quadrant for testing
        test_input = input_patches[3]
        print(f"Test patches in {freq} GHz channel: ", test_input.shape[0])
        
        # Append to list of channels [freq1, freq2, freq3, freq4]
        test_input_list.append(test_input)

    #### Convert list to array
    train_val_input_array = np.array(train_val_input_list)
    print(f"train_val_input shape ({np.shape(train_val_input_array)[0]} channels): ", np.shape(train_val_input_array))
    
    ### Reshape for slicing later: --> (N patches, 4+1, 256, 256)
    n_channels, n_patches, dim = train_val_input_array.shape[0], train_val_input_array.shape[1], train_val_input_array.shape[-1] 
    train_val_input_array = torch.from_numpy(train_val_input_array.reshape(n_patches, n_channels, dim, dim))
    print(f"train_val_input reshape ({np.shape(train_val_input_array)[1]} channels): ", np.shape(train_val_input_array))
    
    test_input_array = np.array(test_input_list)
    n_channels, n_patches, dim = test_input_array.shape[0], test_input_array.shape[1], test_input_array.shape[-1] 
    test_input_array = torch.from_numpy(test_input_array.reshape(n_patches, n_channels, dim, dim))
    print(f"test_input reshape ({np.shape(test_input_array)[1]} channels): ", np.shape(test_input_array))
    
    ######################### TARGET: 1 channel, 3 quads for train/valid, 1 quad for test #########################
    target_patches = quadrant_patches[freq]['target'] 

    # Flatten into a single list first: np.concatenate(target_patches[:3])
    train_val_target = torch.from_numpy(np.array(np.concatenate(target_patches[:3])))
    print(f"train_val_target shape: ", np.shape(train_val_target))
    test_target      = torch.from_numpy(np.array(target_patches[3])).unsqueeze(1) # 1 channel in 2nd dim
    print(f"test_target shape: ", np.shape(test_target))

    # Collapse target patches across quads into one axis: (3, 84, 256, 256) --> (252, 1, 256, 256)
    train_val_target = np.array(train_val_target).reshape(-1, np.array(train_val_target).shape[-1], np.array(train_val_target).shape[-1])
    train_val_target = torch.from_numpy(train_val_target).unsqueeze(1)
    print(f"train_val_target reshape: ", np.shape(train_val_target))

    # ############################################################################################################
    # # Concatenate input (X) and target (Y) in first axis (number of channels)
    # # (4+1, N patches, 256, 256) - 4 frequencies, 1 target channel
    # train_val_input_target = np.concatenate((np.array(train_val_input_list), train_val_target[None, ...]), axis=0)
    # test_input_target      = np.concatenate((np.array(test_input_list), test_target[None, ...]), axis=0) 

    # # Reshape for slicing later: --> (N patches, 4+1, 256, 256)
    # n_channels, n_patches, dim = train_val_input_target.shape[0], train_val_input_target.shape[1], train_val_input_target.shape[-1] 
    # train_val_input_target = train_val_input_target.reshape(n_patches, n_channels, dim, dim)
    
    # n_channels, n_patches, dim = test_input_target.shape[0], test_input_target.shape[1], test_input_target.shape[-1] 
    # test_input_target = test_input_target.reshape(n_patches, n_channels, dim, dim)
    # ############################################################################################################
    
    ############################## Split into training and validation sets ##############################
    # train_patches, val_patches = train_test_split(train_val_input_target, test_size=(1 - train_ratio), shuffle=False)
    train_input, valid_input, train_target, valid_target = train_test_split(train_val_input_array, train_val_target, test_size=(1 - train_ratio), shuffle=False)
    
    # Store in dictionary
    print(f"Number of train patches: ", train_input.shape)

    data_splits['train']['input']  = train_input
    data_splits['train']['target'] = train_target

    data_splits['valid']['input']  = valid_input
    data_splits['valid']['target'] = valid_target

    data_splits['test']['input']  = test_input_array
    data_splits['test']['target'] = test_target

    """
    #patch_dim = train_patches.shape[-1]
    #train_patches = train_patches.reshape(-1, patch_dim, patch_dim)
    data_splits['train'] = train_patches

    print(f"Number of val patches: ", val_patches.shape)
    #patch_dim = val_patches.shape[-1]
    #val_patches = val_patches.reshape(-1, patch_dim, patch_dim)
    data_splits['valid'] = val_patches

    print(f"Number of test patches: ", test_input_target.shape)
    data_splits['test'] = test_input_target
    """
    
    return data_splits

from sklearn.model_selection import train_test_split

def organize_data_4(freq_channels, quadrant_patches, train_ratio=0.8, seed=4, shuffle=True):
    """
    Organizes patch data into train, validation, and test splits.
    
    Args:
        freq_channels (list): List of frequency channel names (e.g., ['30GHz', '44GHz', ...]).
        quadrant_patches (dict): Dictionary with keys as frequency names and values as lists of 4 arrays
                                 corresponding to the 4 quadrants of patches.
                                 Example: {'30GHz': [quad1_patches, quad2_patches, quad3_patches, quad4_patches]}
        train_ratio (float): Proportion of data to use for training (validation is 1 - train_ratio).
    
    Returns:
        dict: Dictionary with keys 'train', 'val', and 'test', each containing a sub-dictionary
              for each frequency channel with the corresponding patches.
    """
    data_splits = {'train': {'input':{}, 'target':{}}, 'valid': {'input':{}, 'target':{}}, 'test': {'input':{}, 'target':{}}}
    train_val_input_list, test_input_list = [], []

    ##### input: 4 channels, 3 quads for train/valid, 1 quad for test
    for freq in freq_channels:
        # list of 4 arrays (4 quads per freq). each array is (X, Y, H, W), where X,Y = indices of patch, H,W = dim of patch
        input_patches  = quadrant_patches[freq]['input']
        
        # number of TOTAL patches per freq
        patches_per_freq = np.sum([x.shape[0] for x in input_patches]) 
        print(f"Total Number of patches in {freq} GHz channel: ", patches_per_freq)

        ##### TRAIN + VAL #####
        # Combine patches from first 3 quadrants
        print(f"input patches channel {freq} , quad 0 mean: ", np.mean(input_patches[0]))
        train_val_input = np.concatenate(input_patches[:3], axis=0)
        print("train_input shape (flattened across quads): ", np.shape(train_val_input))
        train_val_input_per_freq = np.sum([x.shape[0] for x in input_patches[:3]]) 
        print(f"Train patches in {freq} GHz channel: ", train_val_input_per_freq)

        # Append to list of channels [freq1, freq2, freq3, freq4]
        train_val_input_list.append(train_val_input)

        ##### TESTING #####
        # Use patches from the last quadrant for testing
        test_input = input_patches[3]
        print(f"Test patches in {freq} GHz channel: ", test_input.shape[0])
        
        # Append to list of channels [freq1, freq2, freq3, freq4]
        test_input_list.append(test_input)

    ###### Train+val: convert to array and reshape --> (N patches, 4+1, 256, 256)
    train_val_input_array = np.array(train_val_input_list)
    print(f"train_input shape ({np.shape(train_val_input_array)[0]} channels): ", np.shape(train_val_input_array))
    
    # n_channels, n_patches, dim = train_input_array.shape[0], train_input_array.shape[1], train_input_array.shape[-1] 
    # train_input_array = torch.from_numpy(train_input_array.reshape(n_patches, n_channels, dim, dim))
    # print(f"train_input reshape ({np.shape(train_input_array)[1]} channels): ", np.shape(train_input_array))
    # print("")

    # Rearrange the axes using transpose/permute to ensure proper alignment
    train_val_input_tensor = torch.from_numpy(train_val_input_array).permute(1, 0, 2, 3)  # Shape: (490, 4, 256, 256)
    print("Reshaped train tensor shape: ", train_val_input_tensor.shape)
    
    # Compute mean and std for the first channel in the reshaped tensor
    tensor_channel_0_mean = torch.mean(train_val_input_tensor[:, 0, :, :])
    tensor_channel_0_std = torch.std(train_val_input_tensor[:, 0, :, :])
    print(f"Reshaped train tensor, channel 0 || mean: {tensor_channel_0_mean.item()}, std: {tensor_channel_0_std.item()}")
    print("")
    
    ###### Test: convert to array and reshape
    test_input_array = np.array(test_input_list)
    print(f"test_input shape ({np.shape(test_input_array)[0]} channels): ", np.shape(test_input_array))
    
    # n_channels, n_patches, dim = test_input_array.shape[0], test_input_array.shape[1], test_input_array.shape[-1] 
    # test_input_array = torch.from_numpy(test_input_array.reshape(n_patches, n_channels, dim, dim))
    # print(f"test_input reshape ({np.shape(test_input_array)[1]} channels): ", np.shape(test_input_array))

    # Rearrange the axes using transpose/permute to ensure proper alignment
    test_input_tensor = torch.from_numpy(test_input_array).permute(1, 0, 2, 3)  # Shape: (num_patches, 4, 256, 256)
    print("Reshaped tensor tensor shape: ", test_input_tensor.shape)
    
    # Compute mean and std for the first channel in the reshaped tensor
    tensor_channel_0_mean = torch.mean(test_input_tensor[:, 0, :, :])
    tensor_channel_0_std = torch.std(test_input_tensor[:, 0, :, :])
    print(f"Reshaped test tensor, channel 0 || mean: {tensor_channel_0_mean.item()}, std: {tensor_channel_0_std.item()}")
    print("")
    
    ######################### TARGET: 1 channel, 3 quads for train/valid, 1 quad for test #########################
    target_patches = quadrant_patches[freq]['target'] 

    # unsqueeze 1 channel in 2nd dim to match shape of input arrays
    # Flatten into a single list first: np.concatenate(target_patches[:3])
    train_val_target = torch.from_numpy(np.array(np.concatenate(target_patches[:3]))).unsqueeze(1)
    print(f"train/val target shape: ", np.shape(train_val_target))
    print(f"train/val target || mean: {torch.mean(train_val_target[:, 0, :, :])}, std: {torch.std(train_val_target[:, 0, :, :])}")
    print("")
    
    test_target      = torch.from_numpy(np.array(target_patches[3])).unsqueeze(1) 
    print(f"test_target shape: ", np.shape(test_target))
    print(f"test target || mean: {torch.mean(test_target[:, 0, :, :])}, std: {torch.std(test_target[:, 0, :, :])}")
    print("")

    # # Collapse target patches across quads into one axis: (2, 84, 256, 256) --> (252, 1, 256, 256)
    # train_val_target = np.array(train_val_target).reshape(-1, np.array(train_val_target).shape[-1], np.array(train_val_target).shape[-1])
    # train_val_target = torch.from_numpy(train_val_target).unsqueeze(1)
    # print(f"train_val_target reshape: ", np.shape(train_val_target))

    # ############################################################################################################
    # # Concatenate input (X) and target (Y) in first axis (number of channels)
    # # (4+1, N patches, 256, 256) - 4 frequencies, 1 target channel
    # train_val_input_target = np.concatenate((np.array(train_val_input_list), train_val_target[None, ...]), axis=0)
    # test_input_target      = np.concatenate((np.array(test_input_list), test_target[None, ...]), axis=0) 

    # # Reshape for slicing later: --> (N patches, 4+1, 256, 256)
    # n_channels, n_patches, dim = train_val_input_target.shape[0], train_val_input_target.shape[1], train_val_input_target.shape[-1] 
    # train_val_input_target = train_val_input_target.reshape(n_patches, n_channels, dim, dim)
    
    # n_channels, n_patches, dim = test_input_target.shape[0], test_input_target.shape[1], test_input_target.shape[-1] 
    # test_input_target = test_input_target.reshape(n_patches, n_channels, dim, dim)
    # ############################################################################################################
    
    ############################## Split into training and validation sets ##############################
    train_input, val_input, train_target, val_target = train_test_split(train_val_input_tensor, 
                                                                            train_val_target, test_size=(1 - train_ratio), 
                                                                            shuffle=shuffle, random_state=seed)
    
    # Store in dictionary
    print(f"Number of train patches: ", train_input.shape)

    data_splits['train']['input']  = train_input
    data_splits['train']['target'] = train_target

    data_splits['valid']['input']  = val_input
    data_splits['valid']['target'] = val_target

    data_splits['test']['input']  = test_input_tensor
    data_splits['test']['target'] = test_target

    """
    #patch_dim = train_patches.shape[-1]
    #train_patches = train_patches.reshape(-1, patch_dim, patch_dim)
    data_splits['train'] = train_patches

    print(f"Number of val patches: ", val_patches.shape)
    #patch_dim = val_patches.shape[-1]
    #val_patches = val_patches.reshape(-1, patch_dim, patch_dim)
    data_splits['valid'] = val_patches

    print(f"Number of test patches: ", test_input_target.shape)
    data_splits['test'] = test_input_target
    """
    
    return data_splits
    
# class CMBDataset_random(Dataset):
#     def __init__(self, 
#                  input_file: str  = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/merged_input.npy", 
#                  target_file: str = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/merged_target.npy", 
#                  seed: int = 4):
        
#         # Load data
#         self.input_all = np.load(input_file)
#         self.target_all = np.load(target_file)

#         # Define augmentation (rotations)
#         self.rotation_angles = [0, 90, 180, 270]
#         self.num_rotations = len(self.rotation_angles)
#         self.num_patches = self.input_all.shape[0]
        
#         # Shuffle patches
#         np.random.seed(seed)
#         self.indexes = np.arange(self.num_patches)
#         np.random.shuffle(self.indexes)

#     def __len__(self):
#         """Returns total number of augmented patches."""
#         return self.num_patches * self.num_rotations

#     def __getitem__(self, idx):
#         """Retrieves an augmented input-target pair."""
#         patch_idx = idx // self.num_rotations   # Which original patch
#         rotation_idx = idx % self.num_rotations  # Which rotation
#         rotation_angle = self.rotation_angles[rotation_idx]

#         # Select input and target patch
#         input_patch = torch.tensor(self.input_all[self.indexes[patch_idx]], dtype=torch.float32).unsqueeze(0)
#         target_patch = torch.tensor(self.target_all[self.indexes[patch_idx]], dtype=torch.float32).unsqueeze(0)

#         # Apply rotation
#         input_patch = F.rotate(input_patch, rotation_angle)
#         target_patch = F.rotate(target_patch, rotation_angle)

#         return input_patch, target_patch

# # Create dataset and DataLoaders
# def create_loaders(input_file, target_file, seed=4, batch_size=32, num_workers=10):
#     # Instantiate dataset
#     dataset = CMBDataset_random(input_file, target_file, seed)

#     size_train = int(0.8 * len(dataset))
#     size_valid = int(0.1 * len(dataset))
#     size_test = len(dataset) - size_train - size_valid  # Ensure total matches

#     train_dataset, valid_dataset, test_dataset = torch.utils.data.random_split(
#         dataset, [size_train, size_valid, size_test], generator=torch.Generator().manual_seed(seed)
#     )

#     train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
#     valid_loader = DataLoader(valid_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
#     test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

#     return train_loader, valid_loader, test_loader

class CMBDataset_random(Dataset):
    def __init__(self, 
                 input_file: str, 
                 target_file: str, 
                 indexes: np.ndarray,  
                 normalize=False, 
                 input_mean=None, 
                 input_std=None,
                 target_mean=None,
                 target_std=None,
                 augment=False):
        """Initializes dataset with optional normalization and augmentation."""
        # Load entire dataset
        self.input_all = np.load(input_file)
        self.target_all = np.load(target_file)

        # Store only the required subset of indices
        self.indexes = indexes  

        # Define augmentation (rotations)
        self.rotation_angles = [0, 90, 180, 270]
        self.num_rotations = len(self.rotation_angles)
        self.num_patches = len(self.indexes)  # Only count selected patches

        self.normalize = normalize
        self.input_mean = input_mean
        self.input_std = input_std
        self.target_mean = target_mean
        self.target_std = target_std
        self.augment = augment

    def __len__(self):
        """Returns total number of augmented patches."""
        return self.num_patches * self.num_rotations

    def __getitem__(self, idx):
        """Retrieves an augmented input-target pair."""
        patch_idx = idx // self.num_rotations   
        rotation_idx = idx % self.num_rotations  
        rotation_angle = self.rotation_angles[rotation_idx]

        # Get correct patch index
        patch_index = self.indexes[patch_idx]

        # Select input and target patch
        input_patch = torch.tensor(self.input_all[patch_index], dtype=torch.float32).unsqueeze(0)
        target_patch = torch.tensor(self.target_all[patch_index], dtype=torch.float32).unsqueeze(0)

        # Apply rotation
        input_patch = F.rotate(input_patch, rotation_angle)
        target_patch = F.rotate(target_patch, rotation_angle)

        # Normalize if required
        if self.normalize:
            if self.augment:
                input_patch = input_patch - self.input_mean
                target_patch = target_patch - self.target_mean
            else:
                input_patch = (input_patch - self.input_mean) / self.input_std
                target_patch = (target_patch - self.target_mean) / self.target_std

        return input_patch, target_patch


# Create DataLoaders with Proper Splitting
def create_loaders_rand(input_file, target_file, seed=4, batch_size=32, num_workers=10, normalize=False, augment=False):
    # Load the full dataset to determine size
    input_data = np.load(input_file)
    target_data = np.load(target_file)
    num_patches = input_data.shape[0]

    # Shuffle indices for reproducibility
    np.random.seed(seed)
    indexes = np.arange(num_patches)
    np.random.shuffle(indexes)

    # Define split sizes (80% train, 10% valid, 10% test)
    size_train = int(0.8 * num_patches)
    size_valid = int(0.1 * num_patches)
    size_test = num_patches - size_train - size_valid  

    train_indexes = indexes[:size_train]
    valid_indexes = indexes[size_train:size_train + size_valid]
    test_indexes = indexes[size_train + size_valid:]

    # Compute mean and std using training set only (if needed)
    input_mean, input_std, target_mean, target_std = 0.0, 0.0, 0.0, 0.0
    if normalize:
        input_sum, input_sq_sum, target_sum, target_sq_sum = 0.0, 0.0, 0.0, 0.0
        count = 0

        print("Computing dataset normalization values...")
        for idx in tqdm(train_indexes, desc="Processing training dataset"):
            input_patch = input_data[idx]
            target_patch = target_data[idx]

            input_sum += input_patch.mean()
            input_sq_sum += input_patch.std()

            target_sum += target_patch.mean()
            target_sq_sum += target_patch.std()

            count += 1

        input_mean = input_sum / count
        input_std = input_sq_sum / count

        target_mean = target_sum / count
        target_std = target_sq_sum / count

        print(f"Input Mean: {input_mean:.6f}, Input Std: {input_std:.6f}")
        print(f"Target Mean: {target_mean:.6f}, Target Std: {target_std:.6f}")

    # Create datasets with normalization values
    train_dataset = CMBDataset_random(input_file, target_file, train_indexes, 
                                      normalize=normalize, input_mean=input_mean, input_std=input_std, 
                                      target_mean=target_mean, target_std=target_std, augment=augment)
    
    valid_dataset = CMBDataset_random(input_file, target_file, valid_indexes, 
                                      normalize=normalize, input_mean=input_mean, input_std=input_std, 
                                      target_mean=target_mean, target_std=target_std, augment=augment)
    
    test_dataset = CMBDataset_random(input_file, target_file, test_indexes, 
                                     normalize=normalize, input_mean=input_mean, input_std=input_std, 
                                      target_mean=target_mean, target_std=target_std, augment=augment)

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    return train_loader, valid_loader, test_loader


class CMBPatchesDataset(torch.utils.data.Dataset):
    def __init__(self, image_dict, freq_names=freq_names, dataset_type='train', transform=None, 
                 mean_input=None, std_input=None, mean_target=None, std_target=None, normalize=True, one_patch=False, remove_mean=True, gpu=False):
        assert dataset_type in ['train', 'valid', 'test'], "dataset_type must be one of 'train', 'valid', or 'test'."

        self.num_channels = len(freq_names)
        self.image_dict = image_dict
        self.dataset_type = dataset_type
        self.input_patches = image_dict[dataset_type]['input']
        self.target_patches = image_dict[dataset_type]['target']
        self.transform = transform
        self.rotation_angles = [0, 90, 180, 270]  # Rotations to apply only on 'train'
        self.normalize = normalize
        self.one_patch = one_patch
        self.remove_mean=remove_mean

        if gpu:
            device = torch.device("cuda")
            self.input_patches = image_dict[dataset_type]['input'].to(device)
            self.target_patches = image_dict[dataset_type]['target'].to(device)

        print(f"{dataset_type}, normalization: {self.normalize}, remove_mean: {self.remove_mean}")

        # Compute the mean and std only for the training data if they are not passed
        if self.normalize == True:
            print(f"normalization true: {self.dataset_type}!")
            if mean_input is None and std_input is None and mean_target is None and std_target is None:
                self.mean_input, self.std_input, self.mean_target, self.std_target = self.compute_mean_std()
                print(self.mean_input, self.std_input, self.mean_target, self.std_target)
            else:
                # Use precomputed mean and std
                self.mean_input = mean_input
                self.std_input = std_input
                self.mean_target = mean_target
                self.std_target = std_target

            print("self mean and std (input):", self.mean_input, self.std_input)
                
            self.normalize_input  = v2.Normalize(mean=self.mean_input, std=self.std_input)
            self.normalize_target = v2.Normalize(mean=self.mean_target, std=self.std_target)
            normalized_input = self.normalize_input(self.input_patches)
            
            print(normalized_input.mean(), normalized_input.std())
            
            # Validate normalization by checking mean and std of normalized data
            self.validate_normalization()
            
        elif self.normalize == False or self.normalize == None:
            print(f"normalization False {self.dataset_type}!: {self.normalize}")
            
    def validate_normalization(self):
        print(f"Validating normalization for {self.dataset_type}...")
        
        # Get a sample of input and target patches
        sample_input = self.input_patches
        sample_target = self.target_patches

        #input_mean, input_std, target_mean, target_std = self.compute_mean_std()
    
        # Print the statistics
        print(f"Original input mean: {self.mean_input}")
        print(f"Original input std: {self.std_input}")
        print(f"Original target mean: {self.mean_target}")
        print(f"Original target std: {self.std_target}")


        # Rotate
        # sample_input = F.rotate(sample_input, rotation_angle)

        # Normalize the samples
        normalized_input = self.normalize_input(sample_input)
        #print("norm shape: ", normalized_input.shape)
        # print("manually normalizing")
        # normalized_input = sample_input.clone()
        # for channel in range(np.shape(sample_input)[1]):
        #     normalized_input[:, channel, :, :] = (sample_input[:, channel, :, :] - self.mean_input[channel]) / self.std_input[channel]
                
        normalized_target = self.normalize_target(sample_target)

        # # Compute mean and std for the normalized data
        # input_mean, input_std = [], []
        # for channel in range(self.num_channels):
        #     train_input_channel_i = normalized_input[:, channel, :, :]
        #     mean, std = torch.mean(train_input_channel_i).item(), torch.std(train_input_channel_i).item()
        #     print(mean, std)
        #     input_mean.append(mean)
        #     input_std.append(std)
    
        # #input_mean = torch.mean(normalized_input, dim=(0, 2, 3))
        # #input_std = torch.std(normalized_input, dim=(0, 2, 3))
        # target_mean = torch.mean(normalized_target, dim=(0, 2, 3))
        # target_std = torch.std(normalized_target, dim=(0, 2, 3))

        # Calculate mean and std for the input data
        print(normalized_input.shape)
        if normalized_input.shape[1] == 1:  # Single channel (grayscale)
            input_mean = [torch.mean(normalized_input).item()]
            input_std = [torch.std(normalized_input).item()]
        else:  # Multiple channels
            input_mean = torch.mean(normalized_input, dim=(0, 2, 3))  # Mean per channel
            input_std = torch.std(normalized_input, dim=(0, 2, 3))    # Std per channel
    
        # Calculate mean and std for the target data
        if normalized_target.shape[1] == 1:  # Single channel (grayscale)
            target_mean = [torch.mean(normalized_target).item()]
            target_std = [torch.std(normalized_target).item()]
        else:  # Multiple channels
            target_mean = torch.mean(normalized_target, dim=(0, 2, 3))  # Mean per channel
            target_std = torch.std(normalized_target, dim=(0, 2, 3))    # Std per channel

        # Print the statistics
        print(f"Normalized input mean per channel: {input_mean}")
        print(f"Normalized input std per channel: {input_std}")
        print(f"Normalized target mean: {target_mean}")
        print(f"Normalized target std: {target_std}")
        print("")
        
    def __len__(self):
        if self.dataset_type == 'train':
            return len(self.input_patches) * len(self.rotation_angles)
        else:
            return len(self.input_patches)  # No rotations for 'valid' and 'test'

    # def __getitem__(self, idx):
    #     # Get the input and target patches
    #     if self.dataset_type == 'train':
    #         patch_idx = idx // len(self.rotation_angles)   # Original patch index
    #         rotation_idx = idx % len(self.rotation_angles)  # Rotation index
    #         rotation_angle = self.rotation_angles[rotation_idx]
    
    #         input_patch  = self.input_patches[patch_idx].float()
    #         target_patch = self.target_patches[patch_idx].float()
    
    #         # Apply rotation for training data only
    #         input_patch = F.rotate(input_patch, rotation_angle)
    #         target_patch = F.rotate(target_patch, rotation_angle)
    #     else:
    #         input_patch  = self.input_patches[idx].float()
    #         target_patch = self.target_patches[idx].float()
    
    #     # Apply transforms if provided
    #     if self.transform is not None:
    #         input_patch = self.transform(input_patch)
    #         target_patch = self.transform(target_patch)
    
    #     # Normalize if self.normalize is True
    #     if self.normalize:
    #         input_patch = self.normalize_input(input_patch)
    #         target_patch = self.normalize_target(target_patch)

    #     return input_patch, target_patch

    def __getitem__(self, idx):
        # Get the input and target patches. idx found using the EFFECTIVE length of dataset given by __len__
        
        if self.dataset_type == 'train':
            if self.one_patch == True:
                # Force retrieval of the same patch (e.g., patch at index 1) for overfitting
                fixed_patch_idx = 1  # Change this to any fixed index you'd like (for example, patch 1)
                #print("fixing patch index: ", fixed_patch_idx)
                patch_idx = fixed_patch_idx  # Use the fixed patch index
    
                input_patch  = self.input_patches[patch_idx].float()
                target_patch = self.target_patches[patch_idx].float()

                # File paths
                input_patch_path = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/overfit_input_patch.npy"
                target_patch_path = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/overfit_target_patch.npy"
            
                # Check if files exist before saving
                if not os.path.exists(input_patch_path) or not os.path.exists(target_patch_path):
                    # Convert to NumPy arrays
                    input_patch_np = input_patch.cpu().numpy()
                    target_patch_np = target_patch.cpu().numpy()
            
                    # Save the patches
                    np.save(input_patch_path, input_patch_np)
                    np.save(target_patch_path, target_patch_np)
            
                    print("Saved:", input_patch_path, "and", target_patch_path)
    
                return input_patch, target_patch
                
            else:
                patch_idx = idx // len(self.rotation_angles)   # Original patch index
                rotation_idx = idx % len(self.rotation_angles)  # Rotation index
                rotation_angle = self.rotation_angles[rotation_idx]
        
                input_patch  = self.input_patches[patch_idx].float()
                target_patch = self.target_patches[patch_idx].float()
        
                # Apply rotation for training data only
                input_patch = F.rotate(input_patch, rotation_angle)
                target_patch = F.rotate(target_patch, rotation_angle)
        else:
            #print(self.dataset_type, "idx: ", idx)
            input_patch  = self.input_patches[idx].float()
            target_patch = self.target_patches[idx].float()
    
        # Apply transforms if provided
        if self.transform is not None:
            input_patch = self.transform(input_patch)
            target_patch = self.transform(target_patch)
    
        # Normalize if self.normalize is True
        if self.remove_mean == True:
            #print(f"only removing mean! using std = {factor_input} to normalize")
            factor_input = torch.tensor(self.std_input)
            factor_target = torch.tensor(self.std_target)
                
        else:
            factor_input, factor_target = 1.0, 1.0
            
                
        if self.normalize:
            #print("performing normalization")
            input_patch = self.normalize_input(input_patch)*factor_input
            target_patch = self.normalize_target(target_patch)*factor_target
        #elif not self.normalize:
            #print("not performing normalization")

        return input_patch, target_patch

    def compute_mean_std(self):

        # Get a sample of input and target patches
        sample_input = self.input_patches.float()
        sample_target = self.target_patches.float()
    
        # Calculate mean and std for the input data
        if sample_input.shape[1] == 1:  # Single channel (grayscale)
            input_mean = [torch.mean(sample_input).item()]
            input_std = [torch.std(sample_input).item()]
        else:  # Multiple channels
            input_mean = torch.mean(sample_input, dim=(0, 2, 3))  # Mean per channel
            input_std = torch.std(sample_input, dim=(0, 2, 3))    # Std per channel
    
        # Calculate mean and std for the target data
        if sample_target.shape[1] == 1:  # Single channel (grayscale)
            target_mean = [torch.mean(sample_target).item()]
            target_std = [torch.std(sample_target).item()]
        else:  # Multiple channels
            target_mean = torch.mean(sample_target, dim=(0, 2, 3))  # Mean per channel
            target_std = torch.std(sample_target, dim=(0, 2, 3))    # Std per channel
    
        # Print the statistics
        print(f"Original input mean: {input_mean}")
        print(f"Original input std: {input_std}")
        print(f"Original target mean: {target_mean}")
        print(f"Original target std: {target_std}")

        return input_mean, input_std, target_mean, target_std

    # def compute_mean_std(self):
    #     # Initialize counters for pixel sum and squared sum for input and target
    #     N_channels = (self.image_dict['train']['input'].shape)[1]
    #     # input_pixel_sum = torch.zeros(N_channels)  
    #     # input_pixel_squared_sum = torch.zeros(N_channels)

    #     # Do one channel at a time and append means/stds to list..
    #     input_pixel_sum = torch.zeros(1)  
    #     input_pixel_squared_sum = torch.zeros(1)
        
    #     target_pixel_sum = torch.zeros(1)  # 1 channel for target (ILC residual)
    #     target_pixel_squared_sum = torch.zeros(1)
        
    #     total_input_pixels = 0
    #     total_target_pixels = 0

    #     """
    #     # Example tensor of shape (N, C, H, W)
    #     # Ex) N=10 (10 images), C=4 (4 channels), H=256, W=256 (image dimensions)
    #     tensor = torch.randn(10, 4, 256, 256)  # Example tensor with random values
        
    #     # Compute mean and std across the batch (N), height (H), and width (W) dimensions
    #     mean = torch.mean(tensor, dim=(0, 2, 3))  # Compute mean for each channel
    #     std = torch.std(tensor, dim=(0, 2, 3))    # Compute std for each channel
        
    #     # Convert the mean and std to lists (for each channel)
    #     mean_list = mean.tolist()  # List of means for each channel
    #     std_list = std.tolist()    # List of stds for each channel
        
    #     # Output the mean and std values
    #     print("Mean per channel:", mean_list)
    #     print("Standard deviation per channel:", std_list)

    #     """
    #     print("Computing mean and std of rotated train set")
        
    #     # Iterate through the training dataset and apply rotations
    #     train_inputs, train_targets = self.image_dict['train']['input'], self.image_dict['train']['target']
    #     """
    #     for input_patch, target_patch in zip(train_inputs, train_targets):
    #         for angle in self.rotation_angles:
    #             rotated_input = F.rotate(input_patch, angle) # Shape: [C, H, W]
    #             rotated_target = F.rotate(target_patch, angle) # Shape: [1, H, W]
 
    #             # Accumulate pixel sums and squared sums for the input and target separately
    #             input_pixel_sum += torch.sum(rotated_input, dim=(1, 2))
    #             input_pixel_squared_sum += torch.sum(rotated_input**2, dim=(1, 2))
                
    #             target_pixel_sum += torch.sum(rotated_target, dim=(1,2))
    #             target_pixel_squared_sum += torch.sum(rotated_target**2, dim=(1,2))
    
    #             total_input_pixels += rotated_input.numel()  # total number of pixels in input (C * H * W)
    #             total_target_pixels += rotated_target.numel()  # total number of pixels in target (H * W)
    #     """

    #     input_mean_list, input_std_list = [], []
    #     for channel in range(N_channels):
    #         train_input_channel_i = train_inputs[:, channel, :, :]
    #         mean, std = torch.mean(train_input_channel_i).item(), torch.std(train_input_channel_i).item()
    #         print(mean)
    #         print(std)
    #         input_mean_list.append(mean)
    #         input_std_list.append(std)
            
    #     # input_mean_list, input_std_list = [], []
    #     # for channel in range(N_channels):
    #     #     for input_patch in train_inputs[:, channel, :, :].unsqueeze(1):
            
    #     #         # Accumulate pixel sums and squared sums for the input and target separately
    #     #         input_pixel_sum += torch.sum(input_patch, dim=(1, 2))
    #     #         input_pixel_squared_sum += torch.sum(input_patch**2, dim=(1, 2))
            
    #     #         total_input_pixels += input_patch.numel()  # total number of pixels in input (C * H * W)
        
    #     #     # Compute mean and std for each channel of the input data
    #     #     input_mean = input_pixel_sum / total_input_pixels
    #     #     input_std = torch.sqrt((input_pixel_squared_sum / total_input_pixels) - input_mean**2)
        
    #     #     input_mean_list.append(input_mean.item())
    #     #     input_std_list.append(input_std.item())

    #     # for input_patch, target_patch in zip(train_inputs, train_targets):
    #     #     #for angle in self.rotation_angles:
    #     #         #rotated_input = F.rotate(input_patch, angle) # Shape: [C, H, W]
    #     #         #rotated_target = F.rotate(target_patch, angle) # Shape: [1, H, W]
 
    #     #     # Accumulate pixel sums and squared sums for the input and target separately
    #     #     input_pixel_sum += torch.sum(input_patch, dim=(1, 2))
    #     #     input_pixel_squared_sum += torch.sum(input_patch**2, dim=(1, 2))
            
    #     #     target_pixel_sum += torch.sum(target_patch, dim=(1,2))
    #     #     target_pixel_squared_sum += torch.sum(target_patch**2, dim=(1,2))

    #     #     total_input_pixels += input_patch.numel()  # total number of pixels in input (C * H * W)
    #     #     total_target_pixels += target_patch.numel()  # total number of pixels in target (H * W)

    #     for target_patch in train_targets:
    #         #for angle in self.rotation_angles:
    #             #rotated_input = F.rotate(input_patch, angle) # Shape: [C, H, W]
    #             #rotated_target = F.rotate(target_patch, angle) # Shape: [1, H, W]
            
    #         target_pixel_sum += torch.sum(target_patch, dim=(1,2))
    #         target_pixel_squared_sum += torch.sum(target_patch**2, dim=(1,2))
        
    #         total_target_pixels += target_patch.numel()  # total number of pixels in target (H * W)
        
    #     # Compute mean and std for the target data
    #     target_mean = target_pixel_sum / total_target_pixels
    #     target_std = torch.sqrt((target_pixel_squared_sum / total_target_pixels) - target_mean**2)
    
    #     # Return as lists (input mean/std for each channel, target mean/std for the target channel)
    #     # print(f"input means: {input_mean_list}")
    #     # print(f"input stds: {input_std_list}")
    #     # print(f"target mean: {target_mean.tolist()}")
    #     # print(f"target std: {target_std.tolist()}")
        
    #     return input_mean_list, input_std_list, target_mean.tolist(), target_std.tolist()

from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

class CMBDataModule(LightningDataModule):
    def __init__(self, data_splits, batch_size=32, transform=None, freq_names=freq_names):
        """
        DataModule for CMB patches.

        Args:
            data_splits (dict): Dictionary containing 'train', 'val', and 'test' splits.
                                Each split is a dictionary of frequency channels.
            batch_size (int): Batch size for DataLoaders.
            num_workers (int): Number of workers for DataLoaders.
            transform (callable, optional): Transformations to apply to the patches.
        """
        super().__init__()
        self.data_splits = data_splits
        self.batch_size = batch_size
        self.num_workers = int(os.cpu_count()/2)
        self.transform = transform
        self.freq_names = freq_names

    def setup(self, stage=None):
        """
        Sets up datasets for different stages. 
        For each freq channel, get the training data (from first 3 quads) and
        make dataset object for it: train_dataset.
        
        """
        # Training data - list of datasets
        # call the AugmentedDataset, use this to input to dataloader later
        self.train_dataset = CMBPatchesDataset(image_dict=self.data_splits, freq_names=self.freq_names, dataset_type='train', transform=self.transform)
        
        # Get the mean and std from the training set
        mean_input, std_input, mean_target, std_target = self.train_dataset.mean_input, self.train_dataset.std_input, self.train_dataset.mean_target, self.train_dataset.std_target

        # Validation 
        self.valid_dataset = CMBPatchesDataset(image_dict=self.data_splits, freq_names=self.freq_names, 
                                               dataset_type='valid',
                                               mean_input=mean_input, 
                                               std_input=std_input, 
                                               mean_target=mean_target, 
                                               std_target=std_target)

        # Test
        self.test_dataset = CMBPatchesDataset(image_dict=self.data_splits, freq_names=self.freq_names,
                                         dataset_type='test', 
                                         mean_input=mean_input, 
                                         std_input=std_input, 
                                         mean_target=mean_target, 
                                         std_target=std_target)
        
    def train_dataloader(self):
        """
        Returns DataLoader for training data.
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )
      
    def val_dataloader(self):
        """
        Returns DataLoader for validation data.
        """
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def test_dataloader(self):
        """
        Returns DataLoader for test data.
        """
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

# # Create dataloaders for train, valid, test
def create_loaders(datasets, seed, batch_size, num_workers, worker_init_fn=None):

    train_dataset = datasets['train']
    valid_dataset = datasets['valid']
    test_dataset  = datasets['test']

    torch.manual_seed(seed)
    train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers
        )
    
    valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        worker_init_fn=worker_init_fn
        )
    
    test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        worker_init_fn=worker_init_fn
        )

    return train_loader, valid_loader, test_loader
