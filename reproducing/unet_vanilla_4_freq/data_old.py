from common_vars import *
from astropy.coordinates import Galactic
import astropy.units as u
from sklearn.model_selection import train_test_split

def get_quadrants(map, nside):
    
    # Get pixel coordinates in Galactic coordinates (l, b)
    pix = np.arange(hp.nside2npix(nside))  # Pixel indices
    theta, phi = hp.pix2ang(nside, pix)  # Theta and phi for each pixel
    
    # Convert to Galactic coordinates
    l, b = np.degrees(phi), np.degrees(np.pi/2 - theta)  # l and b in degrees
    
    # Define quadrants (splitting based on longitude and latitude)
    q1_mask = (l >= 0) & (l < 90) & (b >= 0) & (b < 90)
    q1_pixels = pix[q1_mask]
    
    q2_mask = (l >= 90) & (l < 180) & (b >= 0) & (b < 90)
    q2_pixels = pix[q2_mask]
    
    q3_mask = (l >= 180) & (l < 270) & (b >= 0) & (b < 90)
    q3_pixels = pix[q3_mask]
    
    q4_mask = (l >= 270) & (l < 360) & (b >= 0) & (b < 90)
    q4_pixels = pix[q4_mask]
    
    # Extract the map data for each quadrant:
    q1_map = map[q1_pixels]
    q2_map = map[q2_pixels]
    q3_map = map[q3_pixels]
    q4_map = map[q4_pixels]

    return [q1_map, q2_map, q3_map, q4_map]

def gen_patches(map, nside, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, quad, freq, label):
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
    print("Patches shape: ", patches.shape)
    visualize_patches(patches, quad, freq, f"{label}_original")

    # Remove patches at poles
    print("Removing patches at poles!")
    patches = np.delete(patches, 0, axis=0)
    patches = np.delete(patches, -1, axis=0)
    
    patches_shape = patches.shape
    print("Patches shape after pole removal: ", patches_shape)
    visualize_patches(patches, quad, freq, f"{label}_no_poles")

    # Remove null patches
    # Reshape to merge the first two dimensions (8*15=120 images)
    flat_data = patches.reshape(-1, patches_shape[-1], patches_shape[-1])
    
    # Identify non-zero images (images where not all pixel values are zero)
    non_zero_images = flat_data[np.any(flat_data != 0, axis=(1, 2))]
    visualize_patches(non_zero_images, quad, freq, f"{label}_no_nulls")

    # Output shape is (N, 256, 256), where N is the number of non-zero images
    print("Patches shape after removal: ", non_zero_images.shape)
    
    return car_map, make_tensor(non_zero_images)

# Visualize patches 
def visualize_patches(patches, quad=0, freq=93.0, label='Original'):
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
    plt.suptitle(f"{freq} GHz | Quad {quad} | {label}")
    
    # Save the plot
    save_plot(directory, f"patches_{quad}_{freq}_{label}")
    
def create_dataset(map_quadrants, freq_obs, 
                   res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels):
    """
    Dataset (dict) structure:
    freq channel 1: {
                    "input": {
                            Q1 = [patches]
                            Q2 = [patches] 
                            ...
                            }, 
                    "target": {
                            Q1 = [patches]
                            Q2 = [patches] 
                            ...
                            }
                    }
    freq channel 2: {
                    "input": {
                            Q1 = [patches]
                            Q2 = [patches] 
                            ...
                            }, 
                    "target": {
                            Q1 = [patches]
                            Q2 = [patches] 
                            ...
                            }
                    }
    ...

    """
    
    dataset = {f'{freq}GHz': {"input": {}, "target": {}} for freq in freq_obs}
    
    for i, freq in enumerate(freq_obs):
        
        # Input (Fhat) patches
        quad_patches_input = []
        label = "input"
        for j, quadrant in enumerate(map_quadrants[f'{freq_obs[i]}GHz']['input']):
            # CAR projection of each quadrant
            car_map, patches = gen_patches(quadrant, nside, res_arcmin, stamp_size_pixels, 
                                           taper_width_pixels, pad_width_pixels, j, freq, label)
            
            quad_patches_input.append(patches)
            
            # Save CAR projections
            print(f"saving input car map: freq {freq} // quad {j}")
            np.save(f"{directory}/CAR_Projections_{freq}_Fhat_quad_{j}", np.array(car_map))
            
        # Target (ILC residual) patches
        quad_patches_output = []
        label="target"
        for j, quadrant in enumerate(map_quadrants[f'{freq_obs[i]}GHz']['target']):
            # CAR projection of each quadrant
            car_map, patches = gen_patches(quadrant, nside, res_arcmin, stamp_size_pixels, 
                                           taper_width_pixels, pad_width_pixels, j, freq, label)
            quad_patches_output.append(patches)
            
            # Save CAR projections
            print(f"saving target car map: freq {freq} // quad {j}")
            np.save(f"{directory}/CAR_Projections_{freq}_ILC_resid_quad_{j}", np.array(car_map))
        
        dataset[f'{freq}GHz']['input']  = quad_patches_input    
        dataset[f'{freq}GHz']['target'] = quad_patches_output    

    return dataset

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
        # list of 4 arrays. each array is (X, Y, H, W), where X,Y = indices of patch, H,W = dim of patch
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

    train_val_target = torch.from_numpy(np.array(target_patches[:3]))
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

import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms import functional as F
from torchvision.transforms import ToTensor

class CMBPatchesDataset(torch.utils.data.Dataset):
    def __init__(self, image_dict, dataset_type='train', transform=None, 
                 mean_input=None, std_input=None, mean_target=None, std_target=None):
        assert dataset_type in ['train', 'valid', 'test'], "dataset_type must be one of 'train', 'valid', or 'test'."

        self.image_dict = image_dict
        self.dataset_type = dataset_type
        self.input_patches = image_dict[dataset_type]['input']
        self.target_patches = image_dict[dataset_type]['target']
        self.transform = transform
        self.rotation_angles = [0, 90, 180, 270]  # Rotations to apply only on 'train'

        # Compute the mean and std only for the training data if they are not passed
        if mean_input is None and std_input is None and mean_target is None and std_target is None:
            self.mean_input, self.std_input, self.mean_target, self.std_target = self.compute_mean_std()
        else:
            # Use precomputed mean and std
            self.mean_input = mean_input
            self.std_input = std_input
            self.mean_target = mean_target
            self.std_target = std_target

        self.normalize_input  = v2.Normalize(mean=self.mean_input, std=self.std_input)
        self.normalize_target = v2.Normalize(mean=self.mean_target, std=self.std_target)
        
    def __len__(self):
        if self.dataset_type == 'train':
            return len(self.input_patches) * len(self.rotation_angles)
        else:
            return len(self.input_patches)  # No rotations for 'valid' and 'test'

    def __getitem__(self, idx):
        # Apply rotations only for training data
        if self.dataset_type == 'train':
            patch_idx = idx // len(self.rotation_angles)   # Original patch index
            rotation_idx = idx % len(self.rotation_angles)  # Rotation index
            rotation_angle = self.rotation_angles[rotation_idx]

            input_patch  = self.input_patches[patch_idx].float()
            target_patch = self.target_patches[patch_idx].float()

            # Apply the rotation
            rotated_input = F.rotate(input_patch, rotation_angle)
            rotated_target = F.rotate(target_patch, rotation_angle)

            # Apply other transforms
            if self.transform is not None:
                rotated_input = self.transform(rotated_input)
                rotated_target = self.transform(rotated_target)

            # Normalize the images using the computed mean and std (used for all datasets)
            transform_input    = self.normalize_input(rotated_input)
            transform_target   = self.normalize_target(rotated_target)

        else:
            # Apply other transforms
            if self.transform is not None:
                transform_input = self.transform(self.input_patches[idx].float())
                transform_target = self.transform(self.target_patches[idx].float())

                # Normalize the images using the computed mean and std (used for all datasets)
                transform_input    = self.normalize_input(transform_input)
                transform_target   = self.normalize_target(transform_target)

            else:
                # Normalize the images using the computed mean and std (used for all datasets)
                transform_input    = self.normalize_input(self.input_patches[idx].float())
                transform_target   = self.normalize_target(self.target_patches[idx].float())

        return transform_input, transform_target

    def compute_mean_std(self):
        # Initialize counters for pixel sum and squared sum for input and target
        N_channels = (self.image_dict['train']['input'].shape)[1]
        input_pixel_sum = torch.zeros(N_channels)  
        input_pixel_squared_sum = torch.zeros(N_channels)
        
        target_pixel_sum = torch.zeros(1)  # 1 channel for target (ILC residual)
        target_pixel_squared_sum = torch.zeros(1)
        
        total_input_pixels = 0
        total_target_pixels = 0

        """
        # Example tensor of shape (N, C, H, W)
        # Ex) N=10 (10 images), C=4 (4 channels), H=256, W=256 (image dimensions)
        tensor = torch.randn(10, 4, 256, 256)  # Example tensor with random values
        
        # Compute mean and std across the batch (N), height (H), and width (W) dimensions
        mean = torch.mean(tensor, dim=(0, 2, 3))  # Compute mean for each channel
        std = torch.std(tensor, dim=(0, 2, 3))    # Compute std for each channel
        
        # Convert the mean and std to lists (for each channel)
        mean_list = mean.tolist()  # List of means for each channel
        std_list = std.tolist()    # List of stds for each channel
        
        # Output the mean and std values
        print("Mean per channel:", mean_list)
        print("Standard deviation per channel:", std_list)

        """
        print("Computing mean and std of rotated train set")
        
        # Iterate through the training dataset and apply rotations
        train_inputs, train_targets = self.image_dict['train']['input'], self.image_dict['train']['target']
        for input_patch, target_patch in zip(train_inputs, train_targets):
            for angle in self.rotation_angles:
                rotated_input = F.rotate(input_patch, angle) # Shape: [C, H, W]
                rotated_target = F.rotate(target_patch, angle) # Shape: [1, H, W]
 
                # Accumulate pixel sums and squared sums for the input and target separately
                input_pixel_sum += torch.sum(rotated_input, dim=(1, 2))
                input_pixel_squared_sum += torch.sum(rotated_input**2, dim=(1, 2))
                
                target_pixel_sum += torch.sum(rotated_target, dim=(1,2))
                target_pixel_squared_sum += torch.sum(rotated_target**2, dim=(1,2))
    
                total_input_pixels += rotated_input.numel()  # total number of pixels in input (C * H * W)
                total_target_pixels += rotated_target.numel()  # total number of pixels in target (H * W)
    
        # Compute mean and std for each channel of the input data
        input_mean = input_pixel_sum / total_input_pixels
        input_std = torch.sqrt((input_pixel_squared_sum / total_input_pixels) - input_mean**2)
    
        # Compute mean and std for the target data
        target_mean = target_pixel_sum / total_target_pixels
        target_std = torch.sqrt((target_pixel_squared_sum / total_target_pixels) - target_mean**2)
    
        # Return as lists (input mean/std for each channel, target mean/std for the target channel)
        print(f"input means: {input_mean.tolist()}")
        print(f"input stds: {input_std.tolist()}")
        print(f"target mean: {target_mean.tolist()}")
        print(f"target std: {target_std.tolist()}")
        
        return input_mean.tolist(), input_std.tolist(), target_mean.tolist(), target_std.tolist()

from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule

class CMBDataModule(LightningDataModule):
    def __init__(self, data_splits, batch_size=32, transform=None):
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

    def setup(self, stage=None):
        """
        Sets up datasets for different stages. 
        For each freq channel, get the training data (from first 3 quads) and
        make dataset object for it: train_dataset.
        
        """
        # Training data - list of datasets
        # call the AugmentedDataset, use this to input to dataloader later
        self.train_dataset = CMBPatchesDataset(image_dict=self.data_splits, dataset_type='train', transform=self.transform)
        
        # Get the mean and std from the training set
        mean_input, std_input, mean_target, std_target = self.train_dataset.mean_input, self.train_dataset.std_input, self.train_dataset.mean_target, self.train_dataset.std_target

        # Validation 
        self.valid_dataset = CMBPatchesDataset(image_dict=self.data_splits, 
                                               dataset_type='valid',
                                               mean_input=mean_input, 
                                               std_input=std_input, 
                                               mean_target=mean_target, 
                                               std_target=std_target)

        # Test
        self.test_dataset = CMBPatchesDataset(image_dict=self.data_splits,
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

# Create dataloaders for train, valid, test
def create_loaders(datasets, seed, batch_size, num_workers):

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
            num_workers=num_workers
        )
    
    test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )

    return train_loader, valid_loader, test_loader

