import numpy as np
import optuna
import torch
import pickle
import torch.nn as nn
from typing import List
import os
import time
import sys

# Add main directory path to system path
main_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
optuna_dir = main_dir+"/optuna"
sys.path.append(os.path.abspath(main_dir))

import architecture
import data
import common_imports
import common_vars
from common_vars import *

# Config
config = {
        "batch_size": 1,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 100, 
        "seed": 4,
        "in_channels": 4,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq',
        "transform": None,
    }

num_epochs   = config["max_epochs"]
batch_size   = config["batch_size"]
seed         = config["seed"]
in_channels  = config["in_channels"]
out_channels = config["out_channels"]
feature_dims = config["feature_dims"]
transform    = config["transform"]
directory    = config["directory"]
num_workers  = int(os.cpu_count()/2)
dataset_path = f"{directory}/X_Y_dataset_nside_{nside}_pp.pkl"

t_start_main = time.time()
# Loop through all subdirectories and find the best model based on Optuna values
num_dirs = 11 # number of slurm subdirs
study_name = 'ILC_ML_pp'
storage = 'sqlite:///./database.db'
model_rank = 0  # choose best model, adjustable
best_model = None
best_loss = float('inf')
best_study_name = None
best_trial = None
best_model_dir = None

# Use GPUs 
if torch.cuda.is_available():
    print("CUDA Available")
    device = torch.device('cuda')
else:
    print('CUDA Not Available')
    device = torch.device('cpu')   

# Get Optuna parameters from a specific study directory
def read_database(storage, study_name, model_rank):

    # load the optuna study
    study = optuna.load_study(study_name=study_name, storage=storage)

    # get the scores of the study trials
    values = np.zeros(len(study.trials))
    completed = 0
    for i, t in enumerate(study.trials):
        values[i] = t.value
        if t.value is not None:  
            completed += 1

    # get the info of the best trial
    indexes = np.argsort(values)
    print("ranked trials: ", indexes)
    for i in [model_rank]: 
        trial = study.trials[indexes[i]]
        print("\nTrial number {}".format(trial.number))
        print("Value: %.5e"%trial.value)
        print(" Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))
        num          = trial.number
        lr           = trial.params['lr']
        wd           = trial.params['wd']

    return num, lr, wd

# Load model from the best trial
def load_model(storage, study_name, model_rank, device):
    # get the best trial from the database
    num, lr, wd = read_database(storage, study_name, model_rank)

    # get the name of the file with the network weights
    f_best_model = 'ILC_ML_%d.pt'%(num)
    print(f_best_model)

    # load the model weights
    model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
    if os.path.exists(f_best_model):
        print("loading model")
        model.load_state_dict(torch.load(f_best_model, map_location=device))
    else:
        raise Exception('Model doesn\'t exist!!!')
        
    network_total_params = sum(p.numel() for p in model.parameters())
    print('Total number of parameters in the model = %d' % network_total_params)
    
    return model, num

# Loss func
def loss_func(true, pred_residuals):
            epsilon = 1e-6
            N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon 
            pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
            per_sample_loss = torch.sum(pixel_sum / N, dim=1)
            mean_loss = per_sample_loss.mean()
            return mean_loss

# Register a handler to save the best model on interrupt
def save_best_model():
    if best_model is not None:
        print(f"Saving the best model (slurm {slurm_dir}, model {best_trial})...")
        torch.save(best_model.state_dict(), "best_overall_model.pt")
        print(f"Saved best model to 'best_overall_model.pt'")
    else:
        print("No model to save. Exiting...")
        sys.exit(0)  # Exit the program

import signal
signal.signal(signal.SIGINT, lambda signum, frame: save_best_model())  # Handle interrupt signal

def ask_exit():
    """Prompt the user for confirmation to exit the process."""
    response = input("Are you sure you want to exit? Press [y] to confirm: ")
    if response.lower() == 'y':
        print("Exiting the process...")
        save_best_model()  # Save the best model before exiting
        sys.exit(0)  # Exit the program
    else:
        print("Resuming process...")

# plot losses and save
def plot_loss(epochs, valid_losses, min_losses):

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, valid_losses, label='Valid Loss', color='blue', linestyle='-', marker='o', linewidth=0.5)
    plt.plot(epochs[::10], min_losses[::10], label='Minimum Valid Loss', color='red', linestyle='--', marker='x', linewidth=0.5)
    plt.title(f"Validation Loss for Model ({i}, {model_num})")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Save the plot
    plt.tight_layout()
    plot_save_path = f"{optuna_dir}/loss_plot_slurm{i}_{model_num}.pdf"
    plt.savefig(plot_save_path, dpi=600)
    print(f"Saved plot: {plot_save_path}")
    plt.close()

    #### LOG PLOT
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, valid_losses, label='Valid Loss', color='blue', linestyle='-', marker='o', linewidth=0.5)
    plt.plot(epochs[::10], min_losses[::10], label='Minimum Valid Loss', color='red', linestyle='--', marker='x', linewidth=0.5)
    plt.title(f"Validation Loss for Model ({i}, {model_num})")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.grid(True, which='both', axis='y')
    plt.grid(True, which='both', axis='x')
    plt.legend()

    # Save the plot
    plt.tight_layout()
    plot_save_path = f"{optuna_dir}/loss_logplot_slurm{i}_{model_num}.pdf"
    plt.savefig(plot_save_path, dpi=600)
    print(f"Saved plot: {plot_save_path}")
    plt.close()

def per_patch_ilc(obs_maps: torch.Tensor) -> torch.Tensor:
    """
    Perform per-patch Internal Linear Combination (ILC) to clean CMB maps from frequency observations.

    Parameters:
    -----------
    obs_map_list : torch.Tensor
        Tensor corresponding to multi-frequency observed patches. 
        All tensors should have the same shape, with the first 
        dimension representing the number of patches in batch.

    Returns:
    --------
    torch.Tensor
        A torch Tensor with the same shape as the input observation maps, containing
        the cleaned CMB patches for each observed patch.
    """
    
    num_freq = obs_maps[0].shape[0]
    num_patches = obs_maps.shape[0]
    patches_ILC_clean = torch.zeros_like(obs_maps)

    # List of input maps from each freq
    cmb_fg_maps = [obs_maps.squeeze()[i] for i in range(num_freq)]
    
    # Covariance matrix of multi-freq maps
    stack = torch.vstack([x.flatten() for x in cmb_fg_maps])
    cov_matrix = torch.cov(stack)
    
    # Compute ILC weights
    freq_scale_factors = torch.ones(num_freq, dtype=torch.float32)  
    inv_cov = torch.linalg.inv(cov_matrix)

    denominator = torch.matmul(freq_scale_factors.T, torch.matmul(inv_cov, freq_scale_factors))
    ILC_w = torch.matmul(freq_scale_factors.T, inv_cov)/ denominator
    
    # print("weights sum: ", torch.sum(ILC_w))
    print("weights: ", ILC_w)
    print("weights (scaled) sum: ", freq_scale_factors.T@ILC_w)

    # Cleaned CMB map: linear combo of frequency maps
    CMB_clean_patch = ILC_w[0] * cmb_fg_maps[0] + ILC_w[1] * cmb_fg_maps[1] + ILC_w[2] * cmb_fg_maps[2]+ ILC_w[3] * cmb_fg_maps[3]
    
    # Append cleaned patch to array
    patch_ILC_clean = CMB_clean_patch.unsqueeze(0)
    #np.save(f"{directory}/ILC_clean_b_map.npy", CMB_clean.numpy())
    #print("\n Saved ILC cleaned map: ", f"{directory}/ILC_clean_b_map.npy")

    return patch_ILC_clean

# Denormalize
def denormalize(input:  torch.Tensor, input_type="input") -> torch.Tensor:
    if input_type == "input":
        # Convert mean and std to torch tensors for broadcasting
        input_mean = torch.tensor([0.12784153048700136, 0.2723305281328682, 0.8040787590335223, 1.8362576411468257], 
                                   dtype=input.dtype, device=input.device)
        input_std = torch.tensor([1.9754622761865346, 4.443631621959182, 14.423960413241652, 35.24276126291022], 
                                  dtype=input.dtype, device=input.device)
        
        # Ensure input is a torch tensor
        if not isinstance(input, torch.Tensor):
            raise ValueError("Input must be a torch tensor.")
        
        # Denormalize each map (assumes input shape: (num_maps, ...))
        denormalized_maps = input.clone()  # Create a copy of the input
        for i in range(len(input_mean)):
            denormalized_maps[i] = (input[i] * input_std[i]) + input_mean[i]
        
        return denormalized_maps

    elif input_type == "target":
        target_mean = torch.tensor(-0.005378828849643469, dtype=input.dtype, device=input.device)
        target_std = torch.tensor(0.07710282504558563, dtype=input.dtype, device=input.device)
        
        # Ensure input is a torch tensor
        if not isinstance(input, torch.Tensor):
            raise ValueError("Input must be a torch tensor.")
        
        # Denormalize target
        target_denormalized = (input * target_std) + target_mean
        return target_denormalized

    else:
        raise ValueError("Invalid input_type. Must be 'input' or 'target'.")

# Dataset creation
t0 = time.time()
with open(dataset_path, 'rb') as file:
    X_Y_dataset = pickle.load(file)

# Split data into train/valid/test
data_splits = data.organize_data_4(freq_names, X_Y_dataset, train_ratio=0.8)
t1 = time.time()
print(f"Data splitting took {t1 - t0:.2f} seconds")

t0 = time.time()
train_dataset = data.CMBPatchesDataset(image_dict=data_splits, dataset_type='train', transform=transform)
mean_input, std_input, mean_target, std_target = train_dataset.mean_input, train_dataset.std_input, train_dataset.mean_target, train_dataset.std_target
valid_dataset = data.CMBPatchesDataset(image_dict=data_splits, dataset_type='valid', mean_input=mean_input, 
                                       std_input=std_input, mean_target=mean_target, std_target=std_target)
test_dataset = data.CMBPatchesDataset(image_dict=data_splits, dataset_type='test', mean_input=mean_input, 
                                      std_input=std_input, mean_target=mean_target, std_target=std_target)
t1 = time.time()
print(f"Dataset creation took {t1 - t0:.2f} seconds")

# Data loaders
t0 = time.time()
torch.manual_seed(seed)
train_loader, valid_loader, test_loader = data.create_loaders({'train': train_dataset, 'valid': valid_dataset, 'test': test_dataset}, 
                                                              seed, batch_size, num_workers)
t1 = time.time()
print(f"Data loader creation took {t1 - t0:.2f} seconds")

###############################################################################################################

try:
    for i in tqdm(range(num_dirs), desc="Processing directories", ncols=100, unit="dir"):
        slurm_dir = f"{optuna_dir}/slurm{i}"
        print(f"Working in {slurm_dir}")
        os.chdir(slurm_dir)

        # Load best model in this subdirectory
        unet_model, model_num = load_model(storage, study_name, model_rank, device)

        # Read training and validation losses
        loss_file_path = f"ILC_ML_{model_num}.txt"
        if os.path.exists(loss_file_path):
            # Load the epoch, train_loss, and valid_loss from the file
            data = np.loadtxt(loss_file_path)
            epochs = data[:, 0]        # First column: epoch numbers
            valid_losses = data[:, 1]  # Second column: valid loss
            min_losses = data[:, 2]    # Third column: min valid loss
        else:
            print(f"Warning: {loss_file_path} not found!")
            continue
        
        # Plot train and valid loss vs epoch
        plot_loss(epochs, valid_losses, min_losses)

        # Validation loss
        t0 = time.time()
        unet_model.eval()
        loss_valid = 0.0
        count = 0
        with torch.no_grad():
            for batch in valid_loader:
                x, y = batch
                x, y = x.to(device), y.to(device)
                pred_residuals = unet_model(x)
                loss = loss_func(y, pred_residuals)
                loss_valid += loss.cpu().detach().numpy()
                count += 1
        loss_valid /= count
        t1 = time.time()
        print(f"Validation took {t1 - t0:.2f} seconds")

        # Test loss
        t0 = time.time()
        loss_test = 0.0
        count = 0
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                x, y = batch
                x, y = x.to(device), y.to(device)
                pred_residuals = unet_model(x)
                loss = loss_func(y, pred_residuals)
                loss_test += loss.cpu().detach().numpy()
                count += 1
        loss_test /= count
        t1 = time.time()
        print(f"Testing took {t1 - t0:.2f} seconds")

        # Compare and store the best model
        print("-------------------- Loss: Valid and Test ---------------------")
        print('%.4e %.4e' % (loss_valid, loss_test))
        print("")

        if loss_test < best_loss:
            best_loss = loss_test
            best_model = unet_model
            best_model_dir = slurm_dir
            best_trial = model_num

    print(f"Best model: {slurm_dir}, {model_num}")
    print("Best model test loss:", best_loss)
    torch.save(best_model.state_dict(), f"{optuna_dir}/best_overall_model.pt")
    
    t_end_main = time.time()
    print(f"Total script took {t_end_main-t_start_main:.2f} seconds")

except KeyboardInterrupt:
    print("Process interrupted, saving the best model...")
    #save_best_model()
    ask_exit()

