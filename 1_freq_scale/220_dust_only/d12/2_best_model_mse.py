import numpy as np
import matplotlib.pyplot as plt
import optuna
import torch
import pickle
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, ModuleList
import sys, os
import time 
import pickle 

# Add the path of main dir to the system path
main_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
optuna_dir = main_dir+"/optuna/train_pp"
sys.path.append(os.path.abspath(main_dir))

import architecture
import data
import common_vars
from common_vars import *

# Add path of slurm
slurm_num=10
slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq/optuna/train_pp/slurm{slurm_num}"
# sys.path.append(os.path.abspath(slurm_dir))
#%cd $slurm_dir
os.chdir(slurm_dir)

################################### INPUT #####################################
# Optuna input
study_name = 'ILC_ML_pp'
storage    = 'sqlite:///./database.db'
model_rank = 1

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

# Use GPUs 
if torch.cuda.is_available():
    print("CUDA Available")
    device = torch.device('cuda')
else:
    print('CUDA Not Available')
    device = torch.device('cpu')   

# Get Optuna parameters
def read_database(storage, study_name, model_rank):

    # load the optuna study
    study = optuna.load_study(study_name=study_name, storage=storage)

    # get the scores of the study trials
    values = np.zeros(len(study.trials))
    completed = 0
    for i,t in enumerate(study.trials):
        values[i] = t.value
        if t.value is not None:  completed += 1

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

# load model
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
        raise Exception('model doesnt exist!!!')
        
    network_total_params = sum(p.numel() for p in model.parameters())
    print('total number of parameters in the model = %d'%network_total_params)
    
    return model

def denormalize(inputs, targets, predictions):

    input_mean = [0.12784153048700136, 0.2723305281328682, 0.8040787590335223, 1.8362576411468257] 
    input_std = [1.9754622761865346, 4.443631621959182, 14.423960413241652, 35.24276126291022]
    
    target_mean = -0.005378828849643469
    target_std  = 0.07710282504558563
    
    # Remove normalization
    denormalized_inputs = inputs.clone()
    denormalized_targets = targets.clone()
    denormalized_predictions = predictions.clone()
    
    for channel in range(inputs.shape[1]):
        denormalized_inputs[:, channel, :, :] = (inputs[:, channel, :, :]* input_std[channel])+input_mean[channel]
        
    denormalized_targets     = (targets * target_std)+target_mean
    denormalized_predictions = (predictions * target_std)+target_mean

    return denormalized_inputs, denormalized_targets, denormalized_predictions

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

# Load best model
unet_model = load_model(storage, study_name, model_rank, device)

# Find validation and test loss
def loss_func(true, pred_residuals):
    epsilon = 1e-6
    N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon # this normalization could lead to large neg. values
    pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
    #loss = torch.sum(pixel_sum/torch.abs(N), dim=0)
    #return loss#.mean()
    per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
    mean_loss = per_sample_loss.mean()  # Average across samples in batch
    return mean_loss

# Validation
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
loss_valid /= count # Average across all batches
t1 = time.time()
print(f"  Validation took {t1 - t0:.2f} seconds")
    
# TEST
t0 = time.time()
loss_test = 0.0
count = 0
test_ilc_mse, test_nn_mse = [], []
with torch.no_grad():
    for i, batch in enumerate(test_loader):
        x, y = batch
        x, y = x.to(device), y.to(device)
        pred_residuals = unet_model(x)
        loss = loss_func(y, pred_residuals)
        loss_test += loss.cpu().detach().numpy()
        count += 1
        # if i == 0:
        #     inputs, targets, predictions = x, y, pred_residuals
        inputs, targets, predictions = x, y, pred_residuals
        denormalized_inputs, denormalized_targets, denormalized_predictions = denormalize(inputs, targets, predictions)
        
        for one_ilc_residual in denormalized_targets:
            MSE = torch.sum(one_ilc_residual**2) / (256**2)
            test_ilc_mse.append(MSE.cpu().detach().numpy())

        for one_ilc_residual in denormalized_predictions:
            MSE = torch.sum(one_ilc_residual**2) / (256**2)
            test_nn_mse.append(MSE.cpu().detach().numpy())   
        
loss_test /= count # Average across all batches
t1 = time.time()
print(f"  Testing took {t1 - t0:.2f} seconds")
test_ilc_mse, test_nn_mse = np.array(test_ilc_mse), np.array(test_nn_mse)

print("-------------------- Loss: Valid and Test ---------------------")
print('%.4e %.4e'%(loss_valid, loss_test))
print("")

print("--------------------- Predicted vs Truth ----------------------")
num, lr, wd = read_database(storage, study_name, model_rank)
print("Saved true and predicted results")

# Function to process each slurm directory and save plot
def process_slurm_directory(slurm_num, study_name, storage, model_rank, device, best_num_grtr):
    # Set up the slurm directory
    slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq/optuna/train_pp/slurm{slurm_num}"
    os.chdir(slurm_dir)

    # Load the model
    unet_model = load_model(storage, study_name, model_rank, device)

    # Initialize lists for storing MSE values
    test_ilc_mse, test_nn_mse, test_pp_ilc_mse = [], [], []

    # Evaluate the model on the test data (same as in your code)
    unet_model.eval()
    count = 0
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)
            pred_residuals = unet_model(x)

            # Denormalize inputs, targets, and predictions
            denormalized_inputs, denormalized_targets, denormalized_predictions = denormalize(x, y, pred_residuals)

            # Compute MSE for ILC and NN predictions
            for one_ilc_residual in denormalized_targets:
                MSE = torch.sum(one_ilc_residual**2) / (256**2)
                test_ilc_mse.append(MSE.cpu().detach().numpy())

            for (nn_pred, ilc_resid) in zip(denormalized_predictions, denormalized_targets):
                nn_corrected = ilc_resid - nn_pred
                one_nn_residual = true_cmb - nn_corrected
                MSE = torch.sum(one_nn_residual**2) / (256**2)
                test_nn_mse.append(MSE.cpu().detach().numpy())
            count += 1

            # de-normalize first - function expects batch_size=1
            # x_denorm = denormalize(x.squeeze(), input_type="input")

            # Compute per-patch ILC
            ilc_clean_pp = per_patch_ilc(obs_maps)

            # Compute per-patch ILC
            ilc_clean_pp_resid = true_cmb - ilc_clean_pp
            MSE = torch.sum(ilc_clean_pp_resid**2)/ (256**2)
            test_pp_ilc_mse.append(MSE.cpu().detach().numpy())

    test_ilc_mse, test_nn_mse = np.array(test_ilc_mse), np.array(test_nn_mse)
    num_grtr = 0
    for ilc_mse, nn_mse in zip(test_ilc_mse, test_nn_mse):
        if ilc_mse < nn_mse:
            num_grtr += 1
    print(f"Number of patches with larger NN MSE: {num_grtr}")

    # Extract the model number (j) from the best trial
    num, lr, wd = read_database(storage, study_name, model_rank)
    model_num = num  # This corresponds to the 'model' number for the filename

    if num_grtr < best_num_grtr:
        best_num_grtr = num_grtr
        best_model = unet_model
        best_model_dir = slurm_dir
        best_trial = model_num

    print(f"Best model: {slurm_dir}, {model_num}")
    print("Best model test num_grtr:", best_num_grtr)
    torch.save(best_model.state_dict(), f"{optuna_dir}/best_overall_model_numgrtr.pt")

    # Plot the results
    plt.figure(figsize=(10, 6), dpi=600)
    plt.scatter(test_ilc_mse, test_nn_mse, alpha=0.6)
    plt.title(rf"MSE Comparison: (slurm{slurm_num}, model{model_num})")  
    plt.plot([0, 1], [0, 1], color='blue', linewidth=0.5, label="x=y")
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel(rf'ILC MSE [$\mu K^2$]')
    plt.ylabel(rf'NN MSE [$\mu K^2$]')
    plt.xlim([0.0, 0.1])
    plt.ylim([0.0, 0.1])
    plt.text(0.01, 0.08, rf"NN MSE $>$ ILC MSE: {num_grtr}")
    plt.legend(frameon=True, edgecolor='black', facecolor=(1, 1, 1, 0.5), fontsize=16, fancybox=True)

    # Save the plot as a PDF
    plot_filename = f"mse_comparison_slurm{slurm_num}_model{model_num}.pdf"
    plt.savefig(plot_filename)
    plt.close()

# Main loop over all slurm directories
for slurm_num in range(11):  # Loop over slurm0 to slurm10
    try:
        best_num_grtr = 10000
        process_slurm_directory(slurm_num, study_name, storage, model_rank, device, best_num_grtr)
        print(f"Processed slurm{slurm_num}")
    except Exception as e:
        print(f"Error processing slurm{slurm_num}: {e}")
        continue  # Skip to the next slurm_num
