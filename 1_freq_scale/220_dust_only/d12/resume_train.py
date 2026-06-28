import numpy as np
import optuna
import torch
import pickle
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, ModuleList
import sys, os

# Add the path of 'folder1' to the system path
main_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(main_dir))

import architecture
import data
import common_vars
from common_vars import *

##################################### INPUT #######################################
config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 10000,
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
dataset_path = f"{directory}/X_Y_dataset_nside_{nside}_pp_gal.pkl"

try:
    with open(dataset_path, 'rb') as file:
        X_Y_dataset = pickle.load(file)
except FileNotFoundError:
    raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
data_splits = data.organize_data_4(freq_names, X_Y_dataset, train_ratio=0.8)

print("num workers: ", num_workers)
# Use GPUs if avaiable
if torch.cuda.is_available():
    print("CUDA Available")
    device = torch.device('cuda')
else:
    print('CUDA Not Available')
    device = torch.device('cpu')

# Optuna Parameters
n_trials   = 1000
study_name = 'ILC_ML_pp_gal'
n_jobs     = 1
storage_m  = 'sqlite:///./database.db'
model_rank = 1

# Get Optuna parameters from a specific study directory
def read_database(storage, study_name, model_rank, best_trial=None):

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

    if best_trial is not None:
        index = np.where(indexes == best_trial)[0][0]
        print(best_trial, index)
        trial = study.trials[best_trial]
        print("trial: ", trial.number)
        print("\nTrial number {}".format(trial.number))
        print("Value: %.5e"%trial.value)
        print(" Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))
        num          = best_trial
        lr           = trial.params['lr']
        wd           = trial.params['wd']

    else:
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

def loss_func(true, pred_residuals):
    epsilon = 1e-6
    N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon
    #print("N_i: ", N)
    pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
    # loss = torch.sum(pixel_sum/N, dim=0)
    # return loss#.mean()
    per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
    mean_loss = per_sample_loss.mean()  # Average across the batch
    return mean_loss

################################# Resume training best model #############################
best_trial=22
best_trial, best_lr, best_wd = read_database(storage_m, study_name, model_rank, best_trial=best_trial)

# Files for saving results and best model
loaded_model =  f'./ILC_ML_{best_trial}.pt'
f_text_file   = f'ILC_ML_{best_trial}_resume.txt'
f_best_model  = f'ILC_ML_best_{best_trial}.pt'

# Create datasets
train_dataset = data.CMBPatchesDataset(image_dict=data_splits, dataset_type='train', transform=transform)

# Get the mean and std from the training set
mean_input, std_input, mean_target, std_target = train_dataset.mean_input, train_dataset.std_input, train_dataset.mean_target, train_dataset.std_target

# Validation 
valid_dataset = data.CMBPatchesDataset(image_dict=data_splits, 
                                       dataset_type='valid',
                                       mean_input=mean_input, 
                                       std_input=std_input, 
                                       mean_target=mean_target, 
                                       std_target=std_target)

# Test
test_dataset = data.CMBPatchesDataset(image_dict=data_splits,
                                 dataset_type='test', 
                                 mean_input=mean_input, 
                                 std_input=std_input, 
                                 mean_target=mean_target, 
                                 std_target=std_target)

datasets = {'train': {}, 'valid': {}, 'test': {}, }
datasets['train'] = train_dataset
datasets['valid'] = valid_dataset
datasets['test'] = test_dataset

# Create Dataloaders
torch.manual_seed(seed)
train_loader, valid_loader, test_loader = data.create_loaders(datasets, seed, batch_size, num_workers)

# Generate the model
# n_layers        = trial.suggest_int("n_layers", min_layers, max_layers)
# hidden_channels = trial.suggest_int("hid_channels", n_min, n_max)
unet_model = architecture.UNET(in_channels, out_channels, feature_dims)
if os.path.exists(loaded_model):
    print("loading model")
    unet_model.load_state_dict(torch.load(loaded_model, map_location=device))
else:
    print("trying model:", loaded_model)
    raise Exception('model doesnt exist!!!')
unet_model.to(device)

# Define optimizer
lr = best_lr
wd = best_wd
optimizer = getattr(optim, "Adam")(unet_model.parameters(), lr=lr, weight_decay = wd)

# Train the model
min_valid = 1e40
for epoch in range(num_epochs):
    unet_model.train()
    count, loss_train = 0, 0.0
    for batch in train_loader:     
        # x = (batch_size, in_channels, height, width)
        x, y = batch
        x = x.to(device) 
        y = y.to(device)
        pred_residuals = unet_model(x)
        loss = loss_func(y, pred_residuals)
        
        loss_train += loss.cpu().detach().numpy()

        # Backward propogation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Validation of the model.
    unet_model.eval() 
    count, loss_valid = 0, 0.0
    for batch in valid_loader:
        # x = (batch_size, in_channels, height, width)
        x, y = batch
        x = x.to(device) 
        y = y.to(device)
        pred_residuals = unet_model(x)
        loss = loss_func(y, pred_residuals)
        
        loss_valid += loss.cpu().detach().numpy()
        count += 1
    loss_valid /= count

    if loss_valid<min_valid:  
        min_valid = loss_valid
        torch.save(unet_model.state_dict(), f_best_model)
    f = open(f_text_file, 'a')
    f.write('%d %.5e %.5e\n'%(epoch, loss_valid, min_valid))
    f.close()