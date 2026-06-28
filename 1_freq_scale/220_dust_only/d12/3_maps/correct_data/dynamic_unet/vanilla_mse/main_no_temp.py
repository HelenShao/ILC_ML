import numpy as np
import optuna
import torch
import pickle
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, ModuleList
import sys, os
import dynamical_unet

# Add the path of 'folder1' to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(files_dir))

import data
import common_vars
import loss_funcs
from common_vars import *

# for per-patch power spectrum
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
from cmb_tools_main import *

# Define patch parameters
res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
stamp_size_pixels = 256 # int(10 * 60 / res_arcmin)  # Pixels in 10 degrees
pad_width_pixels = 0   # No additional padding

################################# Objective Function #############################
class objective(object):
    def __init__(self, device, in_channels, out_channels, available_feature_dims, data_splits, 
                 num_epochs, seed, batch_size, num_workers, transform=None, normalize=False, remove_mean=True,
                 loss_function=None, init_weights_stats=None): 
        
        # self.num_catalogues     = num_catalogues
        self.device             = device
        self.remove_mean = remove_mean
        # self.n_max              = n_max
        # self.n_min              = n_min
        self.num_epochs         = num_epochs
        # self.dim_out            = dim_out
        self.seed               = seed 
        self.batch_size         = batch_size
        self.num_workers        = num_workers

        ## update:
        self.in_channels	    = in_channels
        self.out_channels	    = out_channels
        self.available_feature_dims = available_feature_dims
        self.data_splits        = data_splits
        self.transform          = transform
        self.normalize          = normalize
        self.init_weights_stats = init_weights_stats
        self.loss_function      = loss_function
    
    def __call__(self, trial):
        
        # Files for saving results and best model
        f_text_file   = 'singleFreq_ML_%d.txt'%(trial.number)
        f_best_model  = 'singleFreq_ML_%d.pt'%(trial.number)
        
        # Create datasets
        train_dataset = data.CMBPatchesDataset(image_dict=self.data_splits, freq_names=freq_names, dataset_type='train', transform=self.transform, 
                                               normalize=self.normalize, remove_mean=self.remove_mean, gpu=True)
        
        # Get the mean and std from the training set
        if self.normalize:
            mean_input, std_input = train_dataset.mean_input, train_dataset.std_input
            mean_target, std_target = train_dataset.mean_target, train_dataset.std_target
        else:
            mean_input, std_input = None, None
            mean_target, std_target = None, None


        # Validation 
        valid_dataset = data.CMBPatchesDataset(image_dict=self.data_splits, freq_names=freq_names, 
                                               dataset_type='valid',
                                               mean_input=mean_input, 
                                               std_input=std_input, 
                                               mean_target=mean_target, 
                                               std_target=std_target,
						normalize=self.normalize, remove_mean=self.remove_mean, gpu=True)

        # Test
        test_dataset = data.CMBPatchesDataset(image_dict=self.data_splits, freq_names=freq_names, 
                                         dataset_type='test', 
                                         mean_input=mean_input, 
                                         std_input=std_input, 
                                         mean_target=mean_target, 
                                         std_target=std_target, 
                                         normalize=self.normalize, 
                                         remove_mean=self.remove_mean, 
                                         gpu=True)

        datasets = {'train': {}, 'valid': {}, 'test': {}, }
        datasets['train'] = train_dataset
        datasets['valid'] = valid_dataset
        datasets['test'] = test_dataset
        
        # Create Dataloaders
        torch.manual_seed(seed)
        train_loader, valid_loader, test_loader = data.create_loaders(datasets, self.seed, self.batch_size, self.num_workers)
        
        # Generate the model
        # Let Optuna choose network depth (number of layers)
        n_layers = trial.suggest_int("n_layers", 3, 6)
        
        # Define maximum feature dimension index
        max_feature_idx = trial.suggest_int("max_feature_idx", 2, 5)  # Index 2-5 corresponds to values [128, 256, 512, 1024]
        
        # Build feature_dims list based on depth and max feature index
        # Always start with smallest dimensions and increase gradually
        feature_dims = []
        for i in range(n_layers):
            feature_idx = min(i, max_feature_idx)
            feature_dims.append(self.available_feature_dims[feature_idx])
        
        print(f"Trial {trial.number}: Network depth = {n_layers}, Feature dimensions = {feature_dims}")
        
        negative_slope = trial.suggest_float("leakyrelu_slope", 0.01, 0.2, log=True)
        unet_model = dynamical_unet.UNET(self.in_channels, self.out_channels, feature_dims, negative_slope, mean_init=self.init_weights_stats)
        #print(list(unet_model.parameters()))
        unet_model.to(self.device)
        
        # Define optimizer
        lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
        wd = trial.suggest_float("wd", 1e-8, 1e1, log=True)
        optimizer = getattr(optim, "Adam")(unet_model.parameters(), lr=lr, weight_decay = wd)
        
        # Train the model
        min_valid = 1e40
        for epoch in range(num_epochs):
            unet_model.train()
            count, loss_train = 0, 0.0
            for batch in train_loader:     
                # x = (batch_size, in_channels, height, width)
                x, y = batch
                x = x.to(self.device) 
                y = y.to(self.device)
                pred_residuals = unet_model(x)
                loss = self.loss_function(y, pred_residuals)
                #print("train: ", loss.cpu().detach().numpy())
                loss_train += loss.cpu().detach().numpy()

                # Backward propogation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                count += 1
            loss_train /= count
            #print("batch avg train: ", loss_train)
            #print(list(unet_model.parameters()))

            # Validation of the model.
            unet_model.eval() 
            count, loss_valid = 0, 0.0
            for batch in valid_loader:
                # x = (batch_size, in_channels, height, width)
                x, y = batch
                x = x.to(self.device) 
                y = y.to(self.device)
                pred_residuals = unet_model(x)
                loss = self.loss_function(y, pred_residuals)
                #print("valid: ",loss.cpu().detach().numpy())
                loss_valid += loss.cpu().detach().numpy()
                count += 1
            loss_valid /= count
            #print("batch avg valid: ", loss_valid)

            if loss_valid<min_valid:  
                min_valid = loss_valid
                torch.save(unet_model.state_dict(), f_best_model)
            f = open(f_text_file, 'a')
            f.write('%d %.5e %.5e %.5e\n'%(epoch, loss_train, loss_valid, min_valid))
            f.close()

        return min_valid

##################################### INPUT #######################################
config = {
        "batch_size": 32, #switch to 32
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 700,
        "seed": 4,
        "in_channels": 2,  # Update to 2 channels (B-mode and E-mode only)
        "out_channels": 1,
        "available_feature_dims": [32, 64, 128, 256, 512, 1024],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale/d12',
        "transform": None,
    }

############ Architecture configuration
num_epochs   = config["max_epochs"]
batch_size   = config["batch_size"]
seed         = config["seed"]
in_channels  = config["in_channels"]  # This should now be 2
out_channels = config["out_channels"]
available_feature_dims = config["available_feature_dims"]
transform    = config["transform"]
directory    = config["directory"]
num_workers  = 0#int(os.cpu_count()/2)

############ Data configuration
ell_cutoff   = 200
dataset_path = f'{directory}/X_Y_dataset_nside_{nside}_3maps_ell{ell_cutoff}.pkl'
freq_names = ['B-mode', 'E-mode']  # Remove 'Temp' as it's not useful

try:
    with open(dataset_path, 'rb') as file:
        X_Y_dataset_full = pickle.load(file)
        
    # Create a new dataset dictionary without the 'Temp' data
    X_Y_dataset = {}
    for key in X_Y_dataset_full:
        if key in freq_names or key == 'target':
            X_Y_dataset[key] = X_Y_dataset_full[key]
            
    print(f"Original dataset keys: {list(X_Y_dataset_full.keys())}")
    print(f"Modified dataset keys: {list(X_Y_dataset.keys())}")
    print(f"Using {len(freq_names)} input channels: {freq_names}")
    
    # Update in_channels to match the actual number of frequency inputs
    config["in_channels"] = len(freq_names)
    in_channels = len(freq_names)
    print(f"Updated in_channels to {in_channels}")
    
except FileNotFoundError:
    raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
data_splits = data.organize_data_4(freq_names, X_Y_dataset, train_ratio=0.8)
init_weights_stats = None #"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_no_norm/d12_220_fg_only_200_cutoff_train_stats.pkl"

############ Configure loss function
loss_function_name = "vanilla_mse_loss" 

# Dynamically fetch the function
loss_function = getattr(loss_funcs, loss_function_name, None)

# Ensure the function exists
if loss_function is None:
    raise ValueError(f"Loss function '{loss_function_name}' not found in loss_funcs.py")

############# Optuna Parameters
n_trials   = 1000
study_name = 'ML_single_freq'
n_jobs     = 1
storage_m  = 'sqlite:///./database.db'

############################## Start OPTUNA Study ###############################
print("num workers: ", num_workers)
# Use GPUs if avaiable
if torch.cuda.is_available():
    print("CUDA Available")
    device = torch.device('cuda')
else:
    print('CUDA Not Available')
    device = torch.device('cpu')

if __name__ == "__main__":
    
    # define the optuna study and optimize it
    objective_instance = objective(device, in_channels, out_channels, available_feature_dims, data_splits, 
                  num_epochs, seed, batch_size, num_workers, normalize=True, remove_mean=False, loss_function=loss_function, init_weights_stats=init_weights_stats)
    
    # !! Optimization direction = minimize valid_loss !!
    sampler = optuna.samplers.TPESampler(n_startup_trials=8) 
    study = optuna.create_study(study_name=study_name, sampler=sampler,direction="minimize",
                                load_if_exists = True, storage=storage_m)
    study.optimize(objective_instance, n_trials=n_trials, n_jobs = n_jobs)

    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

    print("Study statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))

    # Print parameters of the best trial
    trial = study.best_trial
    print("Best trial: number {}".format(trial.number))
    print("  Value: {}".format(trial.value))
    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))
        
    # Print best network architecture
    n_layers = trial.params["n_layers"]
    max_feature_idx = trial.params["max_feature_idx"]
    
    feature_dims = []
    for i in range(n_layers):
        feature_idx = min(i, max_feature_idx)
        feature_dims.append(available_feature_dims[feature_idx])
    
    print("  Network architecture: ")
    print(f"    Input channels: {in_channels} {freq_names}")
    print("    Number of layers: {}".format(n_layers))
    print("    Feature dimensions: {}".format(feature_dims)) 