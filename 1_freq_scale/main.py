import numpy as np
import optuna
import torch
import pickle
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, ModuleList
import sys, os
import argparse

# Add the path of 'folder1' to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(files_dir))

import architecture
import data
import common_vars
from common_vars import *

################################# Objective Function #############################
class objective(object):
    def __init__(self, device, in_channels, out_channels, feature_dims, data_splits, 
                 num_epochs, seed, batch_size, num_workers, normalize=False, remove_mean=False, debug_folder=None): 
        
        self.device        = device
        self.num_epochs    = num_epochs
        self.seed          = seed 
        self.batch_size    = batch_size
        self.num_workers   = num_workers
        self.in_channels   = in_channels
        self.out_channels  = out_channels
        self.feature_dims  = feature_dims
        self.data_splits   = data_splits
        self.normalize     = normalize
        self.remove_mean   = remove_mean
        self.debug_folder  = debug_folder  # Store the debug folder

        os.makedirs(self.debug_folder, exist_ok=True)  # Ensure it exists

    def loss_func(self, true, pred_residuals):
        epsilon = 1e-6
        N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon
        #print("N_i: ", N)
        pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
        # loss = torch.sum(pixel_sum/N, dim=0)
        # return loss#.mean()
        per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
        mean_loss = per_sample_loss.mean()  # Average across the batch
        return mean_loss

    def loss_func_corr(self, true, pred, delta_ell=50, ell_cutoff=200, 
                       res_arcmin=1.0, stamp_size_pixels=64):
    
        """
        predicted: (B, C, H, W) - Predicted patches
        truth: (B, C, H, W) - Ground truth patches
        """
    
        # Take [0] index to get rid of channel dim
        pred = pred.detach().cpu().numpy()[0]
        true = true.detach().cpu().numpy()[0] 
    
        batch_size = pred.shape[0]  # Number of patches in the batch
        loss_values = []
    
        for i in range(batch_size):
            # Compute normalized cross-correlation (r)
            # pred[i] = one patch in batch
            print(pred[i].shape)
            ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(pred[i], 
                                                true[i], 
                                                delta_ell=delta_ell, 
                                                ell_max=ell_cutoff,
                                                pix_size=res_arcmin, 
                                                N=stamp_size_pixels, 
                                                lib_mode='NumPy'
                                               )
        
            ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(pred[i], 
                                                    pred[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
    
            ell_array_cmb, cl_true_true = calculate_2d_spectrum(true[i], 
                                                    true[i], 
                                                    delta_ell=delta_ell, 
                                                    ell_max=ell_cutoff,
                                                    pix_size=res_arcmin, 
                                                    N=stamp_size_pixels, 
                                                    lib_mode='NumPy'
                                                   )
            
            normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
    
            # Mean over the 2nd, 3rd, and 4th bins (0th mode has artificial signal?)
            mean_over_bins = np.mean(normalized_cross_ps[1:4])
    
            # Convert to PyTorch tensor with requires_grad=True
            loss_values.append(torch.tensor(mean_over_bins, dtype=torch.float32, requires_grad=True))
    
        # Compute mean loss over all patches in the batch
        r = torch.mean(torch.stack(loss_values))
        final_loss = torch.abs(r - 1)
    
        return final_loss

    def __call__(self, trial):
        # Define result file paths
        f_text_file   = os.path.join(self.debug_folder, f'singleFreq_ML_{trial.number}.txt')
        f_best_model  = os.path.join(self.debug_folder, f'singleFreq_ML_{trial.number}.pt')
    
        # Create dataset
        train_dataset = data.CMBPatchesDataset(image_dict=self.data_splits, freq_names=freq_names, 
                                               dataset_type='train', normalize=self.normalize, remove_mean=self.remove_mean)
    
        # Get mean and std from training data
        mean_input, std_input, mean_target, std_target = (None, None, None, None)
        if self.normalize:
            mean_input, std_input = train_dataset.mean_input, train_dataset.std_input
            mean_target, std_target = train_dataset.mean_target, train_dataset.std_target
    
        # Validation and Test Datasets
        valid_dataset = data.CMBPatchesDataset(image_dict=self.data_splits, freq_names=freq_names, 
                                               dataset_type='valid', mean_input=mean_input, 
                                               std_input=std_input, mean_target=mean_target, std_target=std_target,
                                               normalize=self.normalize, remove_mean=self.remove_mean)
    
        test_dataset = data.CMBPatchesDataset(image_dict=self.data_splits, freq_names=freq_names, 
                                              dataset_type='test', mean_input=mean_input, 
                                              std_input=std_input, mean_target=mean_target, std_target=std_target, 
                                              normalize=self.normalize, remove_mean=self.remove_mean)
    
        datasets = {'train': train_dataset, 'valid': valid_dataset, 'test': test_dataset}
        
        # Create DataLoaders
        torch.manual_seed(self.seed)
        train_loader, valid_loader, test_loader = data.create_loaders(datasets, self.seed, self.batch_size, self.num_workers)
    
        # Define the model
        negative_slope = trial.suggest_float("leakyrelu_slope", 0.01, 0.2, log=True)
        unet_model = architecture.UNET(self.in_channels, self.out_channels, self.feature_dims, negative_slope).to(self.device)
    
        # Define optimizer
        lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
        wd = trial.suggest_float("wd", 1e-8, 1e1, log=True)
        optimizer = optim.Adam(unet_model.parameters(), lr=lr, weight_decay=wd)
    
        # Create a directory for saving predictions
        if self.debug_folder is not None:
            SAVE_DIR = os.path.join(self.debug_folder, "predictions")
            os.makedirs(SAVE_DIR, exist_ok=True)
    
        min_valid = float("inf")
    
        # Training loop
        for epoch in range(self.num_epochs):
            unet_model.train()
            loss_train, count = 0.0, 0
    
            # Store predictions
            if self.debug_folder is not None:
                for phase in ["train", "valid", "test"]:
                    phase_dir = os.path.join(SAVE_DIR, f"{phase}_epoch_{epoch}")
                    os.makedirs(phase_dir, exist_ok=True)
    
            for batch_idx, batch in enumerate(train_loader):
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                pred_residuals = unet_model(x)
                loss = self.loss_func(y, pred_residuals)
    
                loss_train += loss.cpu().detach().numpy()
                count += 1
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
                # Save training batch predictions
                if self.debug_folder is not None:
                    np.save(os.path.join(SAVE_DIR, f"train_epoch_{epoch}", f"x_batch{batch_idx}.npy"), x.cpu().numpy())
                    np.save(os.path.join(SAVE_DIR, f"train_epoch_{epoch}", f"y_batch{batch_idx}.npy"), y.cpu().numpy())
                    np.save(os.path.join(SAVE_DIR, f"train_epoch_{epoch}", f"pred_batch{batch_idx}.npy"), pred_residuals.cpu().detach().numpy())
    
            loss_train /= count
    
            # Validation
            unet_model.eval()
            loss_valid, count = 0.0, 0
            for batch_idx, batch in enumerate(valid_loader):
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                pred_residuals = unet_model(x)
                loss = self.loss_func(y, pred_residuals)
                loss_valid += loss.cpu().detach().numpy()
                count += 1
    
                # Save validation batch predictions
                if self.debug_folder is not None:
                    np.save(os.path.join(SAVE_DIR, f"valid_epoch_{epoch}", f"x_batch{batch_idx}.npy"), x.cpu().numpy())
                    np.save(os.path.join(SAVE_DIR, f"valid_epoch_{epoch}", f"y_batch{batch_idx}.npy"), y.cpu().numpy())
                    np.save(os.path.join(SAVE_DIR, f"valid_epoch_{epoch}", f"pred_batch{batch_idx}.npy"), pred_residuals.cpu().detach().numpy())
        
            loss_valid /= count
    
            # Test
            loss_test, count = 0.0, 0
            for batch_idx, batch in enumerate(test_loader):
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                pred_residuals = unet_model(x)
                loss = self.loss_func(y, pred_residuals)
                loss_test += loss.cpu().detach().numpy()
                count += 1
    
                # Save test batch predictions
                if self.debug_folder is not None:
                    np.save(os.path.join(SAVE_DIR, f"test_epoch_{epoch}", f"x_batch{batch_idx}.npy"), x.cpu().numpy())
                    np.save(os.path.join(SAVE_DIR, f"test_epoch_{epoch}", f"y_batch{batch_idx}.npy"), y.cpu().numpy())
                    np.save(os.path.join(SAVE_DIR, f"test_epoch_{epoch}", f"pred_batch{batch_idx}.npy"), pred_residuals.cpu().detach().numpy())
        
            loss_test /= count
    
            # Save the best model
            if loss_valid < min_valid:
                min_valid = loss_valid
                torch.save(unet_model.state_dict(), f_best_model)
    
            with open(f_text_file, 'a') as f:
                f.write(f'{epoch} {loss_train:.5e} {loss_valid:.5e} {loss_test:.5e} {min_valid:.5e}\n')
    
        return min_valid

##################################### INPUT #######################################
config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 700,
        "seed": 4,
        "in_channels": 1,
        "out_channels": 1,
        "feature_dims": [32, 64, 128, 256, 512, 1024],
        "directory": f'/scratch/gpfs/hshao/ILC_ML/1_freq_scale',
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
ell_cutoff   = 200
dataset_path = f"{directory}/X_Y_dataset_nside_{nside}_1freq_220.0_fg_ell{ell_cutoff}.pkl"

# Single frequency only
freq_names = ['220.0 GHz']

try:
    with open(dataset_path, 'rb') as file:
        X_Y_dataset = pickle.load(file)
except FileNotFoundError:
    raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
    
data_splits = data.organize_data_4(freq_names, X_Y_dataset, train_ratio=0.8)

# Architecture Parameters
# n_min = 1             # Minimum number of neurons in hidden layers
# n_max = 2             # Maximum number of neurons in hidden layers
# #min_layers = 1          # Minimum number of hidden layers
# #max_layers = 2          # Maximum number of hidden layers
# dim_out = 2             # Output: [mean, std]

# Optuna Parameters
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

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Run Optuna hyperparameter tuning with different configurations.")
    parser.add_argument("--remove_mean", action="store_true", help="Set this flag to remove the mean.")
    parser.add_argument("--normalize", action="store_true", help="Set this flag to enable normalization.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (default: False)")
    args = parser.parse_args()
    
    # Read values
    remove_mean = args.remove_mean
    normalize = args.normalize
    debug_flag = args.debug
    
    # Define DEBUG_FOLDER based on parameter settings
    if debug_flag:
        DEBUG_FOLDER = f"debug_results/remove_mean_{remove_mean}_normalize_{normalize}/"
        os.makedirs(DEBUG_FOLDER, exist_ok=True)  # Ensure the folder exists
    else:
        DEBUG_FOLDER = None

    # Initialize the objective function with the dynamically created `DEBUG_FOLDER`
    objective_instance = objective(device, in_channels, out_channels, feature_dims, data_splits, 
                                   num_epochs, seed, batch_size, num_workers, 
                                   normalize=normalize, remove_mean=remove_mean, 
                                   debug_folder=DEBUG_FOLDER)
    
    # Start OPTUNA study
    sampler = optuna.samplers.TPESampler(n_startup_trials=8)
    study = optuna.create_study(study_name=study_name, sampler=sampler, direction="minimize",
                                load_if_exists=True, storage=storage_m)
    study.optimize(objective_instance, n_trials=n_trials, n_jobs=n_jobs)
    
    # Print Study Results
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    print("Study statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))
    
    # Print best trial
    trial = study.best_trial
    print(f"Best trial: number {trial.number}")
    print(f"  Value: {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
    

