import torch
import dynamical_unet
import sys, os
import numpy as np
import optuna
from torchsummary import summary
from accelerate import Accelerator

# Add the path of 'folder1' to the system path
files_dir = "/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq"
sys.path.append(os.path.abspath(files_dir))

import common_vars
from common_vars import *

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
        n_layers     = trial.params['n_layers']
        max_feature_idx = trial.params['max_feature_idx']
        negative_slope = trial.params['leakyrelu_slope']

    return num, lr, wd, n_layers, max_feature_idx, negative_slope

# load model
def load_model(storage, study_name, 
               model_rank, device, 
               model_file, in_channels=2, 
               out_channels=1, model_num=None):

    if model_num is None:

        # get the best trial from the database
        num, lr, wd, n_layers, max_feature_idx, negative_slope = read_database(storage, study_name, model_rank)
    
        # Build feature_dims list based on depth and max feature index
        available_feature_dims = [32, 64, 128, 256, 512, 1024]
        feature_dims = []
        for i in range(n_layers):
            feature_idx = min(i, max_feature_idx)
            feature_dims.append(available_feature_dims[feature_idx])
        
        while True:
            # get the name of the file with the network weights
            f_best_model = model_file % (num)
            print(f_best_model)
        
            # load the model weights
            model = dynamical_unet.UNET(
                in_channels=in_channels,
                out_channels=out_channels,
                feature_dims=feature_dims,
                negative_slope=negative_slope,
                mean_init=None
            ).to(device)
            
            if os.path.exists(f_best_model):
                print("Loading model: ", os.path.abspath(f_best_model))
                model.load_state_dict(torch.load(f_best_model, map_location=device))
                model.eval()
                break  # Exit loop once model is loaded
            
            else:
                print(f"Model {num} does not exist. Trying model_rank+1.")
                model_rank += 1
                num, lr, wd, n_layers, max_feature_idx, negative_slope = read_database(storage, study_name, model_rank)
                
                # Rebuild feature_dims with new parameters
                feature_dims = []
                for i in range(n_layers):
                    feature_idx = min(i, max_feature_idx)
                    feature_dims.append(available_feature_dims[feature_idx])
        
        # Print model architecture and number of parameters
        summary(model, (in_channels, 256, 256))
        print("")
        network_total_params = sum(p.numel() for p in model.parameters())
        print('Total number of parameters in the model = %d' % network_total_params)
        
        return num, model
        
    else:
        # get the name of the file with the network weights
        if model_num == 444:
            f_best_model = model_file
        else:
            f_best_model = model_file % (model_num)
        print(f_best_model)
        
        # Get the model parameters from the database
        _, _, _, n_layers, max_feature_idx, negative_slope = read_database(storage, study_name, model_rank)
        
        # Build feature_dims list based on depth and max feature index
        available_feature_dims = [32, 64, 128, 256, 512, 1024]
        feature_dims = []
        for i in range(n_layers):
            feature_idx = min(i, max_feature_idx)
            feature_dims.append(available_feature_dims[feature_idx])
            
        model = dynamical_unet.UNET(
            in_channels=in_channels,
            out_channels=out_channels,
            feature_dims=feature_dims,
            negative_slope=negative_slope,
            mean_init=None
        ).to(device)
        
        if os.path.exists(f_best_model):
            print(f"Loading model: {f_best_model} for requested trial {model_num}")
            model.load_state_dict(torch.load(f_best_model, map_location=device))
            model.eval()
        else:
            raise Exception('model doesnt exist!!!')
            
        return model_num, model

def load_best_model(model_rank=0, use_accelerate=True):
    """
    Load model by its rank from Optuna study (0 = best model, 1 = second best, etc.)
    
    Args:
        model_rank: Rank of the model to load (default: 0, the best model)
        use_accelerate: Whether to initialize accelerator (default: True)
        
    Returns:
        model: The loaded model with weights
    """
    # Initialize accelerator if requested
    if use_accelerate:
        accelerator = Accelerator()
        device = accelerator.device
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Optuna database settings
    storage_m = 'sqlite:///./database.db'
    study_name = 'ML_single_freq'
    
    # Read model parameters from the database
    num, lr, wd, n_layers, max_feature_idx, negative_slope = read_database(storage_m, study_name, model_rank)
    
    # Model configuration
    in_channels = 2
    out_channels = 1
    available_feature_dims = [32, 64, 128, 256, 512, 1024]

    # Build feature_dims list based on depth and max feature index
    feature_dims = []
    for i in range(n_layers):
        # Start from smallest dimensions and increase gradually
        feature_idx = min(i, max_feature_idx)
        feature_dim = available_feature_dims[feature_idx]
        feature_dims.append(feature_dim)

    print(f"Network architecture:")
    print(f"Number of layers: {n_layers}")
    print(f"Feature dimensions: {feature_dims}")
    print(f"LeakyReLU slope: {negative_slope}")

    # Create the model
    model = dynamical_unet.UNET(
        in_channels=in_channels,
        out_channels=out_channels,
        feature_dims=feature_dims,
        negative_slope=negative_slope,
        mean_init=None  # Set to None if you don't have initialization stats
    )

    # Load the saved model weights
    model_path = f'singleFreq_ML_{num}.pt'
    model.load_state_dict(torch.load(model_path, map_location=device))

    # Set model to evaluation mode
    model.eval()

    print(f"Model {num} (rank {model_rank}) loaded successfully!") 
    return model, num