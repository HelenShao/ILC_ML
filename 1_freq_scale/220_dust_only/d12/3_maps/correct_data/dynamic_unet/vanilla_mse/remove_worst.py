import optuna
import sys, os
import numpy as np

################################### INPUT #####################################
# Optuna input
study_name = 'ML_single_freq'
storage    = 'sqlite:///./database.db'
model_rank = 0

config = {
        "batch_size": 32,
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
#dataset_path = f"{directory}/X_Y_dataset_nside_{nside}.pkl"

def ranked_models(storage, study_name):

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
    print("values: ", values[indexes[0:5]])
    print("")
    return indexes

def remove_models(directory, X):
    """
    X: list of model numbers to remove.
    """
    for number in X:
        filename = f"singleFreq_ML_{number}.pt"
        file_path = os.path.join(directory, filename)
        
        try:
            # Check if the file exists and remove it
            if os.path.isfile(file_path):
                os.remove(file_path)
                print(f"Removed file: {file_path}")
            else:
                print(f"File not found: {file_path}")
        except Exception as e:
            print(f"Error removing file {file_path}: {e}")

if __name__ == '__main__':
    num_slurm_dirs = 6
    for i in range(num_slurm_dirs):
        # Define directory
        slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/3_maps/correct_data/dynamic_unet/vanilla_mse/slurm{i}"
        #slurm_dir = "."
        os.chdir(slurm_dir)
        
        # Check you're in right dir
        current_directory = os.getcwd()
        print("Current Directory:", current_directory)
        # print(f"Inside slurm{i} folder")
    
        # Get models
        models = ranked_models(storage, study_name)
        worst = models[2:]
    
        remove_models(current_directory, worst)
        print(f"Removed worst models from slurm{i}")    
