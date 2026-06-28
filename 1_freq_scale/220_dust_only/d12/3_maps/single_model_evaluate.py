import os
import sys
import time
import math
import pickle
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['text.usetex'] = False  # Disable LaTeX
import h5py

# NN
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU, ModuleList
from torchsummary import summary
import optuna

# Healpy and pysm
import healpy as hp
import pysm3
import pysm3.units as u

# Add directories to the system path for imports and vars
sys.path.append("/scratch/gpfs/hshao/PartIII-Project")
sys.path.append("/scratch/gpfs/hshao/projectron/")
sys.path.append("/scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq")
sys.path.append("/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/3_maps/correct_data/dynamic_unet/vanilla_mse/")
warnings.filterwarnings("ignore")

# Pixell and related reprojection tools
import pixell.enmap as enmap
import pixell.utils as utils
import pixell.curvedsky as curvedsky
import pixell.enplot as enplot
import pixell.reproject as reproject
import reprojection.reprojector as reprojector

# Custom imports
import load_best_model
import dynamical_unet
from common_imports import *
from cmb_tools_main import *
import architecture
import data
import common_vars
from common_vars import *
from functions import *

# Miscellaneous constants and variables
seed = 4
np.random.seed(seed)
unit = r"$\mu K$"
mollview_min = -10  # Mollview colorbar min
mollview_max = 10   # Mollview colorbar max

# Foregrounds and frequency parameters
freq_obs = [93., 143., 220., 280.]  # GHz
freq_names = [f'{freq}GHz' for freq in freq_obs]
fg_models = ["d1", "s1", "a2"]

# Map parameters
delta_ell = 50
nside = 2048  # Resolution
lmin = 0
lmax = min(nside * 2, 2000)
N_freq = 2
N_constraints = 1  # One constraint on weights' sum for ILC/HILC

# Multipole scaling
ell_hp = np.arange(lmax + 1)
cl_scaling_hp = ell_hp * (ell_hp + 1) / (2 * np.pi)

# Define patch parameters
res_arcmin = math.ceil(hp.nside2resol(nside,  arcmin=True)) # nside resolution in arcminutes
stamp_size_pixels = 256 # int(10 * 60 / res_arcmin)  # Pixels in 10 degrees
taper_width_pixels = 5  # Choose 5 pixels as taper width
pad_width_pixels = 0   # No additional padding

shape, wcs = enmap.fullsky_geometry(res=res_arcmin * utils.arcmin)

reproj = reprojector.reprojection(
    res=res_arcmin,                   # Resolution in arcminutes
    stamp_side=stamp_size_pixels,     # Patch size in pixels (10 degrees)
    taper_width=taper_width_pixels,   # Taper width in pixels
    pad_width=pad_width_pixels,       # Padding
    verbose=True,
)

################################### INPUT #####################################
config = {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 100, 
        "seed": 4,
        "in_channels": 1,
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

# Data statistics
norm_stats_dict = {"per_patch_ILC_gal":
              {
                  "input_mean": [0.12784148752689362, 0.2723306119441986, 0.8040786981582642, 1.8362584114074707],
                  "input_std":  [1.9754623174667358, 4.443631649017334, 14.42396068572998, 35.242759704589844],
                  "target_mean": -0.004761604592204094,
                  "target_std": 0.1009172722697258,
              },

            "93.0 GHz":
                   {       
                       "input_mean": [3.792270217672922e-05],
                       "input_std": [0.35859885811805725],
                       "target_mean": 0.17496049404144287,
                       "target_std": 0.9105681777000427,
                   },

            "220.0 GHz":
               {       
                   "input_mean": [7.804594497429207e-05],
                   "input_std": [0.8991199731826782],
                   "target_mean": 1.3993185758590698,
                   "target_std": 6.020206451416016,
               },

            "no_norm_220":
               {       
                   "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
               },

            "fg_only_no_norm_220":
               {       
                   "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
               },

            "220_fg_only":
                   {
                    "input_mean": [4.7370060201501474e-05],
                   "input_std": [0.8315789699554443],
                   "target_mean": 1.3993185758590698,
                   "target_std": 6.020206451416016,
                   },

                   ##### ell=200

            "220_ellcut_200_no_norm":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },
                   
            "220_ellcut_200_rm_mean": # only removed mean, did not touch std
                   {
                        "input_mean": [0.001397041603922844],
                       "input_std": [1.],
                       "target_mean": 1.3910350799560547,
                       "target_std": 1.0,
                   },

            "220_ellcut_200_corr_loss_remove_mean": # only removed mean, did not touch std
                   {
                        "input_mean": [0.001397041603922844],
                       "input_std": [1.],
                       "target_mean": 1.3910350799560547,
                       "target_std": 1.0,
                   },

            "ell_cutoff_200_corr_loss_no_norm":
                    {
                        "input_mean": [0.0],
                       "input_std": [1.],
                       "target_mean": 0.0,
                       "target_std": 1.0,
                   },

            "220_ellcut_200_divide_std": # divided by std during normalization
                   {
                        "input_mean": [0.0],
                       "input_std": [0.9885894060134888],
                       "target_mean": 0.0,
                       "target_std": 6.294983863830566,
                   },

            "vanilla_mse":
                   {
                        "input_mean": [0.0],
                       "input_std": [1.],
                       "target_mean": 0.0,
                       "target_std": 1.0,
                   },

                   ###### 'd12'
                "d12_220_ellcut_200_no_norm":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

                "d12_ell_200_no_norm_rm":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },
                   
               "d12_220_ellcut_200_no_norm_wg":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

               "d12_0_corr_loss_wg":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

                "d12_0_corr_loss_rm":
                   {
                    "input_mean": [0.0],    
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },


                   "d12_overfit_no_norm_rm":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

                   "d12_correct_wmse_rm":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

                   "d12_vanilla_mse_rm_dyn":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

                ##### d9
               "d9_ell_200_no_norm_rm":
               {
                "input_mean": [0.0],
               "input_std": [1.],
               "target_mean": 0.0,
               "target_std": 1.0,
               },

                "d9_overfit_no_norm_rm":
               {
                "input_mean": [0.0],
               "input_std": [1.],
               "target_mean": 0.0,
               "target_std": 1.0,
               },

                   "d9_correct_wmse_wg":
                   {
                    "input_mean": [0.0],
                   "input_std": [1.],
                   "target_mean": 0.0,
                   "target_std": 1.0,
                   },

                   

               ##### rotated d12, wg
               "d12_rotated_wg":
                   {
                "input_mean": [0.0],
               "input_std": [1.],
               "target_mean": 0.0,
               "target_std": 1.0,
                   },

                "d12_rotated_rm":
                   {
                "input_mean": [0.0],
               "input_std": [1.],
               "target_mean": 0.0,
               "target_std": 1.0,
                   },

                "TEB_maps":
                   {
                "input_mean": [0.0],
               "input_std": [1.],
               "target_mean": 0.0,
               "target_std": 1.0,
                   },
                   
             # "per_patch_ILC":
             #  {
             #      "input_mean": [0.12784148752689362, 0.2723306119441986, 0.8040786981582642, 1.8362584114074707],
             #      "input_std":  [1.9754623174667358, 4.443631649017334, 14.42396068572998, 35.242759704589844],
             #      "target_mean": -0.004761604592204094,
             #      "target_std": 0.1009172722697258,
             #  },

             "per_patch_ILC":
              {
                  "input_mean": [0.12722435593605042, 0.27171340584754944, 0.8034611344337463, 1.8356413841247559],
                  "input_std":  [1.9728459119796753, 4.439992904663086, 14.418952941894531, 35.2370719909668],
                  "target_mean": -0.004761604592204094,
                  "target_std": 0.1009172722697258,
              },

              "full_sky_ILC":
              {
                  "input_mean": [0.12784153048700136, 0.2723305281328682, 0.8040787590335223, 1.8362576411468257],
                  "input_std":  [1.9754623174667358, 4.443631649017334, 14.42396068572998, 35.242759704589844],
                  "target_mean": -0.005378828849643469,
                  "target_std": 0.07710282504558563,
              },
                }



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
def load_model(storage, study_name, model_rank, device, model_file, model_num=None):

    if model_num is None:

        # get the best trial from the database
        num, lr, wd = read_database(storage, study_name, model_rank)
    
        while True:
            # get the name of the file with the network weights
            f_best_model = model_file % (num)
            print(f_best_model)
        
            # load the model weights
            model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
            
            if os.path.exists(f_best_model):
                print("Loading model: ", os.path.abspath(f_best_model))
                model.load_state_dict(torch.load(f_best_model, map_location=device))
                model.eval()
                break  # Exit loop once model is loaded
            
            else:
                print(f"Model {num} does not exist. Trying model_rank+1.")
                model_rank += 1
                num, lr, wd = read_database(storage, study_name, model_rank)
        
        # Print model architecture and number of parameters
        summary(model, (1, 256, 256))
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
        model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
        if os.path.exists(f_best_model):
            print(f"Loading model: {f_best_model} for requested trial {model_num}")
            model.load_state_dict(torch.load(f_best_model, map_location=device))
            model.eval()
        else:
            raise Exception('model doesnt exist!!!')
            
        return model_num, model

# Loss function
def loss_func(true, pred_residuals):
    epsilon = 1e-6
    N = torch.abs(torch.sum(true, dim=(2, 3))) + epsilon # this normalization could lead to large neg. values
    pixel_sum = torch.sum((true - pred_residuals)**2, dim=(2,3))
    #loss = torch.sum(pixel_sum/torch.abs(N), dim=0)
    #return loss#.mean()
    per_sample_loss = torch.sum(pixel_sum / N, dim=1)  # Compute loss for each sample
    mean_loss = per_sample_loss.mean()  # Average across samples in batch
    return mean_loss

def plot_mse_comparison_all(nn_results_dict, slurm_num, num, data_dir, save_dir):

    # Unpack mse arrays
    (
        nn_mse_test,
        fg_all_mse_test,
        nn_corrected_mse_test,
        nn_mse_train_valid,
        fg_all_mse_train_valid,
        nn_corrected_mse_train_valid
    ) = (nn_results_dict["nn_mse_test"],
         nn_results_dict["fg_all_mse_test"],
         nn_results_dict["nn_corrected_mse_test"],
         nn_results_dict["nn_mse_train_valid"],
         nn_results_dict["fg_all_mse_train_valid"],
         nn_results_dict["nn_corrected_mse_train_valid"])

    # Label based on train/valid vs. test patches
    plt.figure(figsize=(10, 6), dpi=600)
    #plt.scatter(ilc_mse, nn_mse, alpha=0.6, label=rf"NN vs. Real ILC (full-sky)")
    plt.scatter(fg_all_mse_train_valid, nn_corrected_mse_train_valid, alpha=0.6, label="Train/Valid")
    plt.scatter(fg_all_mse_test, nn_corrected_mse_test, alpha=0.6, label="Test")
    #plt.scatter(hilc_mse, nn_mse, alpha=0.3, label=rf"NN vs. HILC (full-sky)")
    plt.title(rf"MSE Comparison: NN Cleaned vs. Uncleaned Residuals")  
    print(f"Model: (slurm {slurm_num}, trial {num})")
    # Define x=y line within the log scale range
    x = [1e-8, 1e5]
    plt.plot(x, x, color='blue', linewidth=0.5, label="x=y")
    plt.yscale('log')
    plt.xscale('log')
    #plt.grid(True, which='both', axis='y')
    #plt.grid(True, which='both', axis='x')
    plt.xlabel(rf'ILC MSE [$\mu K^2$]')
    plt.ylabel(rf'NN MSE [$\mu K^2$]')
    mse_min, mse_max = np.min(nn_corrected_mse_test), np.max(nn_corrected_mse_test)
    plt.xlim([mse_min, mse_max])  # Log scale limits must also be positive
    plt.ylim([mse_min, mse_max])
    plt.legend(frameon=True, edgecolor='black', facecolor=(1, 1, 1, 0.5), fontsize=16, fancybox=True)
    plt.savefig(f'{save_dir}/MSE_Comparsion_{slurm_num}_{num}_all.pdf', dpi=600, bbox_inches='tight')
        
def cl_analysis_quad(patches_dict, indices, res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels,
                lmax, nside, save_dir, is_new=True, slurm_num=10):

    """
    Computes Cls for patches selected from given indices (e.g test quad)
    """

    area_frac = 1/4 # quadrant

    file_path = save_dir + "true_CMB_Dl.npy"
    if os.path.exists(file_path) and is_new==False:
        print(f"Loading Cls...")

        true_Dl = np.load(save_dir + "true_CMB_Dl.npy")
        ILC_cross_true = np.load(save_dir + "ILC_cross_true_Dl.npy")
        HILC_cross_true = np.load(save_dir + "HILC_cross_true_Dl.npy")
        ILC_Dl = np.load(save_dir + "ILC_Dl.npy")
        ILC_pp_Dl = np.load(save_dir + "ILC_pp_Dl.npy")
        HILC_Dl = np.load(save_dir + "HILC_Dl.npy")
        ILC_pp_cross_true = np.load(save_dir + "ILC_pp_cross_true_Dl.npy")
        NN_cross_true = np.load(save_dir + "NN_cross_true_Dl.npy")
        NN_Dl = np.load(save_dir + "NN_Dl.npy")
        ell_hp = np.arange(lmax+1)

    else:
        print(f"is_new = {is_new}")
        print(f"Computing Cls...")
        # True CMB B-modes 
        patches = patches_dict["CMB_B_mode"]
        CMB_reproj_car, CMB_reproj = patch_to_sky(patches, 
                                  res_arcmin, 
                                  stamp_size_pixels, 
                                  taper_width_pixels, 
                                  pad_width_pixels, 
                                  lmax, 
                                  nside, 
                                  indices,
                                  return_car=True)
        shape, wcs = CMB_reproj_car.shape, CMB_reproj_car.wcs
        w2_new = enmap.area(CMB_reproj_car.shape, CMB_reproj_car.wcs)/4./np.pi * area_frac
        ell_hp, true_Dl = power_spectrum_partial(lmax, CMB_reproj, area_frac, shape, wcs)
    
        # CMB+FG 
        patches = patches_dict["CMB_FG_all"]
        CMB_FG_all_reproj = patch_to_sky(patches, 
                                  res_arcmin, 
                                  stamp_size_pixels, 
                                  taper_width_pixels, 
                                  pad_width_pixels, 
                                  lmax, 
                                  nside, 
                                  indices)
        ell_hp, CMB_FG_all_Dl= power_spectrum_partial(lmax, CMB_FG_all_reproj, area_frac, shape, wcs)
        
        # ILC (full-sky)
        # patches = patches_dict["ILC_clean"]
        # ILC_reproj = patch_to_sky(patches, 
        #                           res_arcmin, 
        #                           stamp_size_pixels, 
        #                           taper_width_pixels, 
        #                           pad_width_pixels, 
        #                           lmax, 
        #                           nside, 
        #                           indices)
        # ell_hp, ILC_Dl= power_spectrum_partial(lmax, ILC_reproj, area_frac, shape, wcs)
        # ILC_cross_true = hp.anafast(ILC_reproj, CMB_reproj, lmax=lmax)*cl_scaling_hp / w2_new 
    
        # HILC (full-sky)
        # patches = patches_dict["HILC_clean"]
        # HILC_reproj = patch_to_sky(patches, 
        #                           res_arcmin, 
        #                           stamp_size_pixels, 
        #                           taper_width_pixels, 
        #                           pad_width_pixels, 
        #                           lmax, 
        #                           nside, 
        #                           indices)
        # ell_hp, HILC_Dl= power_spectrum_partial(lmax, HILC_reproj, area_frac, shape, wcs)
        # HILC_cross_true = hp.anafast(HILC_reproj, CMB_reproj, lmax=lmax)*cl_scaling_hp / w2_new 
        
        # NN 
        patches = patches_dict["NN_corrected"]
        NN_reproj = patch_to_sky(patches, 
                                  res_arcmin, 
                                  stamp_size_pixels, 
                                  taper_width_pixels, 
                                  pad_width_pixels, 
                                  lmax, 
                                  nside, 
                                  indices)
        ell_hp, NN_Dl = power_spectrum_partial(lmax, NN_reproj, area_frac, shape, wcs)
        NN_cross_true = hp.anafast(NN_reproj, CMB_reproj, lmax=lmax)*cl_scaling_hp / w2_new 

        # Save results
        np.save(save_dir+"/true_CMB_Dl", true_Dl)
        #np.save(save_dir+"/ILC_cross_true_Dl", ILC_cross_true)
        #np.save(save_dir+"/HILC_cross_true_Dl", HILC_cross_true)
        #np.save(save_dir+"/ILC_Dl", ILC_Dl)
        np.save(save_dir+"/CMB_FG_all_Dl", CMB_FG_all_Dl)
        #np.save(save_dir+"/HILC_Dl", HILC_Dl)
        np.save(save_dir+"/NN_cross_true_Dl", NN_cross_true)
        np.save(save_dir+"/NN_Dl", NN_Dl)

    # plot
    plt.figure(dpi=400)
    plt.loglog(ell_hp, NN_Dl, label="NN Cleaned") 
    plt.loglog(ell_hp, true_Dl, label="True B-modes") 
    #plt.loglog(ell_hp, ILC_Dl, label="Real ILC (full-sky)") 
    plt.loglog(ell_hp, CMB_FG_all_Dl, label="CMB+FG") 
    #plt.loglog(ell_hp, HILC_Dl, label="HILC") 
    plt.loglog(ell_hp, NN_cross_true, label="NN X True B-modes")
    plt.legend()
    plt.xlim([10,lmax+1])
    plt.ylim([1e-4,1e0])
    plt.ylabel(rf"$\frac{{\ell(\ell+1)}}{{(2\pi)}} \, C_{{\ell}}^{{BB}}$", fontsize=16)
    plt.xlabel(rf"$\ell$", fontsize=18)
    plt.title(f"Test Quadrant", fontsize=18)
    plt.savefig(save_dir+f'/Dl_NN_ILC_compare_{slurm_num}.png', dpi=600, bbox_inches='tight')
    plt.close()

    plt.figure(dpi=400)
    plt.loglog(ell_hp, NN_Dl/true_Dl, label="NN Cleaned") 
    #plt.loglog(ell_hp, ILC_Dl/true_Dl, label="Real ILC (full-sky)") 
    plt.loglog(ell_hp, CMB_FG_all_Dl/true_Dl, label="CMB+FG") 
    #plt.loglog(ell_hp, HILC_Dl/true_Dl, label="HILC") 
    plt.legend()
    plt.xlim([10,lmax+1])
    plt.ylim([0, 1e2])
    plt.ylabel(rf"$C_{{\ell}}^{{clean}} / C_{{\ell}}^{{BB, True}} $", fontsize=18)
    plt.xlabel(rf"$\ell$", fontsize=18)
    plt.title(f"Test Quadrant", fontsize=18)
    plt.savefig(save_dir+f'/Dl_frac_NN_ILC_compare_{slurm_num}.png', dpi=600, bbox_inches='tight')
    plt.close()

    plt.figure(dpi=400)
    plt.loglog(ell_hp, NN_Dl-true_Dl, label="NN Cleaned") 
    #plt.loglog(ell_hp, ILC_Dl-true_Dl, label="Real ILC (full-sky)") 
    plt.loglog(ell_hp, CMB_FG_all_Dl-true_Dl, label="CMB+FG") 
    #plt.loglog(ell_hp, HILC_Dl-true_Dl, label="HILC") 
    plt.title(f"Test Quadrant", fontsize=18)
    plt.legend()
    plt.xlim([10,lmax+1])
    plt.ylim([0, 1e2])
    plt.ylabel(rf"$|C_{{\ell}}^{{clean}} - C_{{\ell}}^{{BB, True}}| $", fontsize=18)
    plt.xlabel(rf"$\ell$", fontsize=18)
    plt.savefig(save_dir+f'/Dl_diff_NN_ILC_compare_{slurm_num}.png', dpi=600, bbox_inches='tight')
    plt.close()

# Normalize
def normalize(input: np.ndarray, norm_stats: dict, input_type: str = "input") -> np.ndarray:
    """
    Normalize input data based on mean and std from norm_stats.
    
    Parameters:
    - input (np.ndarray): Input data to be normalized.
    - norm_stats (dict): Dictionary containing mean and std values.
    - input_type (str): Type of input ("input" or "target").
    
    Returns:
    - np.ndarray: Normalized input data.
    """
    
    if input_type == "input":
        normalized_maps = input.copy()
        
        # Convert mean and std to numpy arrays for broadcasting
        #input_mean = np.array([0.12784153048700136, 0.2723305281328682, 0.8040787590335223, 1.8362576411468257]) 
        #input_std = np.array([1.9754622761865346, 4.443631621959182, 14.423960413241652, 35.24276126291022])
        input_mean = norm_stats["input_mean"][0]
        input_std  = norm_stats["input_std"][0]
        
        # Ensure input is a numpy array
        if not isinstance(input, np.ndarray):
            raise ValueError("Input must be a numpy array.")
        
        # Normalize 
        input_normalized = (input - input_mean) / input_std
    
        return input_normalized

    elif input_type == "target":
        target_mean = norm_stats["target_mean"]
        target_std = norm_stats["target_std"]
        
        # Ensure input is a numpy array
        if not isinstance(input, np.ndarray):
            raise ValueError("Input must be a numpy array.")
        
        target_normalized = (input - target_mean) / target_std
        return target_normalized
    else:
        raise ValueError("Invalid input_type. Must be 'input' or 'target'.")

# Denormalize
def denormalize(input, norm_stats, input_type="input"):
    if input_type == "input":
        denormalized_maps = input.copy()
        
        # Convert mean and std to numpy arrays for broadcasting
        #input_mean = np.array([0.12784153048700136, 0.2723305281328682, 0.8040787590335223, 1.8362576411468257]) 
        #input_std = np.array([1.9754622761865346, 4.443631621959182, 14.423960413241652, 35.24276126291022])
        input_mean = norm_stats["input_mean"][0]
        input_std = norm_stats["input_std"][0]
        
        # Ensure input is a numpy array
        if not isinstance(input, np.ndarray):
            raise ValueError("Input must be a numpy array.")
        
        # Denormalize each map
        input_denormalized = (input * input_std) + input_mean
        return input_denormalized

    elif input_type == "target":
        #target_mean = -0.005378828849643469
        #target_std = 0.07710282504558563
        target_mean = norm_stats["target_mean"]
        target_std = norm_stats["target_std"]
        
        # Ensure input is a numpy array
        if not isinstance(input, np.ndarray):
            raise ValueError("Input must be a numpy array.")
        
        # Correct denormalization formula
        target_denormalized = (input * target_std) + target_mean
        return target_denormalized
    else:
        raise ValueError("Invalid input_type. Must be 'input' or 'target'.")

# Determine device (GPU or CPU)
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
# Visualize a few predictions
# Visualize a few predictions
def visualize_predictions(inputs, targets, predictions,
                          fg_all, 
                          nn_corrected, 
                          og_mse_value, 
                          nn_corrected_mse_value,
                          nn_mse_value,
                          dataset_type, 
                          verbose=False, 
                          freq_obs=["93"], 
                          save_path="unet_visualize_imgs",
                          ):

    plt.figure(figsize=(12, 5), dpi=150)
    # (four_channel_tensor, patches_dict["ILC_residual"][i, j], 
    #                               patches_dict["NN_pred"],
    #                               patches_dict["NN_corrected_residuals"],
                                    # ilc_mse_value,
                                    # nn_mse_value,
    #                               verbose=False, freq_obs=["93", "143", "220", "280"], 
    #                               save_path="unet_visualize_imgs"):

    # Get the global min and max for color scaling (across all images)
    all_data = np.concatenate([
        #inputs.cpu().numpy().flatten(),
        targets.squeeze().flatten(),
        #predictions.cpu().numpy().squeeze().flatten()
    ])
    vmin = np.min(all_data)
    vmax = np.max(all_data)

    input_vmin = np.mean(inputs.flatten())
    input_vmax = np.mean(inputs.flatten())

    # Plot each channel of the input separately
    num_channels = 1
    n_rows, n_cols = 2, 3 
    print(f"NUM CHANNELS: {num_channels}")
    for i in range(num_channels):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.title(rf"CMB + F.G ($\ell > 400$)", fontsize=12)
        img = plt.imshow(inputs, cmap="viridis")#, vmin=input_vmin, vmax=input_vmax)
        cbar = plt.colorbar(img, fraction=0.046, pad=0.04)
        
        #cbar.set_ticks(np.linspace(input_vmin, input_vmax, 5))
        cbar.ax.tick_params(labelsize=11)
        cbar.set_label(r"$\mu K$", fontsize=12)  # Set colorbar label
        if verbose == True:
            print(inputs[index, i])

    # Plot the target
    ax = plt.subplot(n_rows, n_cols, num_channels + 1)
    plt.title(rf"F.G ($\ell < 400$)", fontsize=12)
    img_target = plt.imshow(targets, cmap="viridis", vmin=vmin, vmax=vmax)
    cbar_target = plt.colorbar(img_target, ax=ax, fraction=0.046, pad=0.04)
    cbar_target.set_ticks(np.linspace(vmin, vmax, 5))
    cbar_target.ax.tick_params(labelsize=11)
    cbar_target.set_label(r"$\mu K$", fontsize=12)  # Set colorbar label

    # Plot the prediction
    ax_pred = plt.subplot(n_rows, n_cols, num_channels + 2)
    plt.title(rf"NN Prediction (MSE $= {nn_mse_value/ 1e-1:.2f} \times 10^{{-1}} \, \mu K^2$)", fontsize=12)
    img_pred = plt.imshow(predictions, cmap="viridis")#, vmin=vmin, vmax=vmax)#, vmin=0, vmax=1)
    cbar_pred = plt.colorbar(img_pred, ax=ax_pred, fraction=0.046, pad=0.04)
    #cbar_pred.set_ticks(np.linspace(vmin, vmax, 5))
    cbar_pred.ax.tick_params(labelsize=11)
    cbar_pred.set_label(r"$\mu K$", fontsize=12)  # Set colorbar label

    # true_minus_pred
    true_minus_pred = targets - predictions
    ax_diff = plt.subplot(n_rows, n_cols, num_channels + 3)
    plt.title(rf"NN - F.G ($\ell < 400$)", fontsize=12)
    img_diff = plt.imshow(true_minus_pred, cmap="viridis")#, vmin=vmin, vmax=vmax)#, vmin=0, vmax=1)
    cbar_diff = plt.colorbar(img_diff, ax=ax_diff, fraction=0.046, pad=0.04)
    #cbar_pred.set_ticks(np.linspace(vmin, vmax, 5))
    cbar_diff.ax.tick_params(labelsize=11)
    cbar_diff.set_label(r"$\mu K$", fontsize=12)  # Set colorbar label
    
    # Plot the total OG F.G
    #nn_mse = 
    ax_og = plt.subplot(n_rows, n_cols, num_channels + 4)
    plt.title(rf"F.G (all $\ell$) (MSE $= {og_mse_value/ 1e-1:.2f} \times 10^{{-1}} \, \mu K^2$)", fontsize=12)
    img_pred = plt.imshow(fg_all, cmap="viridis")#, vmin=vmin, vmax=vmax)#, vmin=0, vmax=1)
    cbar_pred = plt.colorbar(img_pred, ax=ax_og, fraction=0.046, pad=0.04)
    #cbar_pred.set_ticks(np.linspace(vmin, vmax, 5))
    cbar_pred.ax.tick_params(labelsize=11)
    cbar_pred.set_label(r"$\mu K$", fontsize=12)  # Set colorbar label

    # Plot the NN corrected
    ax_NN_corr = plt.subplot(n_rows, n_cols, num_channels + 5)
    plt.title(rf"$\Delta$NN (MSE $= {nn_corrected_mse_value/ 1e-1:.2f} \times 10^{{-1}} \, \mu K^2$)", fontsize=12)
    img_pred = plt.imshow(nn_corrected, cmap="viridis")#, vmin=vmin, vmax=vmax)#, vmin=0, vmax=1)
    cbar_pred = plt.colorbar(img_pred, ax=ax_NN_corr, fraction=0.046, pad=0.04)
    #cbar_pred.set_ticks(np.linspace(vmin, vmax, 5))
    cbar_pred.ax.tick_params(labelsize=11)
    cbar_pred.set_label(r"$\mu K$", fontsize=12)  # Set colorbar label
    
    # Adjust spacing between subplots
    plt.suptitle(f"NN Prediction and Residuals ({dataset_type})", fontsize=14, fontweight='bold')
    plt.subplots_adjust(wspace=0.3, hspace=0.3)  
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to make space for suptitle
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"Figure saved at: {save_path}")
    plt.show()

def loss_func_corr(true, pred, delta_ell=50, ell_cutoff=200, 
                       res_arcmin=res_arcmin, stamp_size_pixels=stamp_size_pixels):
    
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

def evaluate_model_new(patches_dict, unet_model, slurm, trial, index_mapping, norm_stats, save_dir, target_type="93.0 GHz", loss_func="mse"):

    def wmse_loss(true, pred):
        N = np.sum(true ** 2)  # scalar
        pixel_sum = np.sum((true - pred) ** 2)  # scalar
        loss = pixel_sum / N
        return loss
                            
    # Initialize storage for saliency maps
    patches_dict["NN_saliency"] = np.zeros_like(patches_dict["FG_large"])
    
    # Initialize storage for predictions from the first model
    patches_dict["NN_pred"] = np.zeros_like(patches_dict["CMB_FG_all"])
    patches_dict["NN_corrected"] = patches_dict["CMB_FG_all"].copy()  # obs_all - nn_pred
    patches_dict["NN_corrected_residuals"] = patches_dict["CMB_FG_all"].copy()  # fg - nn_pred
    
    # Initialize counters and storage for MSE calculations
    num_grtr_train_valid, num_grtr_test = 0, 0
    
    # Print the total number of parameters in the model
    total_params = sum(p.numel() for p in unet_model.parameters())
    print(f"Total number of parameters: {total_params}")
    
    # Initialize the tqdm progress bar with total number of patches
    total_patches = patches_dict["FG_large"].shape[0] * patches_dict["FG_large"].shape[1]
    
    # Track total processing time
    total_start_time = time.time()
    
    ## Create subdir to store imshow patches
    imshow_dir = f"{save_dir}/{slurm}"
    check_mkdir(imshow_dir)

    # Lists to store MSE values for train_valid vs. test
    nn_mse_train_valid,  nn_mse_test        = [], []
    fg_all_mse_train_valid, fg_all_mse_test = [], []
    nn_corrected_mse_train_valid, nn_corrected_mse_test = [], []

    num_grtr_train_valid, num_grtr_test = 0, 0
    count_corr_good_test, count_corr_good_train = 0,0 
    
    device = get_device()
    unet_model.to(device) # Ensure the model is on the correct device

    # File to save num_grtr for each slurm, trial
    file_path = f"{save_dir}/num_grtr_leakyrelu.txt"
    
    # Define the column names and corresponding values
    column_names = ["slurm_num", "num", "num_grtr_train_valid", "num_grtr_test"]
    header = "\t".join(column_names) + "\n"
    
    # Check if the file already has the header
    try:
        with open(file_path, "r") as file:
            first_line = file.readline().strip()
    except FileNotFoundError:
        first_line = ""  # If file doesn't exist, header will be written
    
    # Write header only if it's not already present
    if first_line != "\t".join(column_names):
        with open(file_path, "a") as file:
            file.write(header)

    # Get patches of specified indices
    #index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels)
    quadrant_names = [("first_half", "left"), ("first_half", "right"), 
                          ("second_half", "left"), ("second_half", "right")]
    
    # Use tqdm to create a progress bar and track time
    bad_indices, good_indices = [], []
    cov_1_train_valid_good_ind, cov_1_test_good_ind =  [], []
    
    with tqdm(total=total_patches, desc=f"Processing Model {slurm}, {trial}", unit="patch") as pbar:
        for quad_count, quadrant_name in enumerate(quadrant_names): 
            # Lists to store MSE values for each quad
            nn_mse = []
            fg_mse = []
            nn_corrected_mse = []
            cov_1, cov_2 = [], []

            indices = index_mapping[quadrant_name[0]][quadrant_name[1]]["indices"]
    
            if quad_count in [0, 1, 2]:
                dataset_type = "train_valid"
            elif quad_count == 3:
                dataset_type = "test"
    
            nn_corrected_num_grtr = 0
            
            for i in range(1, patches_dict["FG_large"].shape[0] - 1):  
                for j in range(patches_dict["FG_large"].shape[1]):  
                    # Skip non-dataset_type patches
                    if (i, j) not in indices: 
                        #print(f"  Skipping non-{dataset_type} patch at row {i}, column {j}.")
                        continue
    
                    # Skip null patches
                    image = patches_dict["FG_large"][i, j] 
                    if not np.any(image):
                        #print(f"  Skipping null patch at row {i}, column {j}.")
                        continue

                    #if j > 1 or i > 4:
                        #print(f"  Skipping row {i}, column {j}.")
                        #continue
    
                    # Start time measurement before processing the patch
                    start_time = time.time()
    
                    # Retrieve input patch and normalize
                    print(i, j)
                    #input_patch = patches_dict['CMB_FG_small'][i, j]
                    #if target_type == "fg_only_no_norm_220" or target_type == "220_fg_only":
                    input_patch = patches_dict['FG_small'][i, j]
                    norm_input = normalize(input_patch, norm_stats, "input")
                    norm_input_tensor = torch.tensor(norm_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                    norm_input_tensor.requires_grad_()  # Enable gradient computation for input
                    #print(norm_input)
                    
                    # Evaluate the neural network model
                    unet_model.eval()
                    output = unet_model(norm_input_tensor)
                    nn_pred = output.cpu().squeeze().detach().numpy()
    
                    # Denormalize the prediction
                    nn_pred = denormalize(nn_pred, norm_stats, "target")
    
                    # Store the prediction in the dictionary
                    patches_dict["NN_pred"][i, j] = nn_pred
                    #print("denorm pred: ", nn_pred)
    
                    # Store the NN corrected map
                    nn_corrected = patches_dict["CMB_FG_all"][i, j] - nn_pred
                    patches_dict["NN_corrected"][i, j] = nn_corrected
    
                    # Store the NN-corrected residuals (effectively fg - nn_pred)
                    fg_all  = patches_dict["FG_all"][i, j]
                    nn_corrected_residuals =  fg_all - nn_pred
                    patches_dict["NN_corrected_residuals"][i, j] = nn_corrected_residuals
    
                    # Compute the saliency map
                    score = output.max()  # Get the max activation
                    score.backward()  # Backpropagate to get gradients
                    
                    # Get the gradients and compute the saliency map
                    saliency = norm_input_tensor.grad.data.abs().squeeze().cpu().numpy()
                    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())  # Normalize
    
                    # Save the normalized saliency map
                    patches_dict["NN_saliency"][i, j] = saliency
    
                    # Retrieve true target value
                    fg_large = patches_dict["FG_large"][i, j]
                    fg_small = patches_dict["FG_small"][i, j]
    
                    # Compute the MSE for the NN prediction - true
                    if loss_func == "mse":
                        
                        nn_mse_value = np.mean((nn_pred - fg_large) ** 2)
                        nn_mse.append(nn_mse_value)
                        print(f"    NN MSE:   {nn_mse_value:.6f}")

                        # Compute the MSE for nn corrected map
                        nn_corrected_mse_value = np.mean(nn_corrected_residuals ** 2)
                        nn_corrected_mse.append(nn_corrected_mse_value)
                        print(f"    NN_corrected MSE:  {nn_corrected_mse_value:.6f}")
        
                        # Compute the MSE for the un-cleaned map (effectively fg**2)
                        og_mse_value = np.mean(fg_all ** 2)
                        fg_mse.append(og_mse_value)
                        print(f"    FG (all-scales) MSE: {og_mse_value:.6f}")
        
                        # Print MSE difference
                        nn_minus_true = nn_corrected_mse_value - og_mse_value
                        print(f"    NN_Corrected - FG_all: {nn_minus_true:.6f}")
        
                        # Print relative MSE difference
                        nn_rel_diff = np.abs(nn_minus_true / nn_corrected_mse_value)
                        print(f"    Relative difference: {nn_rel_diff:.6f}")
        
                        # Count number of patches with larger MSE than original FG
                        if og_mse_value < nn_corrected_mse_value:
                            nn_corrected_num_grtr += 1
                        
                    elif loss_func == "wmse":
                        wmse_loss(fg_large, nn_pred)
                        
                        nn_mse_value = wmse_loss(fg_large, nn_pred)
                        nn_mse.append(nn_mse_value)
                        print(f"    NN WMSE:   {nn_mse_value:.6f}")

                        # Compute the MSE for nn corrected map
                        nn_corrected_mse_value = np.mean(nn_corrected_residuals ** 2)/np.sum(nn_corrected_residuals ** 2)
                        nn_corrected_mse.append(nn_corrected_mse_value)
                        print(f"    NN_corrected WMSE:  {nn_corrected_mse_value:.6f}")
        
                        # Compute the MSE for the un-cleaned map (effectively fg**2)
                        og_mse_value = np.mean(fg_all ** 2)/np.sum(fg_all ** 2)
                        fg_mse.append(og_mse_value)
                        print(f"    FG (all-scales) WMSE: {og_mse_value:.6f}")
        
                        # Print MSE difference
                        nn_minus_true = nn_corrected_mse_value - og_mse_value
                        print(f"    NN_Corrected - FG_all: {nn_minus_true:.6f}")
        
                        # Print relative MSE difference
                        nn_rel_diff = np.abs(nn_minus_true / nn_corrected_mse_value)
                        print(f"    Relative difference: {nn_rel_diff:.6f}")
        
                        # Count number of patches with larger MSE than original FG
                        if og_mse_value < nn_corrected_mse_value:
                            nn_corrected_num_grtr += 1

                    ######################################### COVARIANCE #########################################
                    input_mean, input_std = norm_stats['input_mean'], norm_stats['input_std']
                    target_mean, target_std = norm_stats['target_mean'], norm_stats['target_std']
                    fg_large_norm = (fg_large-target_mean)#/target_std
                    pred_norm = (nn_pred - input_mean)#/input_std
                
                    # Cov 1
                    #corr1 = (np.cov(pred_norm.flatten(), fg_large_norm.flatten())/np.sqrt(np.var(pred.flatten())*np.var(fg_large.flatten())))[0,1]
                    corr1 = np.corrcoef(pred_norm.flatten(), fg_large_norm.flatten())[0,1]
                    cov_1.append(corr1)
                    print("spatial corr: ", corr1)
        
                    # Now compute the correlation between the current patch and every other patch in fg_large
                    corr_all = []
                    for x in range(patches_dict["FG_large"].shape[0]):
                        for y in range(patches_dict["FG_large"].shape[1]):
                            corr = np.corrcoef(pred_norm.flatten(), (patches_dict["FG_large"][x,y] - target_mean).flatten())[0, 1]
                            corr_all.append(corr)
                    
                    # Ignore NaN values when calculating top_X
                    corr_all = np.array(corr_all)
                    top_X = np.nanpercentile(corr_all, 84)  # Use np.nanpercentile to ignore NaNs
        
                    # Cov 2
                    ell_array_cmb, cl_pred_X_true = calculate_2d_spectrum(nn_pred, 
                                                            fg_large, 
                                                            delta_ell=delta_ell, 
                                                            ell_max=ell_cutoff,
                                                            pix_size=res_arcmin, 
                                                            N=stamp_size_pixels, 
                                                            lib_mode='NumPy'
                                                           )
                    ell_array_cmb, cl_pred_pred = calculate_2d_spectrum(nn_pred, 
                                                            nn_pred, 
                                                            delta_ell=delta_ell, 
                                                            ell_max=ell_cutoff,
                                                            pix_size=res_arcmin, 
                                                            N=stamp_size_pixels, 
                                                            lib_mode='NumPy'
                                                           )
        
        
                    ell_array_cmb, cl_true_true = calculate_2d_spectrum(fg_large, 
                                                            fg_large, 
                                                            delta_ell=delta_ell, 
                                                            ell_max=ell_cutoff,
                                                            pix_size=res_arcmin, 
                                                            N=stamp_size_pixels, 
                                                            lib_mode='NumPy'
                                                           )
                    normalized_cross_ps = cl_pred_X_true / np.sqrt(cl_true_true*cl_pred_pred)
    
                    
                    corr2 = np.mean(normalized_cross_ps)
                    cov_2.append(corr2)
        
                    # Inside your loop where you plot the panels
                    if corr1 > top_X:  # and dataset_type == "test":
                        if dataset_type == 'test':
                            count_corr_good_test += 1
                            cov_1_test_good_ind.append((i, j))  # Add to test list
                        elif dataset_type == 'train_valid':
                            count_corr_good_train += 1
                            cov_1_train_valid_good_ind.append((i, j))  # Add to train_valid list
    
                    # Calculate the time taken to process this patch
                    end_time = time.time()
                    time_taken = end_time - start_time
    
                    # Print the time taken to process the patch
                    print(f"Processed patch (i={i}, j={j}) for Model 1 in {time_taken:.4f} seconds")
    
                    # Update the progress bar with each processed patch
                    pbar.update(1)
    
            if dataset_type == "train_valid":
                #nn_corrected_mse_train_valid, fg_all_mse_train_valid, nn_mse_train_valid = [], [], [] 
                nn_mse_train_valid.extend(nn_mse)
                fg_all_mse_train_valid.extend(fg_mse)
                nn_corrected_mse_train_valid.extend(nn_corrected_mse)
                print(nn_corrected_mse_train_valid)
                num_grtr_train_valid += nn_corrected_num_grtr

            if dataset_type == "test":
                #nn_corrected_mse_test, fg_all_mse_test, nn_mse_test = [], [], [] 
                
                nn_mse_test.extend(nn_mse)
                fg_all_mse_test.extend(fg_mse)
                nn_corrected_mse_test.extend(nn_corrected_mse)
        
                num_grtr_test += nn_corrected_num_grtr
    
    # Save the dictionary after processing all patches
    save_path = f"{save_dir}/nn_results_{slurm}_{trial}.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump(patches_dict, f)
    
    print(f"Results saved to {save_path}")
    
    # Print the overall results
    print(f"(Train/valid) | # patches NN MSE > FG_all MSE: {num_grtr_train_valid}")
    print(f"(Test)        | # patches NN MSE > FG_all MSE: {num_grtr_test}")

    # Save metrics for ALL patches in sky
    all_patches_NN_results = {
        "nn_mse_test": nn_mse_test,
        "fg_all_mse_test": fg_all_mse_test,
        "nn_corrected_mse_test": nn_corrected_mse_test,
        
        "nn_mse_train_valid": nn_mse_train_valid,
        "fg_all_mse_train_valid": fg_all_mse_train_valid,
        "nn_corrected_mse_train_valid": nn_corrected_mse_train_valid,
    }

    # Convert to np arrays and save
    for name, data in all_patches_NN_results.items():
        np.save(save_dir + name, np.array(data))
    
    total_end_time = time.time()
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds.")

    print(rf"(Train/valid) | # patches NN MSE $>$  FG_all MSE: {num_grtr_train_valid}")
    print(rf"(Test) | # patches NN MSE $>$ FG_all MSE: {num_grtr_test}")
    
    # Define the column names and corresponding values
    values = [slurm, trial, num_grtr_train_valid, num_grtr_test]
    
    # Write to the file
    with open(file_path, "a") as file:
        
        # Write values
        file.write("\t".join(map(str, values)) + "\n")  
    
    print(f"File saved: {file_path}")

    return count_corr_good_test, all_patches_NN_results


# def evaluate_model(patches_dict, unet_model, slurm_num, num, index_mapping, norm_stats, save_dir, target_type="93.0 GHz"):

#     """
#     Evaluate the model on the provided patches dictionary.

#     Parameters:
#     - patches_dict: Dictionary containing patch data. dict_keys(['CMB_FG_all', 'CMB_FG_small', 'FG_large', 'FG_all', 'NN_pred', 'NN_corrected'])
#     - unet_model: The neural network model to evaluate.
#     - index_mapping: dict containing indices for each quadrant

#     Returns:
#     nn_results_dict containing mse arrays for all ilc and nn
#     """
#     # Track total processing time
#     total_start_time = time.time()
    
#     ## Create subdir to store imshow patches
#     imshow_dir = f"{save_dir}/{slurm_num}"
#     check_mkdir(imshow_dir)

#     # Initialize new subdicts to be filled later - unnecessary, will use one full-sky patches container and fill in train/valid/test quads
#     # patches_dict["NN_pred"] = {} 
#     # patches_dict["NN_corrected"] = {} 
#     # patches_dict["NN_corrected_residuals"] = {} 

#     # Initialize new keys
#     patches_dict["NN_pred"] = np.zeros_like(patches_dict["CMB_FG_all"])
#     patches_dict["NN_corrected"] = patches_dict["CMB_FG_all"].copy()  # obs_all - nn_pred
#     patches_dict["NN_corrected_residuals"] = patches_dict["CMB_FG_all"].copy() # keep the poles, equal to fg - nn_pred

#     # Lists to store MSE values for train_valid vs. test
#     nn_mse_train_valid,  nn_mse_test        = [], []
#     fg_all_mse_train_valid, fg_all_mse_test = [], []
#     nn_corrected_mse_train_valid, nn_corrected_mse_test = [], []

#     num_grtr_train_valid, num_grtr_test = 0, 0

#     device = get_device()
#     unet_model.to(device) # Ensure the model is on the correct device

#     # File to save num_grtr for each slurm, trial
#     file_path = f"{save_dir}/num_grtr.txt"
    
#     # Define the column names and corresponding values
#     column_names = ["slurm_num", "num", "num_grtr_train_valid", "num_grtr_test"]
#     header = "\t".join(column_names) + "\n"
    
#     # Check if the file already has the header
#     try:
#         with open(file_path, "r") as file:
#             first_line = file.readline().strip()
#     except FileNotFoundError:
#         first_line = ""  # If file doesn't exist, header will be written
    
#     # Write header only if it's not already present
#     if first_line != "\t".join(column_names):
#         with open(file_path, "a") as file:
#             file.write(header)

#     # Get patches of specified indices
#     #index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels)
#     quadrant_names = [("first_half", "left"), ("first_half", "right"), 
#                           ("second_half", "left"), ("second_half", "right")]

#     for quad_count, quadrant_name in enumerate(quadrant_names): 
#         # Lists to store MSE values for each quad
#         nn_mse = []
#         fg_mse = []
#         nn_corrected_mse = []
    
#         indices = index_mapping[quadrant_name[0]][quadrant_name[1]]["indices"]
#         #indices_gal = index_mapping_gal[quadrant_name[0]][quadrant_name[1]]["indices"]
        
#         if quad_count in [0, 1, 2]:
#             dataset_type = "train_valid"
#         elif quad_count == 3:
#             dataset_type = "test"

#         # Ignore the first and last rows
#         nn_corrected_num_grtr = 0
#         for i in range(1, patches_dict["FG_large"].shape[0] - 1):  
#             row_start_time = time.time()  # Time each row processing
#             print(f"Processing row {i}/{patches_dict['FG_large'].shape[0] - 2}...")
    
#             for j in range(patches_dict["FG_large"].shape[1]):  
    
#                 # Check if it is test patch!
#                 if (i, j) not in indices: # Skip evaluation if not dataset_type patch!
#                     print(f"  Skipping non-{dataset_type} patch at row {i}, column {j}.")
#                     continue
    
#                 # Check if the image is null
#                 image = patches_dict["FG_large"][i, j]  # Retrieve X_ij
#                 if not np.any(image):  # Skip if all pixel values are zero
#                     print(f"  Skipping null patch at row {i}, column {j}.")
#                     continue
    
#                 # Start timing for processing this image
#                 image_start_time = time.time()
#                 print(f"  Processing patch at row {i}, column {j}...")

#                 # Retrieve input patch
#                 input = patches_dict['CMB_FG_small'][i,j]

#                 # Normalize
#                 norm_input = normalize(input, norm_stats, "input")

#                 # Convert to tensor
#                 norm_input_tensor = torch.tensor(norm_input, dtype=torch.float32)

#                 # Add a batch dimension and move to the appropriate device
#                 norm_input_tensor = norm_input_tensor.unsqueeze(0).unsqueeze(0).to(device)
#                 print(f"Input shape: {norm_input_tensor.shape}")
    
#                 # Evaluate the neural net model
#                 unet_model.eval()  # Put the model in evaluation mode
#                 with torch.no_grad():
#                     nn_pred = unet_model(norm_input_tensor).cpu().squeeze().numpy()
    
#                 # Denormalize
#                 nn_pred = denormalize(nn_pred, norm_stats, "target")
    
#                 # Store the prediction in patches_dict["NN_pred_residuals"]
#                 patches_dict["NN_pred"][i, j] = nn_pred
    
#                 # Store the NN corrected map
#                 nn_corrected = patches_dict["CMB_FG_all"][i, j] - nn_pred
#                 patches_dict["NN_corrected"][i, j] = nn_corrected
    
#                 # Store the NN-corrected residuals (effectively fg - nn_pred)
#                 fg_all  = patches_dict["FG_all"][i, j]
#                 nn_corrected_residuals =  fg_all - nn_pred
#                 patches_dict["NN_corrected_residuals"][i, j] = nn_corrected_residuals

#                 # Retrieve true target value
#                 fg_large = patches_dict["FG_large"][i, j]
    
#                 # Compute the MSE for the NN prediction - true
#                 nn_mse_value = np.mean((nn_pred - fg_large) ** 2)
#                 nn_mse.append(nn_mse_value)
#                 print(f"    NN MSE:   {nn_mse_value:.6f}")
    
#                 # Compute the MSE for nn corrected map
#                 nn_corrected_mse_value = np.mean(nn_corrected_residuals ** 2)
#                 nn_corrected_mse.append(nn_corrected_mse_value)
#                 print(f"    NN_corrected MSE:  {nn_corrected_mse_value:.6f}")
    
#                 # Compute the MSE for the un-cleaned map (effectievly fg**2)
#                 og_mse_value = np.mean(fg_all** 2)
#                 fg_mse.append(og_mse_value)
#                 print(f"    FG (all-scales) MSE: {og_mse_value:.6f}")

#                 # Print MSE difference
#                 nn_minus_true = nn_corrected_mse_value - og_mse_value
#                 print(f"    NN_Corrected - FG_all: {nn_minus_true:.6f}")

#                 # Print relative MSE difference
#                 nn_rel_diff = np.abs(nn_minus_true/nn_corrected_mse_value)
#                 print(f"    Relative difference: {nn_rel_diff:.6f}")
    
#                 # Count num of points with larger MSE than og
#                 if og_mse_value < nn_corrected_mse_value:
#                     nn_corrected_num_grtr += 1
    
#                 # Visualize patches: save to subdir
#                 # visualize_predictions(input, 
#                 #                       fg_large, # target fg
#                 #                       nn_pred,  # predicted fg
#                 #                       fg_all,   # uncleaned map
#                 #                       nn_corrected, # obs_all - nn_pred
#                 #                       og_mse_value, # uncleaned map mse
#                 #                       nn_corrected_mse_value, # remaining fg mse
#                 #                       nn_mse_value, # true-pred
#                 #                       dataset_type=dataset_type,
#                 #                       verbose=False, 
#                 #                       freq_obs=["220"], 
#                 #                       save_path=imshow_dir+f"/trial_{num}_{i}_{j}"+f"_{dataset_type}")
    
#                 # End timing for processing this one PATCH
#                 image_end_time = time.time()
#                 print(f"  Patch processed in {image_end_time - image_start_time:.2f} seconds.")
    
#             row_end_time = time.time()
#             print(f"Row {i} processed in {row_end_time - row_start_time:.2f} seconds.")

#         # Print metrics for one quad
#         print(rf"(Quad {quad_count}) | # patches NN MSE $>$ FG_all MSE: {nn_corrected_num_grtr}")
    
#         if dataset_type == "train_valid":
#             nn_corrected_mse_train_valid, fg_all_mse_train_valid, nn_mse_train_valid = [], [], [] 
#             nn_mse_train_valid.extend(nn_mse)
#             fg_all_mse_train_valid.extend(fg_mse)
#             nn_corrected_mse_train_valid.extend(nn_corrected_mse)
#             print(nn_corrected_mse_train_valid)
#             num_grtr_train_valid += nn_corrected_num_grtr

#         if dataset_type == "test":
#             nn_corrected_mse_test, fg_all_mse_test, nn_mse_test = [], [], [] 
            
#             nn_mse_test.extend(nn_mse)
#             fg_all_mse_test.extend(fg_mse)
#             nn_corrected_mse_test.extend(nn_corrected_mse)
    
#             num_grtr_test += nn_corrected_num_grtr

#     # Save metrics for ALL patches in sky
#     all_patches_NN_results = {
#         "nn_mse_test": nn_mse_test,
#         "fg_all_mse_test": fg_all_mse_test,
#         "nn_corrected_mse_test": nn_corrected_mse_test,
        
#         "nn_mse_train_valid": nn_mse_train_valid,
#         "fg_all_mse_train_valid": fg_all_mse_train_valid,
#         "nn_corrected_mse_train_valid": nn_corrected_mse_train_valid,
#     }

#     # Convert to np arrays and save
#     for name, data in all_patches_NN_results.items():
#         np.save(save_dir + name, np.array(data))
    
#     total_end_time = time.time()
#     print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds.")

#     print(rf"(Train/valid) | # patches NN MSE $>$  FG_all MSE: {num_grtr_train_valid}")
#     print(rf"(Test) | # patches NN MSE $>$ FG_all MSE: {num_grtr_test}")
    
#     # Define the column names and corresponding values
#     values = [slurm_num, num, num_grtr_train_valid, num_grtr_test]
    
#     # Write to the file
#     with open(file_path, "a") as file:
        
#         # Write values
#         file.write("\t".join(map(str, values)) + "\n")  
    
#     print(f"File saved: {file_path}")

#     return num_grtr_test, all_patches_NN_results

###############################################################################################################
import argparse
import matplotlib.pyplot as plt
    
if __name__ == '__main__':
    start_time = time.time()

    # Set up argument parser
    parser = argparse.ArgumentParser(description="Evaluate Neural Network on ILC Data.")
    parser.add_argument("--plot", type=str, default=None, help='Set plot style, e.g., "thin" for thin lines.')
    parser.add_argument("--restart", action="store_true", help="Restart the process and set is_new to True.")
    parser.add_argument("--range", type=int, nargs="+", required=True, help="Provide one or two integers for SLURM range.")
    parser.add_argument("--target", type=str, default="93.0 GHz", help="Target frequency to evaluate.")
    parser.add_argument("--simple_model", action="store_true", help="Set to True if using simple architecture")
    args = parser.parse_args()
    
    # Parse arguments
    args = parser.parse_args()
    is_new = args.restart
    simple_model = args.simple_model
    
    # Check if plot="thin" is passed
    if args.plot == "thin":
        # Set global line width
        plt.rcParams['lines.linewidth'] = 1
        print("Global line width set to 1 for 'thin' style.")
    
    # Optuna model and data input
    study_name = 'ML_single_freq'
    storage    = 'sqlite:///./database.db'
    model_file = 'singleFreq_ML_%d.pt'
    data_dir = "/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model"
    index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=True)
    
    target_type = args.target
    if target_type == "93.0 GHz":
        ell_cutoff = 400
        loss_func = "mse"
        #models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/optuna/" # RELU
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/leakyrelu"
        patches_dict_file = f"{data_dir}/1_freq_all.pkl"
        
    elif target_type == "220.0 GHz":
        ell_cutoff = 400
        loss_func = "mse"
        #models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/optuna/"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/leakyrelu/" 
        patches_dict_file = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_all.pkl"

    elif target_type == "no_norm_220":
        ell_cutoff = 400
        loss_func = "mse"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/no_normalization/"
        patches_dict_file = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_all.pkl"

    elif target_type == "fg_only_no_norm_220":
        ell_cutoff = 400
        loss_func = "mse"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/no_normalization/"
        patches_dict_file = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_all.pkl"

    elif target_type == "220_fg_only":
        ell_cutoff = 400
        loss_func = "mse"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/"
        patches_dict_file = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_all.pkl"

    elif target_type == "220_ellcut_200_rm_mean":
        ell_cutoff = 200
        loss_func = "mse"
        #models_dir = 
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "220_ellcut_200_no_norm":
        ell_cutoff = 200
        loss_func = "mse"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_no_norm/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "220_ellcut_200_divide_std":
        ell_cutoff = 200
        loss_func = "mse"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_no_norm/divide_std/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "220_ellcut_200_corr_loss_remove_mean":
        ell_cutoff = 200
        loss_func = "corr"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_corr_loss/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "ell_cutoff_200_corr_loss_no_norm":
        ell_cutoff = 200
        loss_func = "mse" # just for evaluating
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_corr_loss_no_norm/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "vanilla_mse":
        ell_cutoff = 200
        loss_func  = "mse"
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_no_norm/no_out/vanilla_mse"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/1_freq_220.0_ell{ell_cutoff}_no_out.pkl"
        
    elif target_type == "d12_ell_200_no_norm_rm":
        # Single slurm folder - slurm0 d12_ell_200_no_norm - see fixed slurm5 below!!
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "d12_220_ellcut_200_no_norm":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "d12_0_corr_loss_rm":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/0_corr_loss/rm_gal/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "d12_220_ellcut_200_no_norm_wg":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/with_gal/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"
        index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=False)
        print("Using galactic plane...")

    elif target_type == "d12_0_corr_loss_wg":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/0_corr_loss/with_gal/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"
        index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=False)
        print("Using galactic plane...")

    elif target_type == "d9_ell_200_no_norm_rm":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d9/1_freq_220.0_ell200_all.h5"

    elif target_type == "d12_rotated_wg":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rotated_dataset_wg/wmse/overfit/models/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"
        index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=False)
        print("Loading data for rotated training...")
        print("Using galactic plane...")

    elif target_type == "d9_overfit_no_norm_rm":
        ell_cutoff = 200
        loss_func = "mse" #"wmse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/vanilla_mse/"
        #models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d9/1_freq_220.0_ell200_all.h5"

    elif target_type == "d12_overfit_no_norm_rm":
        # Single slurm folder - slurm0 d12_ell_200_no_norm - see fixed slurm5 below!!
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/vanilla_mse/models/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "d12_correct_wmse_rm":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/correct_wmse/"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "d9_correct_wmse_wg":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/with_gal/correct_wmse"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d9/1_freq_220.0_ell200_all.h5"
        index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=False)
        print("Loading data for rotated training...")
        print("Using galactic plane...")

    elif target_type == "d12_3maps_vanilla_3layers":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/3_maps/optimized_training/3_layers"
        patches_dict_file = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"
        index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=True)

    elif target_type == "d12_vanilla_mse_rm_dyn":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/3_maps/correct_data/dynamic_unet/vanilla_mse/slurm4/singleFreq_ML_1.pt"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"

    elif target_type == "d12_rotated_rm":
        ell_cutoff = 200
        loss_func = "mse" 
        models_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rotated_dataset_rm/4_layers/models"
        patches_dict_file =  f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/d12/1_freq_220.0_ell{ell_cutoff}_all.pkl"
        index_mapping = patch_quad_mapping(res_arcmin, stamp_size_pixels, taper_width_pixels, pad_width_pixels, gal_mask=True)
        print("Loading data for rotated training...")
        
    save_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/eval_model/{target_type}"
    check_mkdir(save_dir)

    print(target_type)
    print("models dir: ", models_dir)
    print(patches_dict_file)
    model_rank = 0
    model_num = None
    norm_stats = norm_stats_dict[target_type]
    print(norm_stats)

    # Get test indices
    quadrant_names = [("first_half", "left"), ("first_half", "right"), 
                          ("second_half", "left"), ("second_half", "right")]
    quadrant_name = quadrant_names[3]
    test_indices = index_mapping[quadrant_name[0]][quadrant_name[1]]["indices"]
    
    #patches_dict_file = f"{data_dir}/patches_dictionary.pkl"
    #patches_dict_file = f"{data_dir}/test_patches_dictionary.pkl"
    #patches_dict_file = f"{data_dir}/testloader_patches_dictionary.pkl"
    #patches_dict_file = f"{data_dir}/full_patches_dictionary.pkl"
    
    best_num_grtr = 0
    if target_type == "d9_ell_200_no_norm_rm" or target_type == "d9_overfit_no_norm_rm" or target_type == "d9_overfit_no_norm_wg" or target_type == "d9_correct_wmse_wg":
        # Open the HDF5 file in read mode ('r')
        with h5py.File(patches_dict_file, 'r') as f:
            print(f.keys())
            # Create a dictionary from the keys in the file
            test_patches_dict = {key: f[key][...] for key in f.keys()}
        print(f"Loaded {patches_dict_file}")

    else:
        with open(patches_dict_file, "rb") as f:
            #patches_dict = pickle.load(f)
            test_patches_dict = pickle.load(f)

    # Add path of slurm
    num_slurm_dirs = 11

    # Wrap the loop with tqdm for progress tracking
    #for slurm_num in tqdm(range(num_slurm_dirs), desc="Processing SLURM directories", ncols=100):
    if len(args.range) == 1:
        loop_range = range(args.range[0])
        print(f"Looping through all slurm dirs until {args.range[0]}")
    elif len(args.range) == 2:
        loop_range = range(args.range[0], args.range[1])
        print(f"Looping through all slurm dirs in ({args.range[0]}, {args.range[1]})")
        
    for slurm_num in tqdm(loop_range, desc="Processing SLURM directories", ncols=100):
        slurm_num = 1
        #model_num = 3
        slurm_dir = f"{models_dir}/slurm{slurm_num}"
        if target_type == "d12_rotated_wg":
            slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rotated_dataset_wg/wmse/overfit/models/"
        
        elif target_type == "d9_overfit_no_norm_rm":
            #slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/correct_wmse/overfit/models/"
            slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/vanilla_mse/models/"

        elif target_type == "d12_overfit_no_norm_rm":
            #slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/correct_wmse/overfit/models/"
            slurm_dir = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/vanilla_mse/models/"
            
        # Check if dict already contains NN results AND if is_new == True
        if "NN_corrected" in test_patches_dict and test_patches_dict["NN_corrected"] is not None and is_new == False:
            print("Model already evaluate - running Cl analysis!")
            
            # Compute and compare ClBB
            cl_analysis_quad(test_patches_dict, 
                             test_indices, 
                             res_arcmin, 
                             stamp_size_pixels, 
                             taper_width_pixels, 
                             pad_width_pixels,
                             lmax, nside, 
                             save_dir, 
                             is_new=is_new)

            # # Compute and plot MSE
            # nn_mse = np.mean(test_patches_dict["NN_corrected_residuals"][test_indices] ** 2)
            # ilc_residual = test_patches_dict["ILC_residual"][test_indices]
            # ilc_mse = np.mean(ilc_residual ** 2)
            # hilc_residual = test_patches_dict["HILC_residual"][test_indices]
            # hilc_mse = np.mean(hilc_residual ** 2)
            # ilc_pp_residual = test_patches_dict["ILC_residual_per_patch"][test_indices]
            # ilc_pp_mse = np.mean(ilc_pp_residual ** 2)
            
            # plot_mse_comparison(nn_mse, ilc_mse, ilc_pp_mse, hilc_mse, slurm_num, model_num, data_dir, fig_label=fig_label)

        # Else, evaluate model on test data and make plots
        else:
            print(f"--------------")
            print(f"evaluating model for {target_type}...")
            print("dict file:", patches_dict_file)
            # Change to the current SLURM directory
            os.chdir(slurm_dir)
            print(f"Current SLURM directory: {os.getcwd()}")
            
            # Load best model
            if target_type == "d12_ell_200_no_norm_rm":
                num=17
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/slurm4/singleFreq_ML_%d.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            if target_type == "d12_correct_wmse_rm":
                num=19
                slurm=2
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/correct_wmse/slurm{slurm}/singleFreq_ML_%d.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            if target_type == "d9_correct_wmse_wg":
                num=7
                slurm=1
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/with_gal/correct_wmse/slurm{slurm}/singleFreq_ML_%d.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            elif target_type == "d9_ell_200_no_norm_rm":
                num=8
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/slurm0/singleFreq_ML_%d.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()
                
            elif target_type == "d12_rotated_wg":
                num=444
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rotated_dataset_wg/vanilla_mse/train_long/models/singleFreq_ML_best.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            elif target_type == "d9_overfit_no_norm_rm":
                num=444
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                #f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/correct_wmse/overfit/models/singleFreq_ML_latest.pt"
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/vanilla_mse/models/singleFreq_ML_best.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            elif target_type == "d12_overfit_no_norm_rm":
                num=444
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                #f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d9/d9_ell_200_no_norm/rm_gal/correct_wmse/overfit/models/singleFreq_ML_latest.pt"
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rm_gal/vanilla_mse/models/singleFreq_ML_latest.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            elif target_type == "d12_vanilla_mse_rm_dyn":
                slurm_num=4
                num=1
                unet_model = load_best_model.load_best_model().to(device)
                unet_model.eval()

            elif target_type == "d12_rotated_rm":
                num=449
                print(f"Loading model {num}")
                model = architecture.UNET(in_channels, out_channels, feature_dims).to(device)
                f_best_model = f"/scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/d12_ell_200_no_norm/rotated_dataset_rm/4_layers/models/singleFreq_ML_best.pt"
                #unet_model = model.load_state_dict(torch.load(f_best_model, map_location=device))
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file=f_best_model, model_num=num)
                unet_model.eval()

            else:
                num, unet_model = load_model(storage, study_name, model_rank, device, model_file, model_num=model_num)
            
            # Evaluate
            #nn_mse, ilc_mse, hilc_mse = evaluate_model(patches_dict, unet_model, slurm_num, num)
            print("evaluating model...")
            if loss_func == "mse" or loss_func== "wmse":
                num_grtr, NN_results_dict = evaluate_model_new(test_patches_dict, unet_model, slurm_num, 
                                                               num, index_mapping, norm_stats, save_dir, target_type, loss_func)
        
                if num_grtr > best_num_grtr:
                    best_model = unet_model
                    best_model_dir = slurm_dir
                    best_slurm = slurm_num
                    best_trial = num
    
                    # best_nn_patches_file = f"{save_dir}/best_nn_patches_{best_slurm}_{best_trial}.pkl"
                    best_num_grtr = num_grtr # update best num
                    
                    # Save dict with NN Results for best model
                    # with open(best_nn_patches_file, "wb") as file:
                    #     pickle.dump(test_patches_dict, file)

                # Plot and save
                plot_mse_comparison_all(NN_results_dict, slurm_num, num, data_dir, save_dir)

                # Compute and compare ClBB
                # cl_analysis_quad(test_patches_dict, 
                #                  test_indices, 
                #                  res_arcmin, 
                #                  stamp_size_pixels, 
                #                  taper_width_pixels, 
                #                  pad_width_pixels,
                #                  lmax, nside, save_dir, is_new=is_new)
        
                # Print finished slurm
                print(f"Finished: slurm {slurm_num}, model {num}")
                print(f"Number greater = {num_grtr}")
                print(f"Best model is slurm: {best_slurm}, trial: {num}, num_grtr: {best_num_grtr}") 

            # elif loss_func == "corr":
            #     corr_loss_test, NN_results_dict = evaluate_model_corr(test_patches_dict, unet_model, slurm_num, 
            #                                                    num, index_mapping, norm_stats, save_dir, target_type) 
            #     print(f"mean test loss: corr_loss_test")
                
            # Unpack all arrays in NN_results_dict and save them (using their key names) as global variables
            globals().update(NN_results_dict)
        
            # Switch back to the working directory
            os.chdir(data_dir)
            current_dir = os.getcwd()
            
            # Verify the change
            assert current_dir == data_dir, f"Working directory mismatch! Expected: {data_dir}, but got: {current_dir}"
        
    # Calculate and print the total runtime
    end_time = time.time()
    total_runtime = end_time - start_time
    print(f"Script completed in {total_runtime:.2f} seconds.")
