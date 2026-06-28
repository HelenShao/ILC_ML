#!/bin/bash
#SBATCH --job-name=wmse_no_temp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=hshao@alumni.princeton.edu

module purge
module load anaconda3/2022.10
conda activate torch-env

#python /scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/3_maps/correct_data/main.py
python /scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/d12/3_maps/correct_data/dynamic_unet/mse/no_temp/main_no_temp.py
