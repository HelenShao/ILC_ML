#!/bin/bash
#SBATCH --job-name=resume_22
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=hshao@alumni.princeton.edu

module purge
module load anaconda3/2022.10
conda activate torch-env

python /scratch/gpfs/hshao/ILC_ML/reproducing/unet_vanilla_4_freq/optuna/train_pp/gal_mask/resume_train.py
