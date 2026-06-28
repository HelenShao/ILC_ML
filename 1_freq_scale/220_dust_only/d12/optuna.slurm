#!/bin/bash
#SBATCH --job-name=200_nonorm
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=hshao@alumni.princeton.edu

module purge
module load anaconda3/2022.10
conda activate torch-env

python /scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/fg_only/ell_cutoff_200_no_norm/main.py
