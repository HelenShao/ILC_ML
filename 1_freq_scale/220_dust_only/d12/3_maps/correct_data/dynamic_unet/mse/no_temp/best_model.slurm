#!/bin/bash
#SBATCH --job-name=best_model
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --mem=50G
#SBATCH --time=09:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=hshao@princeton.edu

module purge
module load anaconda3
conda activate pyg

python best_model.py
