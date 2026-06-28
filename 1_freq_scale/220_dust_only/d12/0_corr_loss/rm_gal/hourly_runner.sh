#!/bin/bash

while true; do
    module purge
    module load anaconda3/2022.10
    conda activate torch-env
    echo "Running Python script at $(date)"
    python3 /scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/optuna/remove_worst.py >> /scratch/gpfs/hshao/ILC_ML/1_freq_scale/220_dust_only/optuna/remove_log.txt 2>&1
    sleep 1h
done


