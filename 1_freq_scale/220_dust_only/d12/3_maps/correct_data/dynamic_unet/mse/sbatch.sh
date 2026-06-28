#!/bin/bash
for i in {0..5}
do
	cd slurm$i
	sbatch optuna.slurm
	cd ..
done
