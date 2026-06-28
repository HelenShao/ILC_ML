#!/bin/bash
for i in {0..10}
do
	cd slurm$i
	sbatch optuna.slurm
	cd ..
done
