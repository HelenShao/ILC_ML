#!/bin/bash
for i in {0..5}
do
	cd slurm$i
	cp ../optuna.slurm .
	cd ..
done

