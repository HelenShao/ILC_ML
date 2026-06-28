#!/bin/bash
for i in {0..10}
do
	cd slurm$i
	cp ../optuna.slurm .
	cd ..
done

