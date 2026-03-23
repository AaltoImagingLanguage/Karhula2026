#!/bin/bash
#SBATCH --time=30:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --job-name=hcp4040
#SBATCH --output=cv.out

module load r
export CONDA_ENVS_PATH=../../model
module load mamba
source activate lnbrrr-env

#run the program
srun snakemake -s ./spec_snake.py --configfile ./spec_configs.yaml --cores 4