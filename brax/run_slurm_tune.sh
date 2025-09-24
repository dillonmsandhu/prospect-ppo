#!/bin/bash
#SBATCH --job-name=tune_brax
#SBATCH --output=slurm/%j.out
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
#SBATCH --partition compsci-gpu
#SBATCH --gres=gpu:a5000:1 

ENV=$1
/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python sv_ppo.py --tune --config purejaxrl.py --envs $ENV
