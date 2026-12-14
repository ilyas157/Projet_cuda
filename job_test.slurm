#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512M
#SBATCH --time=00:05:00
#SBATCH --output=sujet_test-%j.out

srun ./sujet 512 512 8 8
srun ./sujet 512 512 16 16
srun ./sujet 1024 1024 8 8
srun ./sujet 1024 1024 16 16
