#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512M
#SBATCH --time=00:05:00
#SBATCH --output=sujet-%j.out

srun ./sujet 127 131 16 16
