#!/usr/bin/bash

#SBATCH -J onlypatch++_EGC
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_grad
#SBATCH -w ariel-g2
#SBATCH -t 2-0
#SBATCH -o logs/slurm-%A_onlypatch++_EGC.out

bash
conda activate mono
cd /nas2/data/heewon.hong/onlypatch++_heewon
bash train.sh configs/monodetr2.yaml

exit 0
