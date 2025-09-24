#!/bin/bash
#SBATCH --job-name=sv_ppo_batch
#SBATCH --output=slurm/%j.out
#SBATCH --mem=64gb
#SBATCH --time=48:00:00
#SBATCH --partition compsci-gpu
#SBATCH --gres=gpu:a5000:1 

START_TIME=$(date +"%Y-%m-%d %H:%M:%S")
SECONDS=0  # start timer

CMD="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python ppo.py --config purejaxrl.py --envs hopper ant humanoid humanoidstandup halfcheetah fast inverted_pendulum inverted_double_pendulum pusher reacher swimmer walker2d --num-seeds 3 --run-suffix purejaxrl"
echo $CMD
eval $CMD

# CMD="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python sv_ppo.py --config every_update.py --envs hopper ant humanoid humanoidstandup halfcheetah fast inverted_pendulum inverted_double_pendulum pusher reacher swimmer walker2d --num-seeds 3"
# echo $CMD
# eval $CMD

END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
DURATION=$SECONDS
echo "Total runtime: $(($DURATION / 3600))h $((($DURATION % 3600) / 60))m $(($DURATION % 60))s"
echo "Job finished at: $END_TIME"


# CMD="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python ppo.py --config large_batch.py --envs hopper ant humanoid humanoidstandup halfcheetah fast inverted_pendulum inverted_double_pendulum pusher reacher swimmer walker2d --num-seeds 3"
# echo $CMD
# eval $CMD

# CMD="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python sv_ppo.py --config large_batch.py --envs hopper ant humanoid humanoidstandup halfcheetah fast inverted_pendulum inverted_double_pendulum pusher reacher swimmer walker2d --num-seeds 3"
# echo $CMD
# eval $CMD

# CMD="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python sv_ppo.py --config dpi.py --envs hopper ant humanoid humanoidstandup halfcheetah fast inverted_pendulum inverted_double_pendulum pusher reacher swimmer walker2d --num-seeds 3"
# echo $CMD
# eval $CMD

