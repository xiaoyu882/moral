#!/bin/bash
GPUS=$1
SEED=$2
CACHE=$3
RESUMENAME=$4

array=( $@ )
len=${#array[@]}
EXTRA_ARGS=${array[@]:4:$len}
EXTRA_ARGS_SLUG=${EXTRA_ARGS// /_}

echo extra "${EXTRA_ARGS}"
### random_dog; morph_dog
CUDA_VISIBLE_DEVICES=${GPUS} \
python -B train.py --task=morph_dog  --num_envs=4096 --headless --seed=${SEED} \
--s_flag=1 \
--algo=MorAL \
--priv_info \
--output_name=morph_dog/MorAL/"${CACHE}" \
--checkpoint_model=last.pt \
--resume \
--resume_name=morph_dog/MorAL/"${RESUMENAME}" \
${EXTRA_ARGS}
