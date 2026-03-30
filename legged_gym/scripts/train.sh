#!/bin/bash
GPUS=$1
SEED=$2
CACHE=$3

array=( $@ )
len=${#array[@]}
EXTRA_ARGS=${array[@]:3:$len}
EXTRA_ARGS_SLUG=${EXTRA_ARGS// /_}

echo extra "${EXTRA_ARGS}"
### random_dog; morph_dog
CUDA_VISIBLE_DEVICES=${GPUS} \
python -B train.py --task=morph_dog  --num_envs=2 --headless --seed=${SEED} \
--algo=MorAL \
--priv_info \
--output_name=morph_dog/MorAL/"${CACHE}" \
${EXTRA_ARGS}
