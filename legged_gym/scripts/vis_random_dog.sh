#!/bin/bash
CACHE=$1
### random_dog; morph_dog
python -B play.py --task=random_dog --num_envs=10 --s_flag=1 \
--algo=MorAL \
--priv_info \
--output_name=morph_dog/MorAL/"${CACHE}" \
--checkpoint_model=last.pt \
--resume \
--resume_name=morph_dog/MorAL/"${CACHE}" \





