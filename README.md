# Isaac Gym Environments for Legged Robots #
This repository provides the environment used to train morph_dog to walk on rough terrain using NVIDIA's Isaac Gym.
It includes all components needed for sim-to-real transfer: actuator network, friction & mass randomization, noisy observations and random pushes during training.  


### Installation ###
1. Create a new python virtual env with python 3.8 (3.8.20 recommended)
   - `conda create -n rlgpu python=3.8.20`
2. Install pytorch 1.10 with cuda-11.3:
   - `pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 torchaudio==0.10.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html`
3. Install Isaac Gym
   - Download and install Isaac Gym
      - `cd isaacgym/python && pip install -e .`
   - Try running an example 
      - `cd examples && python 1080_balls_of_solitude.py`
4. Install legged_gym
   -  `cd ../..`
   -  `pip install -e .`
   -  `pip install -r requirement-gpu.txt`

### Usage ###
1. Genarate 4096 random simplified quadruped robot template :   
    -  `cd resources/robots/morph_dog` 
    -  `python -B urdf_generator.py`

2. Train the pie policy:
   -  `legged_gym/scripts/train.sh 0 0 MorAL`

3. Finetune with the actuator_net:  
   -  `legged_gym/scripts/resume.sh 0 0 MorAL Resume_MorAL`

4. Play a trained policy of morph_dog:  
   -  `legged_gym/scripts/vis.sh MorAL`

5. Play a trained policy of random_dog:  
   -  `legged_gym/scripts/vis_random_dog.sh Resume_MorAL`



