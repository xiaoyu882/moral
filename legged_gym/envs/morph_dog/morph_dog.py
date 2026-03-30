from time import time
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import nn
# from torch.tensor import Tensor
from typing import Tuple, Dict

from legged_gym.envs import LeggedRobot
from legged_gym import LEGGED_GYM_ROOT_DIR
from .morph_dog_config_baseline import MorphDogBaseCfg
from termcolor import cprint


class MorphDog(LeggedRobot):
    cfg: MorphDogBaseCfg

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):

        self.morphology_const_info_dict = {
            'base_mass': (0, 1),   # base
            'limb_mass': (1, 4),  # hip, thigh, calf
            'base_size': (4, 7),
            'thigh_size': (7, 8),
            'calf_size': (8, 9),
            'stiffness': (9, 10),  # p_gain
            'damping': (10, 11),  # d_gain
            'motor_strength': (11, 23),  # motor strength
            'friction': (23, 24),
        }
        self.mass = 0
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        for i in range(len(self.lag_buffer)):
            self.lag_buffer[i][env_ids, :] = 0

    def _init_buffers(self):
        super()._init_buffers()

    def _compute_poses(self, actions):
        return super()._compute_poses(actions)

    def _compute_torques(self, actions):
        return super()._compute_torques(actions)

    def _process_rigid_body_props(self, props, env_id, robot_type_id):
        # randomize base mass
        self.mass = props[0].mass

        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.added_mass_range
            props[0].mass += np.random.uniform(rng[0], rng[1])
        self._update_morph_priv_buf(env_id=env_id, name='base_mass', value=props[0].mass,
                                        lower=4., upper=30.0)
        # add limb mass into priv info
        limb_mass = [props[1].mass, props[2].mass, props[3].mass]  # take FL's hip, thigh, calf for example

        self._update_morph_priv_buf(env_id=env_id, name='limb_mass', value=limb_mass,
                                    lower=0.1, upper=4.0)


        return props

    def _process_rigid_shape_props(self, props, env_id):
        if self.cfg.domain_rand.randomize_friction:
            friction_range = self.cfg.domain_rand.friction_range
            if env_id == 0:
                # prepare friction randomization
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(
                    friction_range[0], friction_range[1], (num_buckets, 1), device="cpu"
                )
                self.friction_coeffs = friction_buckets[bucket_ids]

            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]


            if self.cfg.env.train_type == "MorAL":
                self._update_morph_priv_buf(env_id=env_id, name='friction', value=props[0].friction,
                                            lower=friction_range[0], upper=friction_range[1])

        return props

    def _process_rigid_body_size_props(self, trunk_size, thigh_size, calf_size, env_id):
        # todo: get the base and limb size and update the buf, hardcode now

        self._update_morph_priv_buf(env_id=env_id, name='base_size', value=trunk_size,
                                    lower=0.09, upper=0.65)
        self._update_morph_priv_buf(env_id=env_id, name='thigh_size', value=thigh_size,
                                    lower=0.20, upper=0.35)
        self._update_morph_priv_buf(env_id=env_id, name='calf_size', value=calf_size,
                                    lower=0.20, upper=0.35)

    def _process_dof_props(self, props, env_id, robot_type_id):
        for i in range(len(props)):
            self.dof_pos_limits[env_id][i, 0] = props["lower"][i].item()
            self.dof_pos_limits[env_id][i, 1] = props["upper"][i].item()
            self.dof_vel_limits[env_id][i] = props["velocity"][i].item()
            self.torque_limits[env_id][i] = props["effort"][i].item()
            # soft limits
            m = (self.dof_pos_limits[env_id][i, 0] + self.dof_pos_limits[env_id][i, 1]) / 2
            r = self.dof_pos_limits[env_id][i, 1] - self.dof_pos_limits[env_id][i, 0]
            self.dof_pos_limits[env_id][i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
            self.dof_pos_limits[env_id][i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit

        if self.cfg.domain_rand.randomize_motor_strength:
            motor_strength = []
            stiffness, damping = {}, {}
            # ! for different PD gains for different mophology
            if self.mass <= 2:
                stiffness = self.cfg.control.stiffness_mini_1
                damping = self.cfg.control.stiffness_mini_1

            elif 2 < self.mass <= 5:
                # print("SMALL")
                stiffness = self.cfg.control.stiffness_mini
                damping = self.cfg.control.damping_mini

            elif 5 < self.mass <= 7:
                # print("MEDIUM")
                stiffness = self.cfg.control.stiffness_m
                damping = self.cfg.control.damping_m

            elif 7 < self.mass <= 15:
                # print("MEDIUM")
                stiffness = self.cfg.control.stiffness_m
                damping = self.cfg.control.damping_m

            elif 15 < self.mass <= 25:
                # print("MEDIUM")
                stiffness = self.cfg.control.stiffness_lm
                damping = self.cfg.control.damping_lm

            elif 25 < self.mass:
                stiffness = self.cfg.control.stiffness_l
                damping = self.cfg.control.damping_l
            random_number = np.random.random()

            for i in range(self.num_dofs):
                name = self.dof_names[i]
                if props["upper"][1] > 9:
                    if env_id % 2 == 0:
                        angle = self.cfg.init_state.default_joint_angles1[name]
                    else:
                        angle = self.cfg.init_state.default_joint_angles2[name]
                else:
                    if env_id % 2 == 0:
                        angle = self.cfg.init_state.default_joint_angles[name]
                    else:
                        angle = self.cfg.init_state.default_joint_angles3[name]


                # for i in range(self.num_dofs):
                #     name = self.dof_names[i]
                #     if props["upper"][1] > 9:
                #         if random_number < 0.5:
                #             angle = self.cfg.init_state.default_joint_angles1[name]
                #         else:
                #             angle = self.cfg.init_state.default_joint_angles2[name]
                #     else:
                #         if random_number < 0.5:
                #             angle = self.cfg.init_state.default_joint_angles[name]
                #         else:
                #             angle = self.cfg.init_state.default_joint_angles3[name]


                self.default_dof_pos[env_id][i] = angle

                found = False
                rand_motor_strength = np.random.uniform(self.cfg.domain_rand.added_motor_strength[0],
                                                        self.cfg.domain_rand.added_motor_strength[1])
                for dof_name in stiffness.keys():

                    if dof_name in name:
                        if self.cfg.control.control_type == "POSE":
                            props['driveMode'][i] = gymapi.DOF_MODE_POS
                            props['stiffness'][i] = stiffness[dof_name] * rand_motor_strength  # self.Kp
                            props['damping'][i] = damping[dof_name] * rand_motor_strength  # self.Kd
                        elif self.cfg.control.control_type == "actuator_net":

                            rand_motor_offset = np.random.uniform(self.cfg.domain_rand.added_Motor_OffsetRange[0],
                                                                  self.cfg.domain_rand.added_Motor_OffsetRange[1])

                            self.motor_offsets[env_id][i] = rand_motor_offset
                            self.motor_strengths[env_id][i] = rand_motor_strength
                        else:
                            self.p_gains[env_id][i] = stiffness[dof_name] * rand_motor_strength
                            self.d_gains[env_id][i] = damping[dof_name] * rand_motor_strength
                        found = True
                if not found:
                    self.p_gains[i] = 0.0
                    self.d_gains[i] = 0.0
                    if self.cfg.control.control_type in ["P", "V"]:
                        print(f"PD gain of joint {name} were not defined, setting them to zero")
                motor_strength.append(rand_motor_strength)


            self._update_morph_priv_buf(env_id=env_id, name='stiffness', value=stiffness['joint'],
                                        lower=20., upper=80.)

            self._update_morph_priv_buf(env_id=env_id, name='damping', value=damping['joint'],
                                        lower=0.5,
                                        upper=2.0)
            self._update_morph_priv_buf(env_id=env_id, name='motor_strength', value=motor_strength,
                                        lower=self.cfg.domain_rand.added_motor_strength[0],
                                        upper=self.cfg.domain_rand.added_motor_strength[1])
        return props

    def _allocate_task_buffer(self, num_envs):
        super()._allocate_task_buffer(num_envs)
        self.num_env_morph_priv_obs = self.cfg.env.num_env_morph_priv_obs
        self.morph_priv_info_buf = torch.zeros((num_envs, self.num_env_morph_priv_obs), device=self.device,
                                               dtype=torch.float)

    def _update_morph_priv_buf(self, env_id, name, value, lower=None, upper=None):
        # normalize to -1, 1
        s, e = self.morphology_const_info_dict[name]
        if type(value) is list:
            value = to_torch(value, dtype=torch.float, device=self.device)
        if type(lower) is list or type(upper) is list:
            lower = to_torch(lower, dtype=torch.float, device=self.device)
            upper = to_torch(upper, dtype=torch.float, device=self.device)
        if lower is not None and upper is not None:
            value = ( value -  lower) / (upper - lower)
        self.morph_priv_info_buf[env_id, s:e] = value

