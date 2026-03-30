

import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from multiprocessing import Process, Value

class Logger:
    def __init__(self, dt):
        self.state_log = defaultdict(list)
        self.rew_log = defaultdict(list)
        self.dt = dt
        self.num_episodes = 0
        self.plot_process = None

        self.benchmark_gazebo_pos = False
        self.benchmark_gazebo_obs = False

    def log_state(self, key, value):
        self.state_log[key].append(value)

    def log_states(self, dict):
        for key, value in dict.items():
            self.log_state(key, value)

    def log_gazebo_pos_states(self, gazebo_pos, joint_index):
        self.benchmark_gazebo_pos = True
        self.gazebo_pos = gazebo_pos[:, joint_index]

    def log_gazebo_obs_states(self, gazebo_obs, obs_index):
        self.benchmark_gazebo_obs = True
        self.gazebo_obs_idx = obs_index
        self.gazebo_obs = gazebo_obs[:, obs_index]

    def log_rewards(self, dict, num_episodes):
        for key, value in dict.items():
            if 'rew' in key:
                self.rew_log[key].append(value.item() * num_episodes)
        self.num_episodes += num_episodes

    def reset(self):
        self.state_log.clear()
        self.rew_log.clear()

    def plot_states(self):
        self.plot_process = Process(target=self._plot)
        self.plot_process.start()

    def _plot(self):
        nb_rows = 4
        nb_cols = 3
        fig, axs = plt.subplots(nb_rows, nb_cols)
        for key, value in self.state_log.items():
            time = np.linspace(0, len(value)*self.dt, len(value))
            break
        log= self.state_log


        # plot Base vel x
        a = axs[0, 0]
        if log["base_vel_x"]: a.plot( log["base_vel_x"], label='base_vel_x')
        # if log["base_vel_x"]: a.plot(time, log["base_vel_x"], label='real_vel_x')
        if log["command_x"]: a.plot( log["command_x"], label='commanded error')

        # import pandas as pd
        # dataframe = pd.DataFrame({'step': time, 'vel_error': log["base_vel_x"]})
        # dataframe.to_csv("Polt/vel_error/est.csv", index=False, sep=',')


        import pandas as pd
        command_x = pd.DataFrame({'step': time, 'vel_error': log["base_vel_x"]})
        command_y = pd.DataFrame({'step': time, 'vel_error': log["base_vel_y"]})
        command_yaw = pd.DataFrame({'step': time, 'vel_error': log["base_vel_z"]})

        # name_1 = "morph"
        # command_x.to_csv("Polt/tracking_error/" + name_1+ "_x.csv", index=False, sep=',')
        # command_y.to_csv("Polt/tracking_error/" + name_1+"_y.csv", index=False, sep=',')
        # command_yaw.to_csv("Polt/tracking_error/" + name_1 + "_yaw.csv", index=False, sep=',')

        if self.benchmark_gazebo_obs and self.gazebo_obs_idx == 0:
            a.plot(np.linspace(0.3, 6.3, self.gazebo_obs.shape[0]), self.gazebo_obs, label='gazebo')
        a.set(xlabel='time [s]', ylabel='base lin vel [m/s]')
        a.legend()


        # plot Base vel y
        a = axs[0, 1]

        if log["base_vel_y"]: a.plot( log["base_vel_y"], label='base_vel_y')
        if log["command_y"]: a.plot( log["command_y"], label='commanded error')

        a.set(xlabel='time [s]', ylabel='base lin vel [m/s]')
        a.legend()

        # plot Base vel z
        a = axs[0, 2]
        if log["base_vel_z"]: a.plot(log["base_vel_z"], label='base_vel_z')
        if log["command_yaw"]: a.plot( log["command_yaw"], label='commanded error')


        a.set(xlabel='time [s]', ylabel='base lin vel [m/s]')
        a.legend()

        # plot base mass
        a = axs[1, 0]
        if log["pre_base_mass"]: a.plot(time, log["pre_base_mass"], label='pre_base_mass')
        if log["real_base_mass"]: a.plot(time, log["real_base_mass"], label='real_base_mass')
        a.set(xlabel='time [s]', ylabel='base mass')
        a.legend()

        # plot hip mass
        a = axs[1, 1]
        if log["pre_hip_mass"]: a.plot(time, log["pre_hip_mass"], label='pre_hip_mass')
        if log["real_hip_mass"]: a.plot(time, log["real_hip_mass"], label='real_hip_mass')
        a.set(xlabel='time [s]', ylabel='hip mass')
        a.legend()

        # plot thigh mass
        a = axs[1, 2]
        if log["pre_thigh_mass"]: a.plot(time, log["pre_thigh_mass"], label='pre_thigh_mass')
        if log["real_thigh_mass"]: a.plot(time, log["real_thigh_mass"], label='real_thigh_mass')
        a.set(xlabel='time [s]', ylabel='thigh mass')
        a.legend()

        # plot calf mass
        a = axs[2, 0]
        if log["pre_calf_mass"]: a.plot(time, log["pre_calf_mass"], label='pre_calf_mass')
        if log["real_calf_mass"]: a.plot(time, log["real_calf_mass"], label='real_calf_mass')
        a.set(xlabel='time [s]', ylabel='calf mass')
        a.legend()

        # plot thigh size
        a = axs[2, 1]
        if log["pre_thigh_size"]: a.plot(time, log["pre_thigh_size"], label='pre_thigh_size')
        if log["real_thigh_size"]: a.plot(time, log["real_thigh_size"], label='real_thigh_size')
        a.set(xlabel='time [s]', ylabel='thigh size')
        a.legend()

        # plot calf size
        a = axs[2, 2]
        if log["pre_calf_size"]: a.plot(time, log["pre_calf_size"], label='pre_calf_size')
        if log["real_calf_size"]: a.plot(time, log["real_calf_size"], label='real_calf_size')
        a.set(xlabel='time [s]', ylabel='calf size')
        a.legend()

        # plot Base vel x
        a = axs[3, 0]
        if log["mass_loss"]: a.plot(time, log["mass_loss"], label='mass_loss')
        a.set(xlabel='time [s]', ylabel='mass loss')
        a.legend()

        # plot Base vel loss
        a = axs[3, 1]
        if log["size_loss"]: a.plot(time, log["size_loss"], label='size_loss')
        a.set(xlabel='time [s]', ylabel='size loss')
        a.legend()

        # plot Base vel loss
        a = axs[3, 2]
        if log["vel_loss"]: a.plot(time, log["vel_loss"], label='vel_loss')
        a.set(xlabel='time [s]', ylabel='vel loss')
        a.legend()
        plt.show()

    def _plot_base(self):
        nb_rows = 3
        nb_cols = 3
        fig, axs = plt.subplots(nb_rows, nb_cols)
        for key, value in self.state_log.items():
            time = np.linspace(0, len(value) * self.dt, len(value))
            break
        log = self.state_log
        # plot joint targets and measured positions
        a = axs[1, 0]
        if log["dof_pos"]: a.plot(time, log["dof_pos"], label='measured')
        # if log["dof_pos_target"]: a.plot(time, log["dof_pos_target"], label='target')
        if self.benchmark_gazebo_pos:
            a.plot(np.linspace(0., 6, self.gazebo_pos.shape[0]), self.gazebo_pos, label='gazebo')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='DOF Position')
        a.legend()
        # plot joint velocity
        a = axs[1, 1]
        if log["dof_vel"]: a.plot(time, log["dof_vel"], label='measured')
        if log["dof_vel_target"]: a.plot(time, log["dof_vel_target"], label='target')
        a.set(xlabel='time [s]', ylabel='Velocity [rad/s]', title='Joint Velocity')
        a.legend()
        # plot Base vel x
        a = axs[0, 0]

        if log["pre_vel_x"]: a.plot(time, log["pre_vel_x"], label='pre_vel_x')
        if log["base_vel_x"]: a.plot(time, log["base_vel_x"], label='measured')
        if log["command_x"]: a.plot(time, log["command_x"], label='commanded')

        if self.benchmark_gazebo_obs and self.gazebo_obs_idx == 0:
            a.plot(np.linspace(0.3, 6.3, self.gazebo_obs.shape[0]), self.gazebo_obs, label='gazebo')
        a.set(xlabel='time [s]', ylabel='Base lin vel [m/s]', title='Base velocity x')
        a.legend()
        # plot Base vel y
        a = axs[0, 1]
        if log["base_vel_y"]: a.plot(time, log["base_vel_y"], label='measured')
        if log["command_y"]: a.plot(time, log["command_y"], label='commanded')
        if self.benchmark_gazebo_obs and self.gazebo_obs_idx == 1:
            a.plot(np.linspace(0., 5.8, self.gazebo_obs.shape[0]), self.gazebo_obs, label='gazebo')
        a.set(xlabel='time [s]', ylabel='Base lin vel [m/s]', title='Base velocity y')
        a.legend()
        # plot Base vel yaw
        a = axs[0, 2]
        if log["base_vel_yaw"]: a.plot(time, log["base_vel_yaw"], label='measured')
        if log["command_yaw"]: a.plot(time, log["command_yaw"], label='commanded')
        a.set(xlabel='time [s]', ylabel='Base ang vel [rad/s]', title='Base velocity yaw')
        a.legend()
        # plot Base vel z
        a = axs[1, 2]
        if log["base_vel_z"]: a.plot(time, log["base_vel_z"], label='measured')
        a.set(xlabel='time [s]', ylabel='Base lin vel [m/s]', title='Base velocity z')
        a.legend()
        # plot contact forces
        a = axs[2, 0]
        if log["contact_forces_z"]:
            forces = np.array(log["contact_forces_z"])
            for i in range(forces.shape[1]):
                a.plot(time, forces[:, i], label=f'force {i}')
        a.set(xlabel='time [s]', ylabel='Forces z [N]', title='Vertical Contact forces')
        a.legend()
        # plot torque/vel curves
        a = axs[2, 1]
        if log["dof_vel"] != [] and log["dof_torque"] != []: a.plot(log["dof_vel"], log["dof_torque"], 'x',
                                                                    label='measured')
        a.set(xlabel='Joint vel [rad/s]', ylabel='Joint Torque [Nm]', title='Torque/velocity curves')
        a.legend()
        # plot torques
        a = axs[2, 2]
        if log["dof_torque"] != []: a.plot(time, log["dof_torque"], label='measured')
        a.set(xlabel='time [s]', ylabel='Joint Torque [Nm]', title='Torque')
        a.legend()
        plt.show()
    def print_rewards(self):
        print("Average rewards per second:")
        for key, values in self.rew_log.items():
            mean = np.sum(np.array(values)) / self.num_episodes
            print(f" - {key}: {mean}")
        print(f"Total number of episodes: {self.num_episodes}")
    
    def __del__(self):
        if self.plot_process is not None:
            self.plot_process.kill()