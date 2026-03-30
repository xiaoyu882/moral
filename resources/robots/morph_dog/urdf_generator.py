import time
import random
import numpy as np
from urdfpy import URDF
import pybullet as p
import pybullet_data
from termcolor import cprint
import os
gravity = (0, 0, -9.8)
time_step_length = 1. / 500
camera_image_size = (480, 320)
real_time_simulation = False



class Agent:
    def __init__(self, urdf_path):
        self.urdf_path = urdf_path
        self.robot = URDF.load(urdf_path)
        # self.joints = [joint for joint in self.robot.joints]
        # self.links = [link for link in self.robot.links]

    def mod_trunk(self, box_size, mass):
        # modify hip pose accordingly
        # for i, sign in [[0, [1, -1, 0]], [4, [1, 1, 0]], [8, [-1, -1, 0]], [12, [-1, 1, 0]]]:
        #     self.robot.joints[i].origin[:3, 3] += (box_size - self.robot.links[0].visuals[0].geometry.box.size) * np.array(sign)/2
        hip_indices_sign = []
        for idx, joint in enumerate(self.robot.joints):
            if joint.name in ["FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint"]:
                if joint.name.split("_")[0] == "FR":
                    hip_indices_sign.append([idx, [1, -1, 0]])
                if joint.name.split("_")[0] == "FL":
                    hip_indices_sign.append([idx, [1, 1, 0]])
                if joint.name.split("_")[0] == "RR":
                    hip_indices_sign.append([idx, [-1, -1, 0]])
                if joint.name.split("_")[0] == "RL":
                    hip_indices_sign.append([idx, [-1, 1, 0]])


        trunk_idx = 0
        for jdx, link in enumerate(self.robot.links):
            if link.name in ["base"]:
                self.robot.links[jdx].inertial.mass = 0
            if link.name in ["trunk"]:
                trunk_idx = jdx
                self.robot.links[jdx].visuals[0].geometry.box.size = box_size
                self.robot.links[jdx].collisions[0].geometry.box.size = box_size
                self.robot.links[jdx].inertial.mass = mass
        for hip_idx, sign in hip_indices_sign:
            self.robot.joints[hip_idx].origin[:3, 3] += (box_size - self.robot.links[trunk_idx].visuals[
                0].geometry.box.size) * np.array(sign) / 2

    def mod_leg(self, box_size, mass, leg_type="thigh"):
        assert (leg_type in ["thigh", "calf"])
        leg_indices = []
        if leg_type == "thigh":
            for link_idx, link in enumerate(self.robot.links):
                if link.name.split("_")[-1] == "thigh":
                    leg_indices.append(link_idx)
        elif leg_type == "calf":
            for link_idx, link in enumerate(self.robot.links):
                if link.name.split("_")[-1] == "calf":
                    leg_indices.append(link_idx)
        for i in leg_indices:
            self.robot.joints[i].origin[:3, 3] += np.array(
                [0, 0, -(box_size[0] - self.robot.links[i].visuals[0].geometry.box.size[0])])
            self.robot.links[i].visuals[0].origin[:3, 3] += np.array(
                [0, 0, -(box_size[0] - self.robot.links[i].visuals[0].geometry.box.size[0]) / 2])
            self.robot.links[i].collisions[0].origin[:3, 3] += np.array(
                [0, 0, -(box_size[0] - self.robot.links[i].visuals[0].geometry.box.size[0]) / 2])

            self.robot.links[i].visuals[0].geometry.box.size = box_size
            self.robot.links[i].collisions[0].geometry.box.size = box_size
            self.robot.links[i].inertial.mass = mass



    def mod_foot(self, box_size, mass, leg_type="thigh"):
        assert (leg_type in ["thigh", "calf"])
        leg_indices = []
        if leg_type == "thigh":
            for link_idx, link in enumerate(self.robot.links):
                if link.name.split("_")[-1] == "thigh":
                    leg_indices.append(link_idx)
        elif leg_type == "calf":
            for link_idx, link in enumerate(self.robot.links):
                if link.name.split("_")[-1] == "calf":
                    leg_indices.append(link_idx)
        for i in leg_indices:
            # self.robot.joints[i].origin[:3, 3] += np.array(
            #     [0, 0, -(box_size[0] - self.robot.links[i].visuals[0].geometry.box.size[0])])
            # self.robot.links[i].visuals[0].origin[:3, 3] += np.array(
            #     [0, 0, -(box_size[0] - self.robot.links[i].visuals[0].geometry.box.size[0]) / 2])
            # self.robot.links[i].collisions[0].origin[:3, 3] += np.array(
            #     [0, 0, -(box_size[0] - self.robot.links[i].visuals[0].geometry.box.size[0]) / 2])
            self.robot.links[i].visuals[0].geometry.box.size = box_size
            self.robot.links[i].collisions[0].geometry.box.size = box_size
            self.robot.links[i].inertial.mass = mass
    def save(self, save_path):
        self.robot.save(save_path)

    def get_link_names(self):
        links = []
        for link in self.robot.links:
            links.append(link.name)
        return links

    def get_joint_names(self):
        joints = []
        for joint in self.robot.joints:
            joints.append(joint.name)
        return joints

    def change_name(self, ref_name, new_name=None):
        if new_name is None:
            new_name = ref_name
        else:
            assert (isinstance(new_name, str))
            for i, link in enumerate(self.robot.links):
                if link.name == ref_name:
                    self.robot.links[i].name = new_name
            for i, joint in enumerate(self.robot.joints):
                if joint.name == ref_name:
                    self.robot.joint[i].name = new_name

    def show(self, base_pose=[0, 0, 0.6, 0, 0, 0, 1]):
        urdfFlags = p.URDF_USE_SELF_COLLISION
        quadruped = p.loadURDF(self.urdf_path, base_pose[0:3], base_pose[3:7], flags=urdfFlags, useFixedBase=0)


    def to_vector(self):
        return (self.robot.links[0].collisions[0].geometry.box.size,
                self.robot.links[0].inertial.mass,
                self.robot.links[2].collisions[0].geometry.box.size,
                self.robot.links[0].inertial.mass,
                self.robot.links[3].collisions[0].geometry.box.size,
                self.robot.links[0].inertial.mass)

from xml.etree.ElementTree import ElementTree, Element


class Agent_xml:
    def __init__(self, urdf_path):
        self.urdf_path = urdf_path
        self.robot = URDF.load(urdf_path)

def read_xml(in_path):
    '''''读取并解析xml文件
       in_path: xml路径
       return: ElementTree'''
    tree = ElementTree()
    tree.parse(in_path)
    return tree

def write_xml(tree, out_path):
    '''''将xml文件写出
       tree: xml树
       out_path: 写出路径'''
    tree.write(out_path, encoding="utf-8", xml_declaration=True)

def find_nodes(tree, path):
    '''''查找某个路径匹配的所有节点
       tree: xml树
       path: 节点路径'''
    return tree.findall(path)
def if_match(node, kv_map):
    '''''判断某个节点是否包含所有传入参数属性
       node: 节点
       kv_map: 属性及属性值组成的map'''
    for key in kv_map:
        if node.get(key) != kv_map.get(key):
            return False
    return True
def get_node_by_keyvalue(nodelist, kv_map):
    '''''根据属性及属性值定位符合的节点，返回节点
       nodelist: 节点列表
       kv_map: 匹配属性及属性值map'''
    result_nodes = []
    for node in nodelist:
        if if_match(node, kv_map):
            result_nodes.append(node)
    return result_nodes
def change_node_properties(nodelist, kv_map, is_delete=False):
    '''修改/增加 /删除 节点的属性及属性值
       nodelist: 节点列表
       kv_map:属性及属性值map'''
    for node in nodelist:
        for key in kv_map:
            if is_delete:
                if key in node.attrib:
                    del node.attrib[key]
            else:
                node.set(key, kv_map.get(key))

def main(args=None):
    physicsClient = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())  # optionally
    planeId = p.loadURDF("plane.urdf")
    p.setGravity(0, 0, -9.8)
    p.setTimeStep(1. / 500)
    # p.setDefaultContactERP(0)
    # urdfFlags = p.URDF_USE_SELF_COLLISION+p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS

    cprint('General Policy', 'blue', attrs=['bold'])
    asset_files = os.listdir('urdf')
    print('asset_file', asset_files)
    print('path', asset_files[0])

    Agent_name = []
    for i in range(len(asset_files)):
        morph_dog1 = Agent("urdf/{}".format(asset_files[i]))
        # morph_dog1.show([1.5, i, 0.6, 0, 0, 0, 1])

        Agent_name.append(morph_dog1)
    # robot_asset = self.asset_list[0]

    # morph_dog = Agent("urdf/mini_cheetah.urdf")


    # morph_dog.show()
    # print('************************************')
    # cprint(f"body_names: {Agent_name}", 'green', attrs=['bold'])
    # print('************************************')


    trunk_size_max = np.array([0.650, 0.30, 0.19])
    trunk_size_min = np.array([0.3762, 0.0935, 0.114])
    trunk_mass_max = 25.0
    trunk_mass_min = 5.0

    thigh_size_max = np.array([0.35, 0.038, 0.043])
    thigh_mass_max = 4.0
    thigh_size_min = np.array([0.213, 0.0245, 0.034])
    thigh_mass_min = 0.60

    calf_size_max = np.array([0.35, 0.020, 0.016])
    calf_mass_max = 0.86
    calf_size_min = np.array([0.213, 0.016, 0.016])
    calf_mass_min = 0.10


    urdf_nums = 4097
    for i in range(1, urdf_nums):
        j = np.random.randint(0,len(asset_files))
        morph_dog  = Agent_name[j]


        trunk_size = np.round(np.random.uniform(trunk_size_min, trunk_size_max), 4)
        trunk_mass = np.round(np.random.uniform(trunk_mass_min, trunk_mass_max), 4)
        morph_dog.mod_trunk(trunk_size, trunk_mass)

        thigh_size = np.round(np.random.uniform(thigh_size_min, thigh_size_max), 4)
        thigh_mass = np.round(np.random.uniform(thigh_mass_min, thigh_mass_max), 4)
        morph_dog.mod_leg(thigh_size, thigh_mass, leg_type="thigh")

        calf_size = np.round(np.random.uniform(calf_size_min, calf_size_max), 4)
        calf_mass = np.round(np.random.uniform(calf_mass_min, calf_mass_max), 4)
        morph_dog.mod_leg(calf_size, calf_mass, leg_type="calf")

        morph_dog.save("urdf_set/morph_dog_s{}.urdf".format(i))
        # morph_dog = Agent("urdf_set/morph_dog_s{}.urdf".format(i))

        morph_dog_new = read_xml("urdf_set/morph_dog_s{}.urdf".format(i))
        nodes = find_nodes(morph_dog_new, "joint")
        print('nodes', i, trunk_size, trunk_mass, thigh_size, thigh_mass, calf_size, calf_mass)
        #
        result_nodes1 = get_node_by_keyvalue(nodes, {"name": "RL_foot_fixed"})  # 通过属性准确定位子节点
        result_nodes2 = get_node_by_keyvalue(nodes, {"name": "FR_foot_fixed"})  # 通过属性准确定位子节点
        result_nodes3 = get_node_by_keyvalue(nodes, {"name": "FL_foot_fixed"})  # 通过属性准确定位子节点
        result_nodes4 = get_node_by_keyvalue(nodes, {"name": "RR_foot_fixed"})  # 通过属性准确定位子节点

        change_node_properties(result_nodes1, {"dont_collapse": "true"})  # 修改节点属性
        change_node_properties(result_nodes2, {"dont_collapse": "true"})  # 修改节点属性
        change_node_properties(result_nodes3, {"dont_collapse": "true"})  # 修改节点属性
        change_node_properties(result_nodes4, {"dont_collapse": "true"})  # 修改节点属性

        for element in result_nodes1:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)
        for element in result_nodes2:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)

        for element in result_nodes3:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)
        for element in result_nodes4:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)

        link = find_nodes(morph_dog_new, "link")
        base_link = get_node_by_keyvalue(link, {"name": "base"})  # 通过属性准确定位子节点

        # change_node_properties(result_link1, "inertia")  # 修改节点属性
        for element in base_link:  # Element.findall()
            element1 = element.find('inertial')
            element.remove(element1)


        FR_thigh_shoulder_link = get_node_by_keyvalue(link, {"name": "FR_thigh_shoulder"})  # 通过属性准确定位子节点
        for element in FR_thigh_shoulder_link:  # Element.findall()
            element1 = element.find('inertial')
            element.remove(element1)
        FL_thigh_shoulder_link = get_node_by_keyvalue(link, {"name": "FL_thigh_shoulder"})  # 通过属性准确定位子节点
        for element in FL_thigh_shoulder_link:  # Element.findall()
            element1 = element.find('inertial')
            element.remove(element1)
        RR_thigh_shoulder_link = get_node_by_keyvalue(link, {"name": "RR_thigh_shoulder"})  # 通过属性准确定位子节点
        for element in RR_thigh_shoulder_link:  # Element.findall()
            element1 = element.find('inertial')
            element.remove(element1)
        RL_thigh_shoulder_link = get_node_by_keyvalue(link, {"name": "RL_thigh_shoulder"})  # 通过属性准确定位子节点
        for element in RL_thigh_shoulder_link:  # Element.findall()
            element1 = element.find('inertial')
            element.remove(element1)

        floating_base = get_node_by_keyvalue(nodes, {"name": "floating_base"})  # 通过属性准确定位子节点
        for element in floating_base:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)



        FL_hip_fixed = get_node_by_keyvalue(nodes, {"name": "FL_hip_fixed"})  # 通过属性准确定位子节点
        for element in FL_hip_fixed:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)
        RL_hip_fixed = get_node_by_keyvalue(nodes, {"name": "RL_hip_fixed"})  # 通过属性准确定位子节点
        for element in RL_hip_fixed:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)
        FR_hip_fixed = get_node_by_keyvalue(nodes, {"name": "FR_hip_fixed"})  # 通过属性准确定位子节点
        for element in FR_hip_fixed:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)
        RR_hip_fixed = get_node_by_keyvalue(nodes, {"name": "RR_hip_fixed"})  # 通过属性准确定位子节点
        for element in RR_hip_fixed:  # Element.findall()
            element1 = element.find('axis')
            element.remove(element1)

        write_xml(morph_dog_new, "urdf_set/morph_dog_s{}.urdf".format(i))

        # morph_dog.show([1.5, i, 0.6, 0, 0, 0, 1])
        # if i == urdf_nums - 1:
        #     input()






if __name__ == "__main__":
    main()