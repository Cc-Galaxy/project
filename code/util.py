import os

os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import copy
import importlib
import math
import numpy as np
import random
from scipy.linalg import fractional_matrix_power
import shutil
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from typing import List

# 严格确保结果可复现性（牺牲性能）
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

min_value = 1e-5

# 计算两个点之间的欧几里得距离
def dis_p2p(point1, point2):
    dis = math.sqrt(math.pow((point2[0] - point1[0]), 2) + math.pow((point2[1] - point1[1]), 2))
    return dis

# 计算两个二维向量的点积
def vector_dot_product(vector1, vector2):
    result = vector1[0] * vector2[0] + vector1[1] * vector2[1]
    return result

# 计算向量的长度
def vector_length_counter(vector):
    length = math.sqrt(math.pow(vector[0], 2) + math.pow(vector[1], 2))
    return length

# 计算向量1在向量2上的投影
def vector1_project2_vector2(vector1, vector2):
    u = vector_dot_product(vector1, vector2) / (vector_length_counter(vector2)) ** 2
    target_vector = (vector2[0] * u, vector2[1] * u)
    return target_vector

# 全局字典初始化，用于在不同模块间共享配置信息。
def global_dict_init():
    global _global_dict
    _global_dict = {}

# 设置全局字典的键值对key-value
def set_global_dict_value(key, value):
    _global_dict[key] = value

# 获取键对应的值value
def get_global_dict_value(key):
    return _global_dict[key]

# 这个函数用于固定随机种子，确保实验的可重复性
def fix_random_seed(seed):
    random.seed(seed)       # 设置随机种子
    np.random.seed(seed)    # 设置numpy随机种子
    torch.manual_seed(seed) # 设置torch随机种子


# 神经网络初始化,初始化权重，初始化偏置，支持设置增益参数
def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module

# 这个工具文件主要提供了：
# 基础几何计算功能
# 全局变量管理
# 随机性控制
# 神经网络初始化
# 实验可重复性保证