from util import *
# 这个环境实现了一个复杂的空地协同系统，其中：
# UGV（地面车辆）负责在道路上移动
# UAV（无人机）负责数据收集
# 系统需要考虑：
# 能量消耗
# 碰撞检测
# 数据收集效率
# 状态转换
# 路径规划
# 定义了整个空地协同众包场景。状态 (State): 论文中定义的状态包含了停靠点信息、UGV/UAV位置、传感器数据量等。这些信息在 Env 类中被维护。
# 代表一个无人车，
class UGV:
    def __init__(self, ugv_id):
        # 从全局字典中获取方法配置，这使得在环境代码中可以访问到方法超参数
        self.method_conf = get_global_dict_value('method_conf')
        self.ugv_id = ugv_id   # 无人车的id
        # 如果 ugv_trace_type 配置为 roads_net，还会记录 UGV 在路网上的位置信息 (final_road_pos) 和经过的路网节点 (passed_road_node_id_list)。
        if self.method_conf['ugv_trace_type'] == 'roads_net':  # 如果使用道路网络作为轨迹类型
            self.final_road_pos = None  # 在路网上的最终位置（包含在哪条路、进度多少） 一个episode结束后，记录最终经过的所有路网节点ID
            self.final_passed_road_node_id_list = None  # 最终通过的道路节点id列表
            self.passed_road_node_id_list = None  # 在移动过程中，当前已经通过的道路节点id列表
        self.cur_stop_id = None  # 当前停靠点id，这是基于停靠点网络（stops_net）的主要位置标识
        self.cur_loc_poi_value_array = None   # UGV对其周围可触及PoI数据量的本地观察值。当UGV访问新区域时，此数组会用全局真实值更新
        self.obs_X_B_u = None  # UGV的观测矩阵，这是给GCN网络的主要输入，包含了所有停靠点的特征（坐标、数据量等）
        self.episode_log_info_dict = {}  # 用于记录该UGV在一个episode中所有时间步的历史数据

    def add_log_info(self):  
        #  如果轨迹类型是路网，则记录路网相关的位置信息，添加日志信息
        if self.method_conf['ugv_trace_type'] == 'roads_net':  
            self.episode_log_info_dict['final_road_pos'].append(copy.deepcopy(self.final_road_pos))  # 最终道路位置
            self.episode_log_info_dict['final_passed_road_node_id_list'].append(
                copy.deepcopy(self.final_passed_road_node_id_list))  # 最终通过的道路节点id列表
        self.episode_log_info_dict['cur_stop_id_list'].append(copy.deepcopy(self.cur_stop_id))   # 记录每个时间步所在的停靠点ID

# UAV 类: 代表一个无人机。
# 存储 UAV 的状态，如最终位置 (final_pos)、剩余能量 (final_energy)、能量消耗 (final_energy_consumption)、碰撞次数 (final_hit)、是否飞出 UGV 控制范围 (final_out_of_ugv)、
# 采集的数据量 (final_data_collection)、访问 PoI 的次数 (final_poi_visit_time)、有效数据采集时间 (final_collect_data_time) 和飞行时间 (final_fly_time)。
class UAV:
    def __init__(self, uav_id):
        self.uav_id = uav_id   # 无人机id
        self.final_pos = None  # 最终坐标位置
        self.final_energy = None  # 剩余能量
        self.final_energy_consumption = None  # 一个episode中累计消耗的能量
        self.final_hit = None  # 在一个episode中累计的碰撞次数
        self.final_out_of_ugv = None  # 是否超出ugv范围
        self.final_data_collection = None  # 对每个PoI累计采集的数据量（一个数组）
        self.final_poi_visit_time = None  # 访问 PoI 的次数
        self.final_collect_data_time = None  # 有效数据收集时间
        self.final_fly_time = None  # 最终飞行时间
        self.episode_log_info_dict = {}  # 记录该UAV在一个episode中的历史数据

    def add_log_info(self):  # 添加日志信息
        # 将当前时间步的所有状态值追加到日志字典的列表中
        self.episode_log_info_dict['final_pos'].append(copy.deepcopy(self.final_pos))    # 最终位置
        self.episode_log_info_dict['final_energy'].append(self.final_energy)    # 最终剩余能量
        self.episode_log_info_dict['final_energy_consumption'].append(self.final_energy_consumption)    # 最终能量消耗
        self.episode_log_info_dict['final_hit'].append(self.final_hit)    # 是否发生碰撞，碰撞次数
        self.episode_log_info_dict['final_out_of_ugv'].append(self.final_out_of_ugv)    # 是否超出ugv范围
        self.episode_log_info_dict['final_data_collection'].append(copy.deepcopy(self.final_data_collection))    # 最终数据收集量
        self.episode_log_info_dict['final_poi_visit_time'].append(copy.deepcopy(self.final_poi_visit_time))    # 访问 PoI 的次数
        self.episode_log_info_dict['final_collect_data_time'].append(self.final_collect_data_time)    # 最终有效数据收集时间
        self.episode_log_info_dict['final_fly_time'].append(self.final_fly_time)    # 最终飞行时间

# UGV_UAVs_Group 类: 代表一个 UGV 及其搭载的多个 UAV 组成的群组。
# 包含一个 UGV 对象和多个 UAV 对象列表。
# 管理群组的状态，如上一个状态 (last_status：0-初始化, 1-运送, 2-等待UAV返回, 3-召回UAV) 和该状态的持续时间 (last_status_length)。
class UGV_UAVs_Group:
    def __init__(self, ugv_uavs_group_id):
        # 加载配置
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')

        self.ugv_uavs_group_id = ugv_uavs_group_id  # 无人车-无人机组id
        self.ugv = UGV(self.ugv_uavs_group_id)   # 创建地面车辆
        self.uav_list = [UAV(uav_id) for uav_id in range(self.env_conf['uav_num_each_group'])]  # 创建无人机列表
        # status:
        # Init: 0
        # Deliver: 1
        # Wait: 2
        # Call: 3
        self.last_status = None  # 上一个状态
        self.last_status_length = None  # 上一个状态的持续时间
        self.next_status = None  # 下一个状态

        self.wait_step_num = self.env_conf['wait_step_num']  # 等待步数
        self.call_step_num = self.env_conf['call_step_num']  # 召回步数
        self.episode_log_info_dict = {}  # 记录每个episode的日志信息

    def add_log_info(self):
        self.episode_log_info_dict['status'].append(self.last_status)  # 添加状态日志

# Env 类: 核心的环境类，管理整个仿真世界，实现整个环境的逻辑。主要功能包括：初始化环境配置和数据结构，实现UGV和UAV的运动逻辑，处理数据收集，管理状态转换，计算奖励和惩罚
class Env:
    #初始化
    def __init__(self):
        # load confs 加载数据集配置 (dataset_conf)、环境配置 (env_conf)、方法配置 (method_conf) 和日志配置 (log_conf)。
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        # gen ugv_uavs_groups 生成 UGV_UAVs_Group 列表，每个 UGV_UAVs_Group 包含一个 UGV 对象和多个 UAV 对象。
        self.UGV_UAVs_Group_list = [
            UGV_UAVs_Group(ugv_uavs_group_id) for ugv_uavs_group_id in range(self.env_conf['UGV_UAVs_Group_num'])]

       # 3. 加载预处理的地图和网络数据（从.npy文件）
        # PoI（兴趣点）的坐标字典 {poi_id: (x, y)}，存储了每个POI的ID到其坐标(x,y)的映射
        self.poi2coordxy_dict = \
            np.load(os.path.join(self.dataset_conf['dataset_path'], 'poi2coordxy_dict.npy'), allow_pickle=True)[()] # np.load() 用于加载.npy格式的NumPy数组文件，allow_pickle=True 允许加载包含Python对象的数组，[()] 将数组转换为字典格式
        self.poi_num = len(self.poi2coordxy_dict.keys())  # PoI总数，通过获取字典的键（POI ID）的数量来确定
        # PoI的坐标和初始数据量字典 {poi_id: {'coordxy': (x,y), 'value': float}}   
        # 文件名包含了POI值的最小值和最大值，这个字典存储了每个POI的ID到其坐标和值的映射
        self.poi2coordxy_value_dict = \
            np.load(os.path.join(self.dataset_conf['dataset_path'], 'poi2coordxy_value_dict_' + str(
                self.env_conf['poi_value_min']) + '_' + str(
                self.env_conf['poi_value_max']) + '.npy'), allow_pickle=True)[()]
        # 创建一个二维numpy数组来存储所有POI的坐标，方便计算,形状为[POI数量, 2]
        self.poi_coordxy_array = np.zeros([self.poi_num, 2], dtype=np.float32)
        # 遍历每个POI，将每个POI的坐标从字典中提取出来,分别存储x坐标和y坐标到数组中
        for poi_id in range(self.poi_num):
            self.poi_coordxy_array[poi_id][0] = self.poi2coordxy_value_dict[poi_id]['coordxy'][0]
            self.poi_coordxy_array[poi_id][1] = self.poi2coordxy_value_dict[poi_id]['coordxy'][1]   
        self.poi_init_value_array = np.zeros(self.poi_num, dtype=np.float32)
        # 遍历每个POI，将每个POI的初始数据量从字典中提取出来,存储到数组中
        for poi_id in range(self.poi_num):
            self.poi_init_value_array[poi_id] = self.poi2coordxy_value_dict[poi_id]['value']
        # PoI到其覆盖的UAV栅格单元的映射 {poi_id: set(cell_id)},文件名包含了UAV网格大小和感知范围参数,这个字典存储了每个POI属于哪个网格单元的信息,用于UAV的感知和导航
        self.poi2cell_dict = np.load(os.path.join(self.dataset_conf['dataset_path'],
                                                  'poi2cell_dict_' + str(
                                                      self.env_conf['uav_cellset_grid_size']) + '_' + str(
                                                      self.env_conf['uav_sensing_range']) + '.npy'), allow_pickle=True)[
            ()]
        # UAV可飞行的栅格单元的集合 {cell_id: set(poi_id)},文件名包含了UAV网格大小,这个字典存储了每个栅格单元包含的POI的ID,用于UAV的感知和导航
        self.uav_cellset = \
            np.load(os.path.join(self.dataset_conf['dataset_path'],
                                 'uav_cellset_' + str(self.env_conf['uav_cellset_grid_size']) + '.npy'),
                    allow_pickle=True)[()]
        # UAV栅格单元到其覆盖的PoI的映射 {cell_id: list(poi_id)}
        self.uav_cell2poi_dict = \
            np.load(os.path.join(self.dataset_conf['dataset_path'],
                                 'uav_cell2poi_dict_' + str(self.env_conf['uav_cellset_grid_size']) + '_' + str(
                                     self.env_conf['uav_sensing_range']) + '.npy'), allow_pickle=True)[()]
       # 道路所在的栅格单元集合
        self.roads_cellset = \
            np.load(os.path.join(self.dataset_conf['dataset_path'],
                                 'roads_cellset_' + str(self.env_conf['uav_cellset_grid_size']) + '.npy'),
                    allow_pickle=True)[()]
        # 道路网络字典，包含节点坐标和邻接关系
        self.roads_net_dict = \
            np.load(os.path.join(self.dataset_conf['dataset_path'], 'roads_net_dict.npy'), allow_pickle=True)[()]
       # UGV停靠点网络字典，包含节点坐标、邻接关系等
        self.stops_net_dict = \
            np.load(os.path.join(self.dataset_conf['dataset_path'],
                                 'stops_net_dict_' + str(self.env_conf['stop_gap']) + '.npy'), allow_pickle=True)[()]
        # 停靠点到其覆盖的UAV栅格单元的映射
        self.stop2cell_dict = np.load(os.path.join(self.dataset_conf['dataset_path'],
                                                   'stop2cell_dict_' + str(
                                                       self.env_conf['uav_cellset_grid_size']) + '_' + str(
                                                       self.env_conf['stop_poi_max_dis']) + '.npy'), allow_pickle=True)[
            ()]
        self.stop_num = len(self.stops_net_dict)  # 停靠点总数
        # 停靠点到其覆盖的PoI的邻接矩阵,表示一个停靠点能覆盖到哪些PoI,文件名包含了停靠点间隔和停靠点到兴趣点(POI)的最大距离参数
        self.stops_pois_AdjMatrix = np.load(os.path.join(self.dataset_conf['dataset_path'],
                                                         'stops_pois_AdjMatrix_' + str(
                                                             self.env_conf['stop_gap']) + '_' + str(
                                                             self.env_conf['stop_poi_max_dis']) + '.npy'),
                                            allow_pickle=True)
        # 停靠点之间的最短路径字典,表示一个停靠点能到达哪些停靠点,文件名包含了停靠点间隔参数,用于计算停靠点之间的最短路径
        self.stops_net_SP_dict = np.load(os.path.join(self.dataset_conf['dataset_path'],
                                                      'stops_net_SP_dict_' + str(self.env_conf['stop_gap']) + '.npy'),
                                         allow_pickle=True)[()]
        self.episode_log_info_dict = {}  # 环境的日志字典
        # 4. 计算辅助数据
        # 能量消耗上限，用于归一化能量消耗率。 能量消耗上限 = 组数 * 每组UAV数量 * 最大移动距离 * 最大步数 * 能量消耗比率
        self.ec_upper_bound = self.env_conf['UGV_UAVs_Group_num'] * self.env_conf['uav_num_each_group'] * self.env_conf[
            'max_uav_move_dis_each_step'] * self.env_conf['max_step_num'] * self.env_conf[
                                  'uav_move_energy_consume_ratio']
        # 停靠点之间的最短路径矩阵，创建一个全为1的二维数组（方阵），大小为停靠点数 × 停靠点数，类型为float32。
        self.stops_net_SP_Matrix = np.ones([self.stop_num, self.stop_num], dtype=np.float32)
        # 将所有元素乘以1000，初始化为一个很大的距离，表示默认情况下停靠点之间不可达或距离极大。
        self.stops_net_SP_Matrix *= 1e3
        # 遍历所有停靠点对的最短路径字典（stops_net_SP_dict）。key格式为"起点ID_终点ID"，通过split('')分割获得起点和终点ID。
        for key in self.stops_net_SP_dict:
            start_stop_id = int(key.split('_')[0])
            goal_stop_id = int(key.split('_')[1])
            # 将这对停靠点的最短距离（min_dis）填入矩阵的对应位置，替换掉默认的大值。
            self.stops_net_SP_Matrix[start_stop_id, goal_stop_id] = self.stops_net_SP_dict[key]['min_dis']
        #  self.stops_net_SP_Matrix[i, j] 的含义，这个矩阵的每个元素，表示停靠点i到停靠点j之间的最短路径经过的“步数”，也可以理解为“跳数”或“节点数”。
        # 如，如果i到j之间需要经过3个停靠点（包括起点和终点），那么self.stops_net_SP_Matrix[i, j] = 3。

        # 5. 生成用于GCN的拉普拉斯矩阵
        # 停靠点网络的邻接矩阵 初始全为0。
        self.stops_net_AdjMatrix = np.zeros([self.stop_num, self.stop_num], dtype=np.float32)
        # 遍历每个停靠点，将与其相连的下一个停靠点在邻接矩阵中标记为1，表示有边相连。
        for stop_id in self.stops_net_dict:
            for next_stop_id in self.stops_net_dict[stop_id]['next_node_list']:
                self.stops_net_AdjMatrix[stop_id, next_stop_id] = 1
        # 在邻接矩阵基础上加上单位矩阵，得到“加自环”的邻接矩阵（即每个节点都和自己有一条边）。
        self.stops_net_AdjMatrix_tilde = self.stops_net_AdjMatrix + np.identity(self.stop_num, dtype=np.float32)
        # 计算每个节点的度数（即与该节点相连的边的数量），并创建一个对角矩阵，对角线上的元素为这些度数。
        self.stops_net_DegreeMatrix_tilde = np.diag(np.sum(self.stops_net_AdjMatrix_tilde, axis=1))
        # 计算拉普拉斯矩阵，使用fractional_matrix_power函数计算矩阵的幂次，得到拉普拉斯矩阵，常用于图神经网络、谱聚类等。
        # 公式为 L = D^(-0.5) * A * D^(-0.5)，其中D为度矩阵，A为邻接矩阵。 fractional_matrix_power用于矩阵的分数次幂（这里是-0.5次方，即开方后取倒数）。
        self.stops_net_LaplacianMatrix = fractional_matrix_power(self.stops_net_DegreeMatrix_tilde,
                                                                 -0.5) @ self.stops_net_AdjMatrix_tilde @ fractional_matrix_power(
            self.stops_net_DegreeMatrix_tilde, -0.5)
        # 6. 生成用于MC-GCN的结构相关性矩阵 pre_S_Matrix
        # 如果方法配置中定义了'dsp_q'参数，则计算结构相关性矩阵 pre_S_Matrix,这个矩阵常用于图卷积、邻域聚合等操作。
        if 'dsp_q' in self.method_conf:
            # gen pre_S_Matrix
            self.pre_S_Matrix = np.zeros([self.stop_num, self.stop_num], dtype=np.float32)
            # 遍历所有停靠点对，如果距离小于等于dsp_q，则计算结构相关性矩阵 pre_S_Matrix 的对应位置为1 / (1 + 距离)。
            for i in range(self.stop_num):
                for j in range(self.stop_num):
                    # 如果两个停靠点的最短路径距离小于等于阈值q
                    if self.stops_net_SP_Matrix[i, j] <= self.method_conf['dsp_q']:
                        self.pre_S_Matrix[i, j] = 1 / (1 + self.stops_net_SP_Matrix[i, j])  # 相关性为最短路径距离的倒数
        # gen ugv_move_mask_Matrix
        # 7. 生成UGV移动的动作掩码矩阵，初始全部为0，
        # 矩阵大小为 [停靠点数, 停靠点数+2]。+2是为了等待和召回这两个特殊动作
        self.ugv_move_mask_Matrix = np.zeros([self.stop_num, self.stop_num + 2], dtype=np.float32)
        # 遍历所有停靠点对，如果两点之间的距离（最短路径距离节点数 × 停靠点间距）小于等于UGV每步最大移动距离，则掩码置为1，表示可以一步到达。
        for i in range(self.stop_num):
            for j in range(self.stop_num):
                # 如果从停靠点i到j的距离在UGV一步可达范围内
                if self.env_conf['stop_gap'] * self.stops_net_SP_Matrix[i, j] <= self.env_conf[
                    'max_ugv_move_dis_each_step']:
                     # 允许移动到该停靠点，掩码值为1
                    self.ugv_move_mask_Matrix[i, j] = 1    
        # 最后两列设置为1，表示等待和召回这两个特殊动作。
        self.ugv_move_mask_Matrix[:, -2:] = 1

        # 8. 生成UGV的初始观测矩阵
        # 矩阵大小为 [停靠点数, 3]。3个特征维度是 x坐标, y坐标, 覆盖的数据量
        self.UGV_init_obs_X_B_u = np.zeros([self.stop_num, 3], dtype=np.float32)
        # UGV对PoI数据量的初始本地观察值（假设初始时所有PoI都满数据）
        self.UGV_init_loc_poi_value_array = self.env_conf['poi_value_max'] * np.ones(self.poi_num, dtype=np.float32)
        # 计算一个停靠点能覆盖的最大数据量，用于归一化
        self.stop_max_value = self.env_conf['poi_value_max'] * np.max(np.sum(self.stops_pois_AdjMatrix, axis=1))
        for stop_id in self.stops_net_dict:
            self.UGV_init_obs_X_B_u[stop_id, 0] = self.stops_net_dict[stop_id]['coordxy'][0]
            self.UGV_init_obs_X_B_u[stop_id, 1] = self.stops_net_dict[stop_id]['coordxy'][1]
       # 计算每个停靠点初始覆盖的数据量
        self.UGV_init_obs_X_B_u[:, 2] = np.sum(self.UGV_init_loc_poi_value_array * self.stops_pois_AdjMatrix, axis=1)

       # 9. 生成辅助字典，用于路网位置和停靠点ID的转换
        self.road_node_id_pair2stop_id_dict = {}
        for stop_id in self.stops_net_dict:
            road_pos = self.stops_net_dict[stop_id]['road_pos']
             # 根据停靠点在路段上的位置，构建路段到停靠点的映射
            if road_pos['progress'] < 1e-5: # 在路段起点
                start_road_node = self.roads_net_dict[road_pos['start_road_node_id']]
                for next_road_node_id in start_road_node['next_node_list']:
                    key = str(road_pos['start_road_node_id']) + '_' + str(next_road_node_id)
                    if key not in self.road_node_id_pair2stop_id_dict:
                        self.road_node_id_pair2stop_id_dict[key] = []
                    self.road_node_id_pair2stop_id_dict[key].append(stop_id)
            elif 1 - road_pos['progress'] < 1e-5: # 在路段终点
                start_road_node = self.roads_net_dict[road_pos['end_road_node_id']]
                for next_road_node_id in start_road_node['next_node_list']:
                    key = str(road_pos['start_road_node_id']) + '_' + str(next_road_node_id)
                    if key not in self.road_node_id_pair2stop_id_dict:
                        self.road_node_id_pair2stop_id_dict[key] = []
                    self.road_node_id_pair2stop_id_dict[key].append(stop_id)
            else: # 在路段中间
                key = str(road_pos['start_road_node_id']) + '_' + str(road_pos['end_road_node_id'])
                if key not in self.road_node_id_pair2stop_id_dict:
                    self.road_node_id_pair2stop_id_dict[key] = []
                self.road_node_id_pair2stop_id_dict[key].append(stop_id)
        # 根据配置中的UGV初始路网位置，计算出初始的停靠点ID
        self.UGV_init_stop_id = self.road_pos2stop_id(self.dataset_conf['UGV_init_road_pos'])



    def add_log_info(self):
        self.episode_log_info_dict['final_poi_visit_time'].append(copy.deepcopy(self.final_poi_visit_time))
        self.episode_log_info_dict['poi_cur_value_array'].append(copy.deepcopy(self.poi_cur_value_array))
    # 重置环境，初始化所有 UGV_UAVs_Group 的状态，包括 UGV 和 UAV 的状态。将环境恢复到初始状态，包括重置步数、PoI 的数据量、UGV 和 UAV 的位置、能量等。
    def reset(self):
        self.cur_step = 0
        self.poi_last_value_array = copy.deepcopy(self.poi_init_value_array)
        self.poi_cur_value_array = copy.deepcopy(self.poi_init_value_array)
        self.final_poi_visit_time = np.zeros(self.poi_num, dtype=np.float32)
        self.final_total_hit = 0
        self.final_total_out_of_ugv = 0
        self.final_energy_consumption = 0
        self.final_total_collect_data_time = 0
        self.final_total_fly_time = 0
        self.final_total_eff_relax_time = 0
        self.final_total_relax_time = 0
        for UGV_UAVs_Group in self.UGV_UAVs_Group_list:
            UGV_UAVs_Group.episode_log_info_dict = {}
            UGV_UAVs_Group.last_status = 0
            UGV_UAVs_Group.last_status_length = 0
            UGV_UAVs_Group.episode_log_info_dict['status'] = []

            ugv = UGV_UAVs_Group.ugv
            ugv.episode_log_info_dict = {}
            if self.method_conf['ugv_trace_type'] == 'roads_net':
                ugv.episode_log_info_dict['final_passed_road_node_id_list'] = []
                ugv.episode_log_info_dict['final_road_pos'] = []
                ugv.final_passed_road_node_id_list = []
                ugv.passed_road_node_id_list = []
                ugv.final_road_pos = self.dataset_conf['UGV_init_road_pos']
            ugv.episode_log_info_dict['cur_stop_id_list'] = []
            ugv.cur_stop_id = self.UGV_init_stop_id
            ugv.cur_loc_poi_value_array = copy.deepcopy(self.UGV_init_loc_poi_value_array)
            ugv.obs_X_B_u = copy.deepcopy(self.UGV_init_obs_X_B_u)

            ugv.add_log_info()
            for uav in UGV_UAVs_Group.uav_list:
                uav.episode_log_info_dict = {}
                uav.episode_log_info_dict['final_pos'] = []
                uav.episode_log_info_dict['final_energy'] = []
                uav.episode_log_info_dict['final_energy_consumption'] = []
                uav.episode_log_info_dict['final_hit'] = []
                uav.episode_log_info_dict['final_out_of_ugv'] = []
                uav.episode_log_info_dict['final_data_collection'] = []
                uav.episode_log_info_dict['final_poi_visit_time'] = []
                uav.episode_log_info_dict['final_collect_data_time'] = []
                uav.episode_log_info_dict['final_fly_time'] = []
                if self.method_conf['ugv_trace_type'] == 'roads_net':
                    uav.final_pos = self.road_pos2pos(UGV_UAVs_Group.ugv.final_road_pos)
                elif self.method_conf['ugv_trace_type'] == 'stops_net':
                    uav.final_pos = self.stops_net_dict[UGV_UAVs_Group.ugv.cur_stop_id]['coordxy']
                uav.final_energy = self.env_conf['uav_init_energy']
                uav.final_energy_consumption = 0
                uav.final_hit = 0
                uav.final_out_of_ugv = 0
                uav.final_data_collection = np.zeros(self.poi_num, dtype=np.float32)
                uav.final_poi_visit_time = np.zeros(self.poi_num, dtype=np.float32)
                uav.final_collect_data_time = 0
                uav.final_fly_time = 0
                uav.add_log_info()
        self.episode_log_info_dict = {}
        self.episode_log_info_dict['final_poi_visit_time'] = []
        self.episode_log_info_dict['poi_cur_value_array'] = []
        self.add_log_info()
    # 路网位置转坐标
    def road_pos2pos(self, road_pos):
        start_road_node_coordxy = self.roads_net_dict[road_pos['start_road_node_id']]['coordxy']
        end_road_node_coordxy = self.roads_net_dict[road_pos['end_road_node_id']]['coordxy']
        pos_coordx = start_road_node_coordxy[0] * (1 - road_pos['progress']) + end_road_node_coordxy[0] * road_pos[
            'progress']
        pos_coordy = start_road_node_coordxy[1] * (1 - road_pos['progress']) + end_road_node_coordxy[1] * road_pos[
            'progress']
        pos = (pos_coordx, pos_coordy)
        return pos
    # 路网位置转最近停靠点ID
    def road_pos2stop_id(self, road_pos):
        stop_id_list = []
        if road_pos['progress'] < 1e-5:
            start_road_node = self.roads_net_dict[road_pos['start_road_node_id']]
            for next_road_node_id in start_road_node['next_node_list']:
                tmp_start_road_node_id = road_pos['start_road_node_id']
                tmp_next_road_node_id = next_road_node_id
                while True:
                    key = str(tmp_start_road_node_id) + '_' + str(tmp_next_road_node_id)
                    equa_key = str(tmp_next_road_node_id) + '_' + str(tmp_start_road_node_id)
                    if key in self.road_node_id_pair2stop_id_dict or equa_key in self.road_node_id_pair2stop_id_dict:
                        if key in self.road_node_id_pair2stop_id_dict:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[key])
                        else:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[equa_key])
                        break
                    for sub_next_road_node_id in self.roads_net_dict[tmp_next_road_node_id]['next_node_list']:
                        if sub_next_road_node_id != tmp_start_road_node_id:
                            tmp_start_road_node_id = tmp_next_road_node_id
                            tmp_next_road_node_id = sub_next_road_node_id
                            break
        elif 1 - road_pos['progress'] < 1e-5:
            start_road_node = self.roads_net_dict[road_pos['end_road_node_id']]
            for next_road_node_id in start_road_node['next_node_list']:
                tmp_start_road_node_id = road_pos['end_road_node_id']
                tmp_next_road_node_id = next_road_node_id
                while True:
                    key = str(tmp_start_road_node_id) + '_' + str(tmp_next_road_node_id)
                    equa_key = str(tmp_next_road_node_id) + '_' + str(tmp_start_road_node_id)
                    if key in self.road_node_id_pair2stop_id_dict or equa_key in self.road_node_id_pair2stop_id_dict:
                        if key in self.road_node_id_pair2stop_id_dict:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[key])
                        else:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[equa_key])
                        break
                    for sub_next_road_node_id in self.roads_net_dict[tmp_next_road_node_id]['next_node_list']:
                        if sub_next_road_node_id != tmp_start_road_node_id:
                            tmp_start_road_node_id = tmp_next_road_node_id
                            tmp_next_road_node_id = sub_next_road_node_id
                            break
        else:
            key = str(road_pos['start_road_node_id']) + '_' + str(road_pos['end_road_node_id'])
            equa_key = str(road_pos['end_road_node_id']) + '_' + str(road_pos['start_road_node_id'])
            if key in self.road_node_id_pair2stop_id_dict or equa_key in self.road_node_id_pair2stop_id_dict:
                if key in self.road_node_id_pair2stop_id_dict:
                    stop_id_list.extend(self.road_node_id_pair2stop_id_dict[key])
                else:
                    stop_id_list.extend(self.road_node_id_pair2stop_id_dict[equa_key])

            start_road_node = self.roads_net_dict[road_pos['start_road_node_id']]
            for next_road_node_id in start_road_node['next_node_list']:
                if next_road_node_id == road_pos['end_road_node_id']:
                    continue
                tmp_start_road_node_id = road_pos['start_road_node_id']
                tmp_next_road_node_id = next_road_node_id
                while True:
                    key = str(tmp_start_road_node_id) + '_' + str(tmp_next_road_node_id)
                    equa_key = str(tmp_next_road_node_id) + '_' + str(tmp_start_road_node_id)
                    if key in self.road_node_id_pair2stop_id_dict or equa_key in self.road_node_id_pair2stop_id_dict:
                        if key in self.road_node_id_pair2stop_id_dict:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[key])
                        else:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[equa_key])
                        break
                    for sub_next_road_node_id in self.roads_net_dict[tmp_next_road_node_id]['next_node_list']:
                        if sub_next_road_node_id != tmp_start_road_node_id:
                            tmp_start_road_node_id = tmp_next_road_node_id
                            tmp_next_road_node_id = sub_next_road_node_id
                            break
            start_road_node = self.roads_net_dict[road_pos['end_road_node_id']]
            for next_road_node_id in start_road_node['next_node_list']:
                if next_road_node_id == road_pos['start_road_node_id']:
                    continue
                tmp_start_road_node_id = road_pos['end_road_node_id']
                tmp_next_road_node_id = next_road_node_id
                while True:
                    key = str(tmp_start_road_node_id) + '_' + str(tmp_next_road_node_id)
                    equa_key = str(tmp_next_road_node_id) + '_' + str(tmp_start_road_node_id)
                    if key in self.road_node_id_pair2stop_id_dict or equa_key in self.road_node_id_pair2stop_id_dict:
                        if key in self.road_node_id_pair2stop_id_dict:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[key])
                        else:
                            stop_id_list.extend(self.road_node_id_pair2stop_id_dict[equa_key])
                        break
                    for sub_next_road_node_id in self.roads_net_dict[tmp_next_road_node_id]['next_node_list']:
                        if sub_next_road_node_id != tmp_start_road_node_id:
                            tmp_start_road_node_id = tmp_next_road_node_id
                            tmp_next_road_node_id = sub_next_road_node_id
                            break
        min_dis = 1e5
        target_stop_id = -1
        for stop_id in stop_id_list:
            cur_dis = dis_p2p(self.road_pos2pos(road_pos), self.stops_net_dict[stop_id]['coordxy'])
            if cur_dis < min_dis:
                target_stop_id = stop_id
                min_dis = cur_dis
        return target_stop_id
#  实现了论文中描述的UGV-UAV群组的四种状态（Init, Deliver, Wait, Call）之间的转换逻辑。它根据上一个状态、持续时间、UGV动作信号以及UGV是否在可飞行区域来决定下一个状态。
    def gen_next_status(self, last_status, last_status_length, signal, wait_step_num, call_step_num,
                        ugv_final_pos):
        next_status = -1
        # init status
        if last_status == 0:
            # start wait
            if signal > 0:
                next_status = 2
            # start deliver
            else:
                next_status = 1
        # delivering
        elif last_status == 1:
            # start wait
            if signal > 0:
                next_status = 2
            # keep deliver
            else:
                next_status = 1
        # waiting
        elif last_status == 2:
            if last_status_length >= wait_step_num:
                # start call
                next_status = 3
            else:
                # keep wait
                next_status = 2
        # calling
        elif last_status == 3:
            if last_status_length >= call_step_num:
                # start wait
                if signal > 0:
                    next_status = 2
                # start deliver
                else:
                    next_status = 1
            else:
                # keep call
                next_status = 3
        if self.pos2cell_id(ugv_final_pos) not in self.uav_cellset:
            next_status = 1
        return next_status
    # 实现了论文中描述的UGV-UAV群组在CA-CM模式下的移动逻辑。它根据UGV的当前位置和目标位置，选择一个合适的道路节点，并计算UGV需要移动的距离。如果UGV无法直接到达目标位置，它会沿着道路移动，直到可以到达目标位置或达到最大移动距离。
    def ugv_move_ca_cm(self, ugv, action4ugv_move):
        cur_vector2target_pos = (action4ugv_move[0], action4ugv_move[1])
        ugv_cur_road_pos = copy.deepcopy(ugv.final_road_pos)
        ugv_cur_pos = self.road_pos2pos(ugv_cur_road_pos)
        move_dis = 0
        while True:
            target_road_node_id_list = []
            if abs(ugv_cur_road_pos['progress']) < 1e-5:
                target_road_node_id_list = copy.deepcopy(
                    self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['next_node_list'])
            elif abs(1 - ugv_cur_road_pos['progress']) < 1e-5:
                target_road_node_id_list = copy.deepcopy(
                    self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['next_node_list'])
            else:
                target_road_node_id_list.append(ugv_cur_road_pos['start_road_node_id'])
                target_road_node_id_list.append(ugv_cur_road_pos['end_road_node_id'])

            # choose a road_node to go
            choosen_road_node_id = -1
            max_projected_length = 0
            for target_road_node_id in target_road_node_id_list:
                vector2target_road_node = (self.roads_net_dict[target_road_node_id]['coordxy'][0] - ugv_cur_pos[0],
                                           self.roads_net_dict[target_road_node_id]['coordxy'][1] - ugv_cur_pos[1])
                projected_length = vector_dot_product(cur_vector2target_pos, vector2target_road_node)
                if projected_length > max_projected_length:
                    max_projected_length = projected_length
                    choosen_road_node_id = target_road_node_id
            if choosen_road_node_id == -1:
                break
            else:
                vector2choosen_road_node = (self.roads_net_dict[choosen_road_node_id]['coordxy'][0] - ugv_cur_pos[0],
                                            self.roads_net_dict[choosen_road_node_id]['coordxy'][1] - ugv_cur_pos[1])
                dis2choosen_road_node = dis_p2p(ugv_cur_pos, self.roads_net_dict[choosen_road_node_id]['coordxy'])
                left_move_dis2choosen_road_node = min(
                    vector_length_counter(vector1_project2_vector2(cur_vector2target_pos, vector2choosen_road_node)),
                    self.env_conf['max_ugv_move_dis_each_step'] - move_dis)
                # cannot reach choosen road_node
                if left_move_dis2choosen_road_node < dis2choosen_road_node:
                    if abs(ugv_cur_road_pos['progress']) < 1e-5:
                        if len(ugv.passed_road_node_id_list) == 0 or ugv.passed_road_node_id_list[-1] != \
                                ugv_cur_road_pos['start_road_node_id']:
                            ugv.passed_road_node_id_list.append(ugv_cur_road_pos['start_road_node_id'])
                        ugv_cur_road_pos['end_road_node_id'] = choosen_road_node_id
                        choosen_road_length = dis_p2p(
                            self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['coordxy'],
                            self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['coordxy'])
                        ugv_cur_road_pos['progress'] = left_move_dis2choosen_road_node / choosen_road_length
                    elif abs(1 - ugv_cur_road_pos['progress']) < 1e-5:
                        ugv_cur_road_pos['start_road_node_id'] = ugv_cur_road_pos['end_road_node_id']
                        ugv_cur_road_pos['end_road_node_id'] = choosen_road_node_id
                        if len(ugv.passed_road_node_id_list) == 0 or ugv.passed_road_node_id_list[-1] != \
                                ugv_cur_road_pos['start_road_node_id']:
                            ugv.passed_road_node_id_list.append(ugv_cur_road_pos['start_road_node_id'])
                        choosen_road_length = dis_p2p(
                            self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['coordxy'],
                            self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['coordxy'])
                        ugv_cur_road_pos['progress'] = left_move_dis2choosen_road_node / choosen_road_length
                    else:
                        choosen_road_length = dis_p2p(
                            self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['coordxy'],
                            self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['coordxy'])
                        if choosen_road_node_id == ugv_cur_road_pos['start_road_node_id']:
                            ugv_cur_road_pos['progress'] -= left_move_dis2choosen_road_node / choosen_road_length
                        else:
                            ugv_cur_road_pos['progress'] += left_move_dis2choosen_road_node / choosen_road_length
                    break
                # can reach choosen road_node
                else:
                    ugv_cur_road_pos['start_road_node_id'] = choosen_road_node_id
                    ugv_cur_road_pos['end_road_node_id'] = self.roads_net_dict[choosen_road_node_id]['next_node_list'][
                        0]
                    ugv_cur_road_pos['progress'] = 0
                    ugv.passed_road_node_id_list.append(choosen_road_node_id)
                    ugv_cur_pos = self.road_pos2pos(ugv_cur_road_pos)
                    move_dis += dis2choosen_road_node
                    u = 1 - dis2choosen_road_node / vector_length_counter(
                        vector1_project2_vector2(cur_vector2target_pos, vector2choosen_road_node))
                    cur_vector2target_pos = (cur_vector2target_pos[0] * u, cur_vector2target_pos[1] * u)
        ugv.final_road_pos = copy.deepcopy(ugv_cur_road_pos)

        # update ugv_cur_stop_id
        target_stop_id = self.road_pos2stop_id(ugv.final_road_pos)
        if ugv.cur_stop_id != target_stop_id:
            stops_net_SP_key = str(ugv.cur_stop_id) + '_' + str(target_stop_id)
            shortest_path = self.stops_net_SP_dict[stops_net_SP_key]['shortest_path']
            visited_pois = np.nonzero(np.sum(self.stops_pois_AdjMatrix[shortest_path], axis=0))[0]
            ugv.cur_loc_poi_value_array[visited_pois] = copy.deepcopy(self.poi_cur_value_array[visited_pois])
            ugv.obs_X_B_u[:, 2] = np.sum(ugv.cur_loc_poi_value_array * self.stops_pois_AdjMatrix, axis=1)
        ugv.cur_stop_id = target_stop_id
    
    def ugv_move_ca_dm(self, ugv, action4ugv_move):
        cur_vector2target_pos = (action4ugv_move[0], action4ugv_move[1])
        ugv_cur_road_pos = self.stops_net_dict[ugv.cur_stop_id]['road_pos']
        ugv_cur_pos = self.road_pos2pos(ugv_cur_road_pos)
        move_dis = 0
        while True:
            target_road_node_id_list = []
            if abs(ugv_cur_road_pos['progress']) < 1e-5:
                target_road_node_id_list = copy.deepcopy(
                    self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['next_node_list'])
            elif abs(1 - ugv_cur_road_pos['progress']) < 1e-5:
                target_road_node_id_list = copy.deepcopy(
                    self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['next_node_list'])
            else:
                target_road_node_id_list.append(ugv_cur_road_pos['start_road_node_id'])
                target_road_node_id_list.append(ugv_cur_road_pos['end_road_node_id'])

            # choose a road_node to go
            choosen_road_node_id = -1
            max_projected_length = 0
            for target_road_node_id in target_road_node_id_list:
                vector2target_road_node = (self.roads_net_dict[target_road_node_id]['coordxy'][0] - ugv_cur_pos[0],
                                           self.roads_net_dict[target_road_node_id]['coordxy'][1] - ugv_cur_pos[1])
                projected_length = vector_dot_product(cur_vector2target_pos, vector2target_road_node)
                if projected_length > max_projected_length:
                    max_projected_length = projected_length
                    choosen_road_node_id = target_road_node_id
            if choosen_road_node_id == -1:
                break
            else:
                vector2choosen_road_node = (self.roads_net_dict[choosen_road_node_id]['coordxy'][0] - ugv_cur_pos[0],
                                            self.roads_net_dict[choosen_road_node_id]['coordxy'][1] - ugv_cur_pos[1])
                dis2choosen_road_node = dis_p2p(ugv_cur_pos, self.roads_net_dict[choosen_road_node_id]['coordxy'])
                left_move_dis2choosen_road_node = min(
                    vector_length_counter(vector1_project2_vector2(cur_vector2target_pos, vector2choosen_road_node)),
                    self.env_conf['max_ugv_move_dis_each_step'] - move_dis)
                # cannot reach choosen road_node
                if left_move_dis2choosen_road_node < dis2choosen_road_node:
                    if abs(ugv_cur_road_pos['progress']) < 1e-5:
                        ugv_cur_road_pos['end_road_node_id'] = choosen_road_node_id
                        choosen_road_length = dis_p2p(
                            self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['coordxy'],
                            self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['coordxy'])
                        ugv_cur_road_pos['progress'] = left_move_dis2choosen_road_node / choosen_road_length
                    elif abs(1 - ugv_cur_road_pos['progress']) < 1e-5:
                        ugv_cur_road_pos['start_road_node_id'] = ugv_cur_road_pos['end_road_node_id']
                        ugv_cur_road_pos['end_road_node_id'] = choosen_road_node_id
                        choosen_road_length = dis_p2p(
                            self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['coordxy'],
                            self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['coordxy'])
                        ugv_cur_road_pos['progress'] = left_move_dis2choosen_road_node / choosen_road_length
                    else:
                        choosen_road_length = dis_p2p(
                            self.roads_net_dict[ugv_cur_road_pos['start_road_node_id']]['coordxy'],
                            self.roads_net_dict[ugv_cur_road_pos['end_road_node_id']]['coordxy'])
                        if choosen_road_node_id == ugv_cur_road_pos['start_road_node_id']:
                            ugv_cur_road_pos['progress'] -= left_move_dis2choosen_road_node / choosen_road_length
                        else:
                            ugv_cur_road_pos['progress'] += left_move_dis2choosen_road_node / choosen_road_length
                    break
                # can reach choosen road_node
                else:
                    ugv_cur_road_pos['start_road_node_id'] = choosen_road_node_id
                    ugv_cur_road_pos['end_road_node_id'] = self.roads_net_dict[choosen_road_node_id]['next_node_list'][
                        0]
                    ugv_cur_road_pos['progress'] = 0
                    ugv_cur_pos = self.road_pos2pos(ugv_cur_road_pos)
                    move_dis += dis2choosen_road_node
                    u = 1 - dis2choosen_road_node / vector_length_counter(
                        vector1_project2_vector2(cur_vector2target_pos, vector2choosen_road_node))
                    cur_vector2target_pos = (cur_vector2target_pos[0] * u, cur_vector2target_pos[1] * u)

        # update ugv_cur_stop_id
        target_stop_id = self.road_pos2stop_id(ugv_cur_road_pos)
        if ugv.cur_stop_id != target_stop_id:
            stops_net_SP_key = str(ugv.cur_stop_id) + '_' + str(target_stop_id)
            shortest_path = self.stops_net_SP_dict[stops_net_SP_key]['shortest_path']
            visited_pois = np.nonzero(np.sum(self.stops_pois_AdjMatrix[shortest_path], axis=0))[0]
            ugv.cur_loc_poi_value_array[visited_pois] = copy.deepcopy(self.poi_cur_value_array[visited_pois])
            ugv.obs_X_B_u[:, 2] = np.sum(ugv.cur_loc_poi_value_array * self.stops_pois_AdjMatrix, axis=1)
        ugv.cur_stop_id = target_stop_id
    # "discrete action, discrete move" 的缩写。处理UGV的移动。当UGV的动作为选择一个目标停靠点时，此函数直接将UGV的cur_stop_id更新为目标ID，并更新UGV对沿途PoI数据量的本地观测。
    def ugv_move_da_dm(self, ugv, action4ugv_move):
        target_stop_id = int(action4ugv_move)
        if ugv.cur_stop_id != target_stop_id:
            stops_net_SP_key = str(ugv.cur_stop_id) + '_' + str(target_stop_id)
            shortest_path = self.stops_net_SP_dict[stops_net_SP_key]['shortest_path']
            visited_pois = np.nonzero(np.sum(self.stops_pois_AdjMatrix[shortest_path], axis=0))[0]
            ugv.cur_loc_poi_value_array[visited_pois] = copy.deepcopy(self.poi_cur_value_array[visited_pois])
            ugv.obs_X_B_u[:, 2] = np.sum(ugv.cur_loc_poi_value_array * self.stops_pois_AdjMatrix, axis=1)
        ugv.cur_stop_id = target_stop_id


    def update_UGV_obs_X_B_u(self, ugv):
        visited_pois = np.nonzero(self.stops_pois_AdjMatrix[ugv.cur_stop_id])[0]
        ugv.cur_loc_poi_value_array[visited_pois] = copy.deepcopy(self.poi_cur_value_array[visited_pois])
        ugv.obs_X_B_u[:, 2] = np.sum(ugv.cur_loc_poi_value_array * self.stops_pois_AdjMatrix, axis=1)

    # 碰撞检测。通过在UAV的移动路径上采样多个点，检查这些点是否在uav_cellset（可飞行区域）内，来判断是否发生碰撞。
    def check_whether_hit(self, start_pos, move_vector):
        whether_hit_flag = False
        move_dis = vector_length_counter(move_vector)
        check_point_num = int(move_dis / self.env_conf['uav_move_check_hit_gap']) + 1
        for check_point_id in range(check_point_num):
            check_point_move_dis = move_dis - check_point_id * self.env_conf['uav_move_check_hit_gap']
            check_point_pos = (start_pos[0] + move_vector[0] * check_point_move_dis / move_dis,
                               start_pos[1] + move_vector[1] * check_point_move_dis / move_dis)
            check_point_cell_id = self.pos2cell_id(check_point_pos)
            if check_point_cell_id not in self.uav_cellset:
                whether_hit_flag = True
                break
        return whether_hit_flag

    def check_whether_out_of_ugv(self, start_pos, move_vector, ugv_pos):
        out_of_ugv_flag = False
        uav_ugv_dis = dis_p2p((start_pos[0] + move_vector[0], start_pos[1] + move_vector[1]), ugv_pos)
        if uav_ugv_dis > self.env_conf['uav_ugv_max_dis']:
            out_of_ugv_flag = True
        return out_of_ugv_flag
    # 坐标转单元格ID
    def pos2cell_id(self, pos):
        cell_x = int(pos[0] / self.dataset_conf['coordx_max'] * self.env_conf['uav_cellset_grid_size'])
        cell_y = int(pos[1] / self.dataset_conf['coordy_max'] * self.env_conf['uav_cellset_grid_size'])
        cell_id = str(cell_x) + '_' + str(cell_y)
        return cell_id
    # 处理UAV的移动和数据采集。计算能量消耗，检查碰撞和是否飞出范围，更新UAV位置，并根据UAV位置和感知范围采集PoI数据。
    def uav_move_and_collect(self, uav, action4UAV, ugv_pos):
        uav.final_fly_time += 1
        self.final_total_fly_time += 1
        # uav is alive (has energy)
        if abs(uav.final_energy) > 1e-5:
            uav_move_dis_capability = min(uav.final_energy / self.env_conf['uav_move_energy_consume_ratio'],
                                          self.env_conf['max_uav_move_dis_each_step'])
            origin_move_vector = (action4UAV[0], action4UAV[1])
            origin_move_dis = vector_length_counter(origin_move_vector)
            move_dis = min(uav_move_dis_capability, origin_move_dis)
            move_vector = (action4UAV[0] / origin_move_dis * move_dis, action4UAV[1] / origin_move_dis * move_dis)
            hit_flag = self.check_whether_hit(uav.final_pos, move_vector)
            out_of_ugv_flag = self.check_whether_out_of_ugv(uav.final_pos, move_vector, ugv_pos)
            if hit_flag:
                uav.final_hit += 1
                self.final_total_hit += 1
            elif out_of_ugv_flag:
                uav.final_out_of_ugv += 1
                self.final_total_out_of_ugv += 1
            else:
                # move and consume energy
                uav_final_pos_tmp = (uav.final_pos[0] + move_vector[0], uav.final_pos[1] + move_vector[1])
                uav.final_pos = uav_final_pos_tmp
                uav.final_energy -= move_dis * self.env_conf['uav_move_energy_consume_ratio']
                uav.final_energy_consumption += move_dis * self.env_conf['uav_move_energy_consume_ratio']
                self.final_energy_consumption += move_dis * self.env_conf['uav_move_energy_consume_ratio']
                if abs(uav.final_energy) < 1e-5:
                    uav.final_energy = 0

                wheather_collect_data_flag = False
                uav_cell_id = self.pos2cell_id(uav.final_pos)
                if uav_cell_id in self.uav_cell2poi_dict:
                    available_poi_list = self.uav_cell2poi_dict[uav_cell_id]
                    uav.final_poi_visit_time[available_poi_list] += 1
                    self.final_poi_visit_time[available_poi_list] += 1
                    # collect
                    for poi_id in available_poi_list:
                        if self.poi_cur_value_array[poi_id] > 0:
                            wheather_collect_data_flag = True
                        if self.poi_cur_value_array[poi_id] < self.env_conf['uav_collect_speed_per_poi']:
                            uav.final_data_collection[poi_id] += self.poi_cur_value_array[poi_id]
                            self.poi_cur_value_array[poi_id] = 0
                        else:
                            uav.final_data_collection[poi_id] += self.env_conf['uav_collect_speed_per_poi']
                            self.poi_cur_value_array[poi_id] -= self.env_conf['uav_collect_speed_per_poi']
                if wheather_collect_data_flag:
                    uav.final_collect_data_time += 1
                    self.final_total_collect_data_time += 1
    # 处理UAV返回UGV的操作，将UAV的位置更新为UGV的位置，并将能量充满。
    def uav_back_to_ugv(self, uav, ugv):
        if self.method_conf['ugv_trace_type'] == 'roads_net':
            uav.final_pos = self.road_pos2pos(ugv.final_road_pos)
        elif self.method_conf['ugv_trace_type'] == 'stops_net':
            uav.final_pos = self.stops_net_dict[ugv.cur_stop_id]['coordxy']
        uav.final_energy = self.env_conf['uav_init_energy']

    def uav_delivered_by_ugv(self, uav, ugv):
        if self.method_conf['ugv_trace_type'] == 'roads_net':
            uav.final_pos = self.road_pos2pos(ugv.final_road_pos)
        elif self.method_conf['ugv_trace_type'] == 'stops_net':
            uav.final_pos = self.stops_net_dict[ugv.cur_stop_id]['coordxy']
    #执行一步动作，根据UGV_UAVs_Group的当前状态和动作，更新UGV和UAV的状态，并计算奖励和惩罚。
    def step(self, actions4UGV_UAVs_Group_list):
        self.poi_last_value_array = copy.deepcopy(self.poi_cur_value_array)
        for UGV_UAVs_Group_id, actions4UGV_UAVs_Group in enumerate(actions4UGV_UAVs_Group_list):
            action4UGV = actions4UGV_UAVs_Group['UGV']
            UGV_UAVs_Group = self.UGV_UAVs_Group_list[UGV_UAVs_Group_id]
            ugv = UGV_UAVs_Group.ugv
            if self.method_conf['ugv_trace_type'] == 'roads_net':
                ugv.passed_road_node_id_list = []
            # gen next_status according to signal
            if isinstance(action4UGV, type(None)):
                signal = None
            else:
                signal = action4UGV[-1]
            if self.method_conf['ugv_trace_type'] == 'roads_net':
                ugv_final_pos = self.road_pos2pos(ugv.final_road_pos)
            elif self.method_conf['ugv_trace_type'] == 'stops_net':
                ugv_final_pos = self.stops_net_dict[ugv.cur_stop_id]['coordxy']
            UGV_UAVs_Group.next_status = self.gen_next_status(UGV_UAVs_Group.last_status,
                                                              UGV_UAVs_Group.last_status_length, signal,
                                                              UGV_UAVs_Group.wait_step_num,
                                                              UGV_UAVs_Group.call_step_num,
                                                              ugv_final_pos)

            # update UGV and UAVs cur info
            if UGV_UAVs_Group.next_status == 1:
                # do action for UGV
                if self.method_conf['ugv_action_type'] == 'continue' and self.method_conf[
                    'ugv_move_type'] == 'continue':
                    self.ugv_move_ca_cm(ugv, action4UGV[:-1])
                elif self.method_conf['ugv_action_type'] == 'continue' and self.method_conf[
                    'ugv_move_type'] == 'discrete':
                    self.ugv_move_ca_dm(ugv, action4UGV[:-1])
                elif self.method_conf['ugv_action_type'] == 'discrete' and self.method_conf[
                    'ugv_move_type'] == 'discrete':
                    self.ugv_move_da_dm(ugv, action4UGV[0])
                # UAVs deliverd by UGV
                for uav in UGV_UAVs_Group.uav_list:
                    self.uav_delivered_by_ugv(uav, ugv)
            elif UGV_UAVs_Group.next_status == 2:
                # do actions for UAVs
                actions4UAVs = actions4UGV_UAVs_Group['UAVs']
                for uav_id, action4UAV in enumerate(actions4UAVs):
                    uav = UGV_UAVs_Group.uav_list[uav_id]
                    self.uav_move_and_collect(uav, action4UAV, ugv_final_pos)
            elif UGV_UAVs_Group.next_status == 3:
                # update obs_X_B_u of UGV
                self.update_UGV_obs_X_B_u(ugv)
                self.final_total_relax_time += len(UGV_UAVs_Group.uav_list)
                # UAVs back to UGV
                for uav in UGV_UAVs_Group.uav_list:
                    self.uav_back_to_ugv(uav, ugv)
                    if uav.final_collect_data_time - uav.episode_log_info_dict['final_collect_data_time'][-(self.env_conf['wait_step_num'] + 1)] > 0:
                        self.final_total_eff_relax_time += 1

            # update UGV_UAVs_Group cur info
            if UGV_UAVs_Group.next_status != UGV_UAVs_Group.last_status:
                UGV_UAVs_Group.last_status = UGV_UAVs_Group.next_status
                UGV_UAVs_Group.last_status_length = 1
                UGV_UAVs_Group.next_status = None
            else:
                UGV_UAVs_Group.last_status_length += 1
                UGV_UAVs_Group.next_status = None

            if self.method_conf['ugv_trace_type'] == 'roads_net':
                ugv.final_passed_road_node_id_list.append(copy.deepcopy(ugv.passed_road_node_id_list))
            # add UGV and UAVs log info
            ugv.add_log_info()
            for uav in UGV_UAVs_Group.uav_list:
                uav.add_log_info()
            # add UGV_UAVs_Group log info
            UGV_UAVs_Group.add_log_info()
        self.add_log_info()
        self.cur_step += 1
