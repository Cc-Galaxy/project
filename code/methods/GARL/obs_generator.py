from util import *
from env.env import *

# 观测 (Observation): obs_generator.py 为 UGV 和 UAV 生成各自的局部观测。UGV 的观测是基于其感知的停靠点网络信息 (obs_X_B_u, obs_S_u 等)，
# UAV 的观测是其周围环境的栅格图 (loc_obs_s)。
# 这个类的主要职责是为UGV和UAV生成各自的局部观测。
class ObsGenerator:
    # 初始化观测生成器，加载各种配置，并保存环境对象。
    def __init__(self, env):
        # load confs
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
         # 2. 保存环境实例的引用
        # 将传入的环境对象env保存为自身属性，方便后续访问环境中的各种实时数据。
        self.env = env
        # 3. 生成UAV的全局静态观测图层
        # 这些图层在整个episode中通常是不变的，或者变化很慢，所以可以在初始化时预先生成。
        # 'uav_glb_obs4loc_obs_grid_size' 定义了这些全局观测图的分辨率（栅格大小）。

        # 生成无人机全局观测的障碍物、道路、兴趣点（POI）栅格图，并建立POI到栅格的映射。
        # 生成障碍物图层：表示环境中哪些区域是UAV不能飞行的（如建筑物）。
        self.uav_glb_obs4loc_obs_obsts = self.gen_glb_obs_obsts(self.method_conf['uav_glb_obs4loc_obs_grid_size'])
        # 生成道路图层：表示环境中道路的位置。
        self.uav_glb_obs4loc_obs_roads = self.gen_glb_obs_roads(self.method_conf['uav_glb_obs4loc_obs_grid_size'])
        # 生成兴趣点(PoI)图层：表示环境中所有PoI的初始数据量分布。
        # 同时返回一个字典 poi2uav_glb_obs4loc_obs_grid_dict，用于快速更新PoI图层。
        self.uav_glb_obs4loc_obs_pois, self.poi2uav_glb_obs4loc_obs_grid_dict = self.gen_glb_obs_pois(
            self.method_conf['uav_glb_obs4loc_obs_grid_size'])
     # 生成全局障碍物观测图层
    def gen_glb_obs_obsts(self, glb_obs_grid_size):
        # 创建一个指定大小的全零矩阵，用于表示障碍物图。
        glb_obs_obsts = np.zeros([glb_obs_grid_size, glb_obs_grid_size], dtype=np.float32)
        # 遍历新生成的栅格图的每一个像素点
        for i in range(glb_obs_grid_size):
            # 将当前像素点的坐标(i, j)映射回原始的、更精细的uav_cellset栅格坐标(cell_x, cell_y)。
             # (i + 0.5) / glb_obs_grid_size 是为了取栅格中心点进行映射，以减少误差。
            cell_x = int((i + 0.5) / glb_obs_grid_size * self.env_conf['uav_cellset_grid_size'])
            for j in range(glb_obs_grid_size):
                cell_y = int((j + 0.5) / glb_obs_grid_size * self.env_conf['uav_cellset_grid_size'])
                # 将(cell_x, cell_y)组合成字符串key，用于在uav_cellset中查询。
                cell_key = str(cell_x) + '_' + str(cell_y)
                # self.env.uav_cellset 是一个集合，存储了所有UAV可飞行的栅格单元ID。
                # 如果这个key在可飞行集合中，说明该位置不是障碍物。
                if cell_key in self.env.uav_cellset:
                     # 将该位置的像素值设为1，表示可通行。
                    glb_obs_obsts[i, j] = 1
        # 返回生成的障碍物图层。（注意：这里的命名是obsts，但值为1表示可通行，0表示障碍，这是一种常见的二值化表示）
        return glb_obs_obsts
    # 生成道路的全局栅格观测。
    def gen_glb_obs_roads(self, glb_obs_grid_size):
        # 创建一个指定大小的全零矩阵。
        glb_obs_roads = np.zeros([glb_obs_grid_size, glb_obs_grid_size], dtype=np.float32)
        # 遍历环境中所有包含道路的栅格单元ID 将其映射到全局观测网格，并置1。
        for roads_cell_id in self.env.roads_cellset:
            # 从ID中解析出原始的道路栅格坐标
            roads_cell_x = float(roads_cell_id.split('_')[0])
            roads_cell_y = float(roads_cell_id.split('_')[1])
            # 将原始道路栅格坐标映射到新的全局观测图坐标
            glb_obs_grid_x = int(
                (roads_cell_x + 0.5) / self.env_conf['roads_cellset_grid_size'] * glb_obs_grid_size)
            glb_obs_grid_y = int(
                (roads_cell_y + 0.5) / self.env_conf['roads_cellset_grid_size'] * glb_obs_grid_size)
            # 将对应位置的像素值设为1，表示这里有道路。
            glb_obs_roads[glb_obs_grid_x, glb_obs_grid_y] = 1
        return glb_obs_roads
    # 生成POI的全局栅格观测。
    def gen_glb_obs_pois(self, glb_obs_grid_size):
         # 创建一个指定大小的全零矩阵，用于存储PoI数据量。
        glb_obs_pois = np.zeros([glb_obs_grid_size, glb_obs_grid_size], dtype=np.float32)
         # 创建一个临时字典，用于存储每个PoI影响的全局观测栅格单元。
        poi2glb_obs_grid_dict_pre = {}
         # 遍历每个PoI及其覆盖的原始UAV栅格
        for poi_id in self.env.poi2cell_dict:
            poi2glb_obs_grid_dict_pre[poi_id] = set()
            for cell_id in self.env.poi2cell_dict[poi_id]:
                # 解析原始栅格坐标
                cell_x = float(cell_id.split('_')[0])
                cell_y = float(cell_id.split('_')[1])
                # 将原始栅格坐标映射到新的全局观测图坐标
                glb_obs_grid_x = int((cell_x + 0.5) / self.env_conf['uav_cellset_grid_size'] * glb_obs_grid_size)

                glb_obs_grid_y = int((cell_y + 0.5) / self.env_conf['uav_cellset_grid_size'] * glb_obs_grid_size)
                glb_obs_grid_id = str(glb_obs_grid_x) + '_' + str(glb_obs_grid_y)
                # 记录这个PoI影响了哪个新的全局观测栅格。
                poi2glb_obs_grid_dict_pre[poi_id].add(glb_obs_grid_id)
        # 创建最终的映射字典，用于快速更新PoI图层。
        poi2glb_obs_grid_dict = {}
        for poi_id in poi2glb_obs_grid_dict_pre:
            # 格式为 {poi_id: [[x1, x2, ...], [y1, y2, ...]]}，方便numpy的索引。
            poi2glb_obs_grid_dict[poi_id] = [[], []]
            for glb_obs_grid_id in poi2glb_obs_grid_dict_pre[poi_id]:
                glb_obs_grid_x = int(glb_obs_grid_id.split('_')[0])
                glb_obs_grid_y = int(glb_obs_grid_id.split('_')[1])
                poi2glb_obs_grid_dict[poi_id][0].append(glb_obs_grid_x)
                poi2glb_obs_grid_dict[poi_id][1].append(glb_obs_grid_y)
        # 遍历映射字典，填充PoI数据量图层。
        for poi_id in poi2glb_obs_grid_dict:
            # 使用高级索引，一次性给所有受该PoI影响的栅格增加数据量。
            # 数据量需要进行归一化处理。
            glb_obs_pois[poi2glb_obs_grid_dict[poi_id][0], poi2glb_obs_grid_dict[poi_id][1]] += \
                self.env.poi2coordxy_value_dict[poi_id]['value'] / self.env_conf['poi_value_max']
        return glb_obs_pois, poi2glb_obs_grid_dict
    # 重置当前POI全局观测为初始状态。
    def reset(self):
         # 在每个episode开始时调用，重置动态变化的观测。
        # PoI图层是动态的，因为数据会被采集，所以需要重置为初始状态。
        self.cur_uav_glb_obs4loc_obs_pois = copy.deepcopy(self.uav_glb_obs4loc_obs_pois)
    # 每步更新POI全局观测：根据POI值的变化，减少对应网格的POI值（归一化）。
    def step(self):
        # 在环境的每一步之后调用，用于更新动态变化的观测。
        # 计算上一步到这一步PoI数据量的变化量。
        poi_delta_value_array = self.env.poi_last_value_array - self.env.poi_cur_value_array
         # 遍历所有数据量发生变化的PoI
        for poi_id in np.nonzero(poi_delta_value_array)[0]:
            # 使用预先计算好的映射字典，快速更新PoI图层。
            # 从对应的栅格中减去被采集的数据量（同样进行归一化）。
            self.cur_uav_glb_obs4loc_obs_pois[
                self.poi2uav_glb_obs4loc_obs_grid_dict[poi_id][0], self.poi2uav_glb_obs4loc_obs_grid_dict[poi_id][1]] -= \
                poi_delta_value_array[poi_id] / self.env_conf['poi_value_max']
    # 将实际坐标pos映射到全局观测网格的格点坐标。
    def pos2grid_xy(self, pos, glb_obs_grid_size):
        # 工具函数：将连续的物理坐标转换为离散的栅格坐标。
        # pos: 一个包含(x, y)坐标的元组或列表。
        # glb_obs_grid_size: 目标栅格图的大小。
        # 将x坐标按比例映射到栅格的x索引。
        grid_x = int(pos[0] / self.dataset_conf['coordx_max'] * glb_obs_grid_size)
        grid_y = int(pos[1] / self.dataset_conf['coordy_max'] * glb_obs_grid_size)
        grid_xy = (grid_x, grid_y)
        return grid_xy
    # 从全局观测中裁剪出以center_grid_xy为中心的局部观测区域（loc_obs_shape×loc_obs_shape）。
    def glb_obs2loc_obs(self, glb_obs, center_grid_xy, loc_obs_shape):
        # 工具函数：从全局观测图(glb_obs)中，以center_grid_xy为中心，裁剪出指定大小(loc_obs_shape)的局部观测图。
        
        obs_channel_num = glb_obs.shape[0]  # 观测的通道数
        glb_obs_shape = glb_obs.shape[1]    # 全局观测图的大小
        # 创建一个用于存放局部观测的全零矩阵
        loc_obs = np.zeros([obs_channel_num, loc_obs_shape, loc_obs_shape], dtype=np.float32)

        half_loc_obs_shape = int(loc_obs_shape / 2)  # 局部观测大小的一半
        # 计算在全局观测图(Source)中需要裁剪的区域的边界。
        glb_obs_x_min = center_grid_xy[0] - half_loc_obs_shape
        glb_obs_y_min = center_grid_xy[1] - half_loc_obs_shape
        glb_obs_x_max = glb_obs_x_min + loc_obs_shape
        glb_obs_y_max = glb_obs_y_min + loc_obs_shape
        # 使用np.clip确保所有边界索引都在有效范围内，防止越界。
        # 这一部分是处理当UAV在地图边缘时，其视野会超出地图范围的情况。
        # 裁剪后的局部视图中，超出地图的部分将保持为0。
        glb_obs_x_min = np.clip(glb_obs_x_min, 0, glb_obs_shape - 1)
        glb_obs_y_min = np.clip(glb_obs_y_min, 0, glb_obs_shape - 1)
        glb_obs_x_max = np.clip(glb_obs_x_max, 1, glb_obs_shape)
        glb_obs_y_max = np.clip(glb_obs_y_max, 1, glb_obs_shape)
         # 计算在局部观测图(Destination)中需要粘贴的区域的边界。
        loc_obs_x_min = half_loc_obs_shape - center_grid_xy[0]
        loc_obs_y_min = half_loc_obs_shape - center_grid_xy[1]
        # 根据裁剪后的全局边界，计算局部观测中对应的粘贴区域。
        loc_obs_x_min = np.clip(loc_obs_x_min, 0, loc_obs_shape - 1)
        loc_obs_y_min = np.clip(loc_obs_y_min, 0, loc_obs_shape - 1)

        loc_obs_x_max = loc_obs_x_min + glb_obs_x_max - glb_obs_x_min
        loc_obs_y_max = loc_obs_y_min + glb_obs_y_max - glb_obs_y_min
        loc_obs_x_max = np.clip(loc_obs_x_max, 1, loc_obs_shape)
        loc_obs_y_max = np.clip(loc_obs_y_max, 1, loc_obs_shape)
        # 核心步骤：将全局图中计算出的源区域，复制到局部图中计算出的目标区域。
        # 这段代码的写法有些复杂，本质上是numpy的切片操作，将一个数组的子块复制到另一个数组的子块。
        loc_obs[:, loc_obs_x_min:loc_obs_x_max, loc_obs_y_min:loc_obs_y_max] = glb_obs[:, glb_obs_x_min:glb_obs_x_max,
                                                                               glb_obs_y_min:glb_obs_y_max]
        return loc_obs
    # 生成UGV的图神经网络观测，包括节点特征、邻居信息、掩码、坐标等。
    def gen_ugv_obs_gnn(self, ugv_id):
        # 为指定的UGV生成用于GNN（图神经网络）的观测。
        # 这是整个项目的核心观测生成逻辑之一。
        # 获取UGV对象
        ugv = self.env.UGV_UAVs_Group_list[ugv_id].ugv
        # 1. 节点特征矩阵 (obs_X_B_u)，停靠点网络特征矩阵，包含每个停靠点的归一化坐标和归一化数据量。
        # 复制UGV的初始观测矩阵，这是一个[停靠点数, 3]的矩阵
        obs_X_B_u = copy.deepcopy(ugv.obs_X_B_u)
        # 对特征进行归一化，这是神经网络的常规操作。
        obs_X_B_u[:, 0] /= self.dataset_conf['coordx_max']   # 归一化x坐标
        obs_X_B_u[:, 1] /= self.dataset_conf['coordy_max']   # 归一化y坐标
        obs_X_B_u[:, 2] /= self.env.stop_max_value   # 归一化数据量
         # 2. 当前UGV位置信息
        obs_u_stopid = ugv.cur_stop_id    # 获取当前停靠点ID
        # 创建一个独热编码(one-hot)向量，表示当前UGV在哪个停靠点。
        obs_u_stopid_vector = np.zeros(self.env.stop_num, dtype=np.float32)
        # 3. 邻居UGV位置信息，其他 UGV 所在停靠点的聚合向量。
        obs_neighbor_stopids_vector = np.zeros(self.env.stop_num, dtype=np.float32)
        obs_u_stopid_vector[obs_u_stopid] = 1
        obs_neighbor_uids = [] # 邻居UGV的ID列表
        obs_neighbor_stopids = [] # 邻居UGV所在的停靠点ID列表
        # 遍历所有UGV
        for UGV_UAVs_Group_id in range(self.env_conf['UGV_UAVs_Group_num']):
            if UGV_UAVs_Group_id != ugv_id: # 如果不是自己
                ugv_prime = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].ugv
                obs_neighbor_uids.append(UGV_UAVs_Group_id)
                obs_neighbor_stopids.append(ugv_prime.cur_stop_id)
                # 在邻居位置向量的对应位置上加1，记录邻居UGV的位置。
                obs_neighbor_stopids_vector[ugv_prime.cur_stop_id] += 1
        obs_neighbor_uids = np.array(obs_neighbor_uids, dtype=np.int)
        obs_neighbor_stopids = np.array(obs_neighbor_stopids, dtype=np.int)
        # 4. 结构相关性特征 (obs_S_u)，这是MC-GCN的核心输入之一。基于当前 UGV 位置、其他 UGV 位置和停靠点之间的pre_S_Matrix计算
        # 对应论文Eq. (18a): s_hat = s(self, b) - mean(s(neighbors, b))
        # self.env.pre_S_Matrix[:, obs_u_stopid] 是当前UGV到所有停靠点的结构相关性。
        # np.mean(self.env.pre_S_Matrix[:, obs_neighbor_stopids], axis=1) 是所有邻居UGV到所有停靠点的平均结构相关性。
        # 两者相减，得到一个考虑了邻居位置的、修正后的结构相关性特征。
        obs_S_u = self.env.pre_S_Matrix[:, obs_u_stopid] - np.mean(self.env.pre_S_Matrix[:, obs_neighbor_stopids],
                                                                   axis=1)
       # 5. 停靠点网络的拉普拉斯矩阵，用于图卷积
        obs_LMatrix = self.env.stops_net_LaplacianMatrix
       # 6. 动作掩码 (obs_action_mask)
        # 从环境中获取当前停靠点可行的动作掩码
        obs_action_mask = self.env.ugv_move_mask_Matrix[ugv.cur_stop_id]
        # 7. 当前UGV的几何特征 (obs_u_x)，用于E-Comm通信模块
        # 获取当前UGV所在停靠点的坐标，并归一化。
        obs_u_x = np.array(self.env.stops_net_dict[ugv.cur_stop_id]['coordxy'], dtype=np.float32)
        obs_u_x[0] /= self.dataset_conf['coordx_max']
        obs_u_x[1] /= self.dataset_conf['coordy_max']
         # 返回所有为UGV生成的观测数据：停靠点网络特征矩阵，结构相关性特征，邻居id信息，当前UGV所在停靠点的独热编码，邻居所在停靠点的聚合向量（one-hot向量之和），停靠点网络的拉普拉斯矩阵，UGV可执行动作掩码，当前 UGV 所在停靠点的归一化坐标 (用于 E-Comm 的几何特征)。
        return obs_X_B_u, obs_S_u, obs_neighbor_uids, obs_u_stopid_vector, obs_neighbor_stopids_vector, obs_LMatrix, obs_action_mask, obs_u_x
    # 为指定的UAV生成局部观测图。
    def gen_uav_obs(self, ugv_id, uav_id):
        # gen uav_loc_obs
        # 1. 创建一个多通道的全局观测图的空模板
        # 通道数由配置'uav_loc_obs_channel_num'决定，通常是5。
        uav_glb_obs4loc_obs = np.zeros(
            [self.method_conf['uav_loc_obs_channel_num'], self.method_conf['uav_glb_obs4loc_obs_grid_size'],
             self.method_conf['uav_glb_obs4loc_obs_grid_size']], dtype=np.float32)
        # 2. 填充各个通道
        # 通道0：障碍物/可通行区域图层
        uav_glb_obs4loc_obs[0] = copy.deepcopy(self.uav_glb_obs4loc_obs_obsts)
        # 通道1：道路图层
        uav_glb_obs4loc_obs[1] = copy.deepcopy(self.uav_glb_obs4loc_obs_roads)
        # 通道2：PoI数据量图层 (这是动态变化的)
        uav_glb_obs4loc_obs[2] = copy.deepcopy(self.cur_uav_glb_obs4loc_obs_pois)

         # 遍历所有UGV-UAV群组，填充UAV位置和能量信息
        for UGV_UAVs_Group_id in range(self.env_conf['UGV_UAVs_Group_num']):
             # 获取特定UAV的位置和能量
            uav_pos = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id].final_pos
            uav_energy = self.env.UGV_UAVs_Group_list[UGV_UAVs_Group_id].uav_list[uav_id].final_energy
             # 将其物理坐标转换为栅格坐标
            uav_grid_xy = self.pos2grid_xy(uav_pos, self.method_conf['uav_glb_obs4loc_obs_grid_size'])
            # 通道3：其他同伴UAV的位置和能量
            # 如果是其他群组中的同编号UAV
            if UGV_UAVs_Group_id != ugv_id:
                # 在对应栅格位置上记录其归一化的能量值。
                uav_glb_obs4loc_obs[3][uav_grid_xy[0], uav_grid_xy[1]] = uav_energy / self.env_conf['uav_init_energy']
            # 通道4：自身UAV的位置和能量
            else:
                uav_glb_obs4loc_obs[4][uav_grid_xy[0], uav_grid_xy[1]] = uav_energy / self.env_conf['uav_init_energy']
        # 3. 从全局观测图中裁剪出局部观测
        # 获取当前要生成观测的UAV的中心栅格坐标。
        center_grid_xy = self.pos2grid_xy(
            self.env.UGV_UAVs_Group_list[ugv_id].uav_list[uav_id].final_pos,
            self.method_conf['uav_glb_obs4loc_obs_grid_size'])
         # 调用工具函数，从多通道的全局图中裁剪出以UAV为中心的局部视图。
        uav_loc_obs = self.glb_obs2loc_obs(uav_glb_obs4loc_obs, center_grid_xy, self.method_conf['uav_loc_obs_shape'])
        # 返回最终生成的UAV局部观测图，它将作为CNN的输入。
        return uav_loc_obs
       
       # 创建一个多通道的全局观测图 (uav_glb_obs4loc_obs)，通道包括：障碍物、道路、当前 PoI 数据量、其他 UAV 位置和能量、自身 UAV 位置和能量。
       # 从该全局观测图中，以当前 UAV 位置为中心，裁剪出一个固定大小 (uav_loc_obs_shape) 的局部观测图 (uav_loc_obs)。