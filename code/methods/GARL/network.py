from methods.distributions import *
from methods.net_tools import *

# MC-GCN: 在 network.py 中的 MC_GCN_Layer 和 MC_GCN 类实现，用于从 UGV 的局部观测中提取停靠点网络的特征，考虑了自身 UGV 和其他 UGV 的相对位置影响，以实现更智能的探索。
# E-Comm: 在 network.py 中的 E_Comm_Layer 和 E_Comm 类实现，用于 UGV 之间的通信。 它通过分离非几何特征和几何特征（坐标）的处理，并利用相对几何信息进行消息聚合和目标更新，实现了对 UGV群体几何形状变化的等变性。

# MC_GCN_Layer: 实现多中心图卷积网络（Multi-Center GCN）的单层逻辑。用于提取 UGV 对停靠点网络的空间特征。
class MC_GCN_Layer(nn.Module):
    def __init__(self):
         # 构造函数，在创建实例时初始化网络层。
        super(MC_GCN_Layer, self).__init__()
        # 读取配置
        self.method_conf = get_global_dict_value('method_conf')
        # 获取停靠点特征的隐藏层维度
        self.stop_hidden_size = self.method_conf['stop_hidden_size']
        # 定义一个权重初始化函数，使用正交初始化，偏置设为0。
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0))
        # 定义两个线性层（全连接层），并用上面定义的 init_ 函数进行初始化。
        self.linear_F = init_(nn.Linear(self.stop_hidden_size, self.stop_hidden_size))
        self.linear_1 = init_(nn.Linear(self.stop_hidden_size, self.stop_hidden_size))
        # 定义激活函数和归一化函数，方便在 forward 方法中调用。
        self.my_Sigmoid = nn.Sigmoid()
        self.my_softmax = nn.Softmax(dim=-1)    # 沿最后一个维度进行 Softmax
        self.my_relu = nn.ReLU()

    def forward(self, H_B_u_s, obs_S_u_s, obs_u_stopid_vector_s, obs_neighbor_stopids_vector_s, obs_LMatrix_s):
        # 前向传播函数，定义了该层的计算逻辑。
        # H_B_u_s: 输入的节点特征矩阵，形状为 [批大小, 停靠点数量, 隐藏层维度]
        # obs_S_u_s: 结构相关性特征，形状为 [批大小, 停靠点数量]
        # obs_u_stopid_vector_s: 当前UGV位置的独热编码，形状为 [批大小, 停靠点数量]
        # obs_neighbor_stopids_vector_s: 邻居UGV位置的聚合向量，形状为 [批大小, 停靠点数量]
        # obs_LMatrix_s: 图的拉普拉斯矩阵，形状为 [批大小, 停靠点数量, 停靠点数量]
        
        # 获取输入的维度信息
        BatchSize, stop_num, stop_hidden_size = H_B_u_s.shape
        # --- 计算节点相关性特征 F_u_s (对应论文 Eq. 21a, 21b) ---
        # 1. 对输入的节点特征进行线性变换
        obs_H_B_u_s_prime_F = self.linear_F(H_B_u_s.view(BatchSize * stop_num, stop_hidden_size)).view(BatchSize,
                                                                                                       stop_num,
                                                                                                       stop_hidden_size)
       # 2. 计算多中心整合特征 MC_integrated_h_B_u_s
        # (自身UGV所在节点的特征) - (所有邻居UGV所在节点的平均特征)
        # torch.mul(...) 实现了广播乘法， obs_u_stopid_vector_s.unsqueeze(-1) 将其从 [B, N] 扩展到 [B, N, 1]，从而选中自身UGV所在节点的特征。
        MC_integrated_h_B_u_s = torch.sum(
            torch.mul(H_B_u_s, obs_u_stopid_vector_s.unsqueeze(dim=-1).expand(BatchSize, stop_num, stop_hidden_size)),
            dim=1) - torch.mul(torch.sum(torch.mul(H_B_u_s,
                                                   obs_neighbor_stopids_vector_s.unsqueeze(dim=-1).expand(BatchSize,
                                                                                                          stop_num,
                                                                                                          stop_hidden_size)),
                                         dim=1),
                               (1 / torch.sum(obs_neighbor_stopids_vector_s, dim=1)).unsqueeze(dim=-1).expand(BatchSize,
                                                                                                              stop_hidden_size))
         # 3. 计算节点相关性 F_u_s
        # torch.bmm 是批量矩阵乘法。这里计算所有节点特征与多中心整合特征的点积，得到每个节点相对于这个“中心”的注意力分数。
        F_u_s = torch.bmm(obs_H_B_u_s_prime_F, MC_integrated_h_B_u_s.unsqueeze(dim=-1)).squeeze(dim=-1)


        # --- 计算最终的注意力权重 C_u_s (对应论文 Eq. 21c) ---
        # 将结构相关性(S_u)和节点相关性(F_u)结合，并通过Softmax得到最终的注意力权重。
        # Sigmoid将两个特征都映射到 (0,1) 范围。
        C_u_s = self.my_softmax(torch.mul(self.my_Sigmoid(obs_S_u_s), self.my_Sigmoid(F_u_s)))
        # --- 执行图卷积 (对应论文 Eq. 22) ---
        # 1. 对输入的节点特征进行另一次线性变换，准备用于聚合。
        obs_H_B_u_s_prime_1 = self.linear_1(H_B_u_s.view(BatchSize * stop_num, stop_hidden_size)).view(BatchSize,
                                                                                                       stop_num,
                                                                                                       stop_hidden_size)
        # 2. 核心图卷积步骤
        # (C_u_s * L) @ H'_1
        # C_u_s 作为一个逐节点的权重，乘到拉普拉斯矩阵 L 上，形成加权的拉普拉斯矩阵。
        # 然后用这个加权拉普拉斯矩阵与变换后的节点特征 H'_1 相乘，实现信息的聚合。
        H_B_u_s_prime = self.my_relu(
            torch.bmm(torch.mul(C_u_s.unsqueeze(dim=-1).expand(BatchSize, stop_num, stop_num), obs_LMatrix_s),
                      obs_H_B_u_s_prime_1))
       # 返回经过一层MC-GCN处理后的新节点特征。
        return H_B_u_s_prime

# MC_GCN: 将多个 MC_GCN_Layer 堆叠起来，构成完整的 MC-GCN模块，用于提取 UGV 对停靠点网络的空间特征。
class MC_GCN(nn.Module):
    def __init__(self):
        super(MC_GCN, self).__init__()
        self.method_conf = get_global_dict_value('method_conf')
        self.stop_size = self.method_conf['stop_size']  # 原始停靠点特征维度 (x, y, data)
        self.stop_hidden_size = self.method_conf['stop_hidden_size']  # GCN隐藏层维度
        self.layer_num = self.method_conf['GNN_layer_num']   # GCN层数
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0))
         # 初始线性层，将原始特征映射到隐藏层维度。
        self.linear_init = init_(nn.Linear(self.stop_size, self.stop_hidden_size))
        # 创建一个模块列表，用于存放多个MC_GCN_Layer实例。
        self.gcn_layers = nn.ModuleList()
        for _ in range(self.layer_num):
            self.gcn_layers.append(MC_GCN_Layer())
        # 最后的读出层(Readout)，将所有GCN层的输出拼接后，映射成最终的特征。
        # (self.layer_num + 1) 是因为包含了初始输入层和所有GCN层的输出。
        self.linear_H = init_(nn.Linear(self.stop_hidden_size * (self.layer_num + 1), 1))
        self.my_relu = nn.ReLU()

    def forward(self, obs_X_B_u_s, obs_S_u_s, obs_u_stopid_vector_s, obs_neighbor_stopids_vector_s, obs_LMatrix_s):
        # 完整MC-GCN模块的前向传播。
        BatchSize, stop_num, stop_obs_size = obs_X_B_u_s.shape
        # 用于存储每一层输出的列表
        H_B_u_s_list = []
        # 1. 初始特征映射
        H_B_u_s = self.linear_init(obs_X_B_u_s.view(BatchSize * stop_num, stop_obs_size)).view(BatchSize, stop_num,
                                                                                               self.stop_hidden_size)
        H_B_u_s_list.append(H_B_u_s)
         # 2. 堆叠GCN层
        for layer_id in range(self.layer_num):
            H_B_u_s = self.gcn_layers[layer_id](H_B_u_s, obs_S_u_s, obs_u_stopid_vector_s,
                                                obs_neighbor_stopids_vector_s, obs_LMatrix_s)
            H_B_u_s_list.append(H_B_u_s)
        # 3. Readout阶段 (对应论文 Eq. 23 的思想) 从GCN的最后一层提取出特定于UGV的特征表示，供后续的动作决策使用。
        # 将所有层的输出特征在最后一个维度上拼接起来。
        integrated_H_B_u_s = torch.cat(H_B_u_s_list, dim=2)
        # 通过一个线性层和ReLU激活函数，将拼接后的高维特征映射为最终的输出特征 h_tilde_s。
        # 输出的形状是 [批大小, 停靠点数量]，可以看作是每个停靠点对于当前UGV的一个价值或重要性评分。
        h_tilde_s = self.my_relu(
            self.linear_H(integrated_H_B_u_s.view(BatchSize * stop_num, -1)).view(BatchSize, stop_num))
        return h_tilde_s

# 实现等变通信机制（Equivariant Communication）的单层逻辑。 实现UGV之间的通信，融合了邻居的非几何特征和几何信息。
# 分为不变部分（特征聚合）和等变部分（几何信息更新），保证了通信机制对群体几何变化的等变性。
class E_Comm_Layer(nn.Module):
    def __init__(self, ugv_hidden_size):
        super(E_Comm_Layer, self).__init__()
        # 读取全局方法配置，保存UGV隐藏特征的维度。
        self.method_conf = get_global_dict_value('method_conf')
        self.ugv_hidden_size = ugv_hidden_size
        # 定义一个初始化函数，使用正交初始化权重，偏置为0。
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0))
        # 定义三层全连接层
        # linear_e：对邻居的隐藏特征做线性变换。
        self.linear_e = init_(nn.Linear(self.ugv_hidden_size, self.ugv_hidden_size))
        # linear_h：用于融合自身和邻居信息。
        self.linear_h = init_(nn.Linear(self.ugv_hidden_size * 2, self.ugv_hidden_size))
        # linear_m：用于生成消息权重。
        self.linear_m = init_(nn.Linear(self.ugv_hidden_size, 1))
        # 定义各种线性层和激活函数，便于后续forward调用。
        self.my_softmax = nn.Softmax(dim=-1)
        self.my_relu = nn.ReLU()
        self.my_Sigmoid = nn.Sigmoid()
        self.my_Tanh = nn.Tanh()
    # 前向传播：处理UGV之间的消息聚合，分为不变部分和等变部分，最后输出更新后的特征和几何信息。
    # h_u_s: 当前UGV的非几何特征, 形状 [批大小, 隐藏层维度] ， g_u_s: 当前UGV的几何特征(坐标), 形状 [批大小, 2]
    #  msg_H_neighbor_s: 邻居UGV的非几何特征, 形状 [批大小, 邻居数, 隐藏层维度]，msg_G_neighbor_s:邻居UGV的几何特征(坐标), 形状 [批大小, 邻居数, 2]
    def forward(self, h_u_s, g_u_s, msg_H_neighbor_s, msg_G_neighbor_s):
        # 获取批量大小、邻居数量、特征维度等信息。
        BatchSize, neighbor_num, ugv_hidden_size = msg_H_neighbor_s.shape
        _, _, ugv_geo_hidden_size = msg_G_neighbor_s.shape
         # --- 不变消息聚合阶段 (Invariant Message Aggregation) ---
        # 1. 计算相对几何特征 R_u_s (对应论文 Eq. 25)
        # g_u_s (自身几何特征) - msg_G_neighbor_s (邻居几何特征)，几何特征差（如坐标），得到相对位置向量。这是为了保持几何不变性，因为只关心相对位置。
        R_u_s = g_u_s.unsqueeze(dim=1).expand(BatchSize, neighbor_num, ugv_geo_hidden_size) - msg_G_neighbor_s + 1e-5
        # 2. 归一化相对位置向量，对 R_u_s 进行归一化得到 R_u_s_caret。只保留方向信息。
        R_u_s_caret = F.normalize(R_u_s, dim=2)
        # 3. 计算注意力权重 Alpha_u_s (对应论文 Eq. 26 的一种简化实现)，基于归一化后的相对几何特征的第一个维度除以原始相对几何特征的第一个维度，并通过 Softmax。
        # 通过对所有邻居的距离进行softmax操作，得到每个邻居消息的重要性权重，距离越近的邻居权重越大。
        Alpha_u_s = self.my_softmax(R_u_s_caret[:, :, 0] / R_u_s[:, :, 0])
        # 4. 对邻居的非几何特征msg_H_neighbor_s经过线性变换和Relu，得到消息 M_neighbor_s (对应论文 Eq. 27a)
        M_neighbor_s = self.my_relu(
            self.linear_e(msg_H_neighbor_s.contiguous().view(BatchSize * neighbor_num, -1)).view(BatchSize, neighbor_num, -1))
        # 5. 使用注意力权重对消息进行加权求和，得到聚合后的消息 (对应论文 Eq. 27b)
        integrated_M_neighbor_s = torch.sum(
            torch.mul(Alpha_u_s.unsqueeze(dim=2).expand(BatchSize, neighbor_num, ugv_hidden_size), M_neighbor_s), dim=1)
        # 6. 更新非几何特征 h_u_s_prime (对应论文 Eq. 27c)
        # 将自身旧的非几何特征与聚合消息拼接，通过线性层和ReLU得到新的非几何特征。
        h_u_s_prime = self.my_relu(self.linear_h(torch.cat([h_u_s, integrated_M_neighbor_s], dim=1)))
        # 这一系列步骤实现了高效的消息传递和特征更新，使得UGVs可以根据环境的变化动态调整自己的行为策略。

        # --- 等变目标更新阶段 (Equivariant Target Updating) ---
        # 1. 计算几何特征的更新量 g_u_s_tilde (对应论文 Eq. 28)
        # 这是一个复杂的加权和，权重由消息M、注意力Alpha共同决定，方向由归一化的相对位置向量R_u_s_caret提供。
        # 物理意义上类似一个“合力”，把UGV推向一个远离邻居的方向。
        
        # 先对邻居消息特征做线性变换和Sigmoid，得到权重。再与注意力权重相乘，扩展到几何特征维度。与归一化的几何差向量逐元素相乘，再在邻居维度求和。最后用Tanh激活，得到几何特征的增量。
        g_u_s_tilde = self.my_Tanh(torch.sum(torch.mul(torch.mul(self.my_Sigmoid(
            self.linear_m(M_neighbor_s.view(BatchSize * neighbor_num, -1)).view(BatchSize, neighbor_num)),
            Alpha_u_s).unsqueeze(dim=2).expand(BatchSize,
                                               neighbor_num,
                                               ugv_geo_hidden_size),
                                                       R_u_s_caret), dim=1))
        # 2. 更新几何特征 g_u_s_prime (对应论文 Eq. 29)
        # 将更新量乘以一个缩放因子，加到旧的几何特征上。 用增量更新自身的几何特征，g_u_s_tilde_factor 控制更新幅度。
        g_u_s_prime = g_u_s + g_u_s_tilde * self.method_conf['g_u_s_tilde_factor']
        # 返回更新后的隐藏特征(非几何特征)和几何特征。
        return h_u_s_prime, g_u_s_prime

# E_Comm: 将多个 E_Comm_Layer 堆叠起来，构成完整的 E-Comm 模块，用于 UGV 之间的协作通信。
# 每一层都能聚合邻居信息并更新自身特征，最后整合所有层的输出，得到最终的高层特征表示。
class E_Comm(nn.Module):
    # 初始化多层通信层和若干线性层。
    def __init__(self, stop_num):
        super(E_Comm, self).__init__()
        self.method_conf = get_global_dict_value('method_conf')
        # stop_num：停靠点数量，作为隐藏特征维度。
        self.stop_num = stop_num  
        self.ugv_hidden_size = self.stop_num
        # layer_num：通信层数，从配置中读取。
        self.layer_num = self.method_conf['Comm_layer_num']
        # 定义初始化函数，正交初始化权重，偏置为0。
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0))
        # 创建一个模块列表，用于存放多个E_Comm_Layer实例。多层通信层，每层都是 E_Comm_Layer，层数为 layer_num。
        self.comm_layers = nn.ModuleList()
        for _ in range(self.layer_num):
            self.comm_layers.append(E_Comm_Layer(self.ugv_hidden_size))
        #  定义Readout阶段所需的线性层，用于后续多层特征的整合和输出：
        # linear_inte_H：整合所有层的隐藏特征（非几何特征）。
        self.linear_inte_H = init_(nn.Linear(self.ugv_hidden_size * (self.layer_num + 1), self.ugv_hidden_size))
        # linear_inte_G：整合所有层的几何特征。
        self.linear_inte_G = init_(nn.Linear(2 * (self.layer_num + 1), 2))
        # linear_z：处理坐标特征。
        self.linear_z = init_(nn.Linear(2, 2))
        # linear_u：最终特征融合。
        self.linear_u = init_(nn.Linear(self.ugv_hidden_size + self.stop_num, self.ugv_hidden_size))
        # 定义常用激活函数。
        self.my_relu = nn.ReLU()
        self.my_softmax = nn.Softmax(dim=-1)
    # 调用指定层的通信操作。 
    def comm_with_neighbors(self, comm_id, h_u_s, g_u_s, msg_H_neighbor_s, msg_G_neighbor_s):
        # 外部调用接口，执行指定ID的通信层->调用第 comm_id 层的通信操作，输入自身和邻居的特征，输出更新后的特征。
        h_u_s_prime, g_u_s_prime = self.comm_layers[comm_id](h_u_s, g_u_s, msg_H_neighbor_s, msg_G_neighbor_s)
        return h_u_s_prime, g_u_s_prime
    # 对所有通信层的输出做整合，生成最终的特征向量。-->将所有层的隐藏特征和几何特征在层数维度上拼接（flatten），通过线性层和ReLU整合成最终特征。
    def readout(self, obs_X_B_u_s, H_u_s, G_u_s):
        # E-Comm的Readout阶段，将多层通信的输出整合成最终特征。
        # H_u_s: 所有通信层的非几何特征列表, 形状 [批大小, 层数+1, 隐藏维度]
        # G_u_s: 所有通信层的几何特征列表, 形状 [批大小, 层数+1, 2]
        BatchSize, item_num, ugv_hidden_size = H_u_s.shape
        # 1. 整合多层的非几何特征
        integrated_H_u_s = self.my_relu(self.linear_inte_H(H_u_s.view(BatchSize, -1)))
        # 2. 整合多层的几何特征
        integrated_G_u_s = self.my_relu(self.linear_inte_G(G_u_s.view(BatchSize, -1)))
    
        # 3. z_u_s ((对应论文 Eq. 30a)​) 计算了整合后的几何特征 integrated_G_u_s 与停靠点网络中所有停靠点的坐标（取 obs_X_B_u_s 的前两维，即坐标）之间的关系，反映了 UGV 对所有停靠点的偏好。
        # 取观测的前两个特征（通常是坐标），通过线性层处理后，与整合后的几何特征做批量矩阵乘法（bmm），再softmax归一化，得到z特征。
        z_u_s = self.my_softmax(torch.bmm(
            self.linear_z(obs_X_B_u_s[:, :, :2].view(BatchSize * self.stop_num, 2)).view(BatchSize, self.stop_num, 2),
            integrated_G_u_s.unsqueeze(dim=2)).squeeze(dim=2))
        #  4. 得到最终的输出特征 (对应论文 Eq. 30b)
        # 将整合后的隐藏特征和z特征拼接，通过线性层和ReLU，得到最终用于决策的输出特征。
        readout_u_s = self.my_relu(self.linear_u(torch.cat([integrated_H_u_s, z_u_s], dim=1)))
        return readout_u_s
    # 前向传播：依次通过每一层通信，收集所有层的输出，最后整合输出最终特征。输入为观测、初始特征、坐标、邻居特征等。
    def forward(self, obs_X_B_u_s, h_tilde_s, obs_u_x_s, msg_H_neighbor_ls_s, msg_G_neighbor_ls_s):
        # 完整的E-Comm前向传播过程（在PPO更新时使用）
        # 初始化特征列表，将初始特征加入列表。
        H_u_s_list = [] # 存储各层非几何特征
        G_u_s_list = [] # 存储各层几何特征
        h_u_s = h_tilde_s # 初始非几何特征来自MC-GCN的输出
        g_u_s = obs_u_x_s # 初始几何特征是UGV的当前坐标
        H_u_s_list.append(h_u_s)
        G_u_s_list.append(g_u_s)
        # 循环执行多层通信，依次通过每一层通信，更新自身特征和几何特征，并将每层的输出加入列表。
        for comm_id in range(self.layer_num):
            h_u_s, g_u_s = self.comm_with_neighbors(comm_id, h_u_s, g_u_s, msg_H_neighbor_ls_s[:, comm_id],
                                                    msg_G_neighbor_ls_s[:, comm_id])
            H_u_s_list.append(h_u_s)
            G_u_s_list.append(g_u_s)
        # 将所有层的特征堆叠，形成 [Batch, 层数+1, hidden] 的张量。
        H_u_s = torch.stack(H_u_s_list, dim=1)
        G_u_s = torch.stack(G_u_s_list, dim=1)
        # 调用readout方法，整合所有层的特征，输出最终特征。
        readout_u_s = self.readout(obs_X_B_u_s, H_u_s, G_u_s)
        return readout_u_s

# UGV_Network: 整合了 MC_GCN 和 E_Comm，构成了 UGV 的策略网络（Actor）和价值网络（Critic）。
class UGV_Network(nn.Module):
    # 包含MC-GCN特征提取、E-Comm通信、动作分布生成器、Critic线性层。
    def __init__(self, stop_num):
        super(UGV_Network, self).__init__()
        # 读取全局配置（数据集、环境、方法、日志）。
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        # 保存停靠点数量（即图的节点数），作为后续网络的输入维度。
        self.stop_num = stop_num
        # 定义初始化函数，正交初始化权重，偏置为0。
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0))
        self.gcn_variant = MC_GCN()  # 实例化MC-GCN模块，用于提取停靠点网络的空间特征。
        self.comm_variant = E_Comm(self.stop_num)     # 实例化E-Comm模块，用于UGV之间的多层通信与特征融合。
        # 实例化动作分布模块。UGV的动作是离散的，包含选择停靠点(stop_num个选项)和操作(2个选项：移动/等待)，所以用MultiCategorical。
        self.distribution = MultiCategorical_Generator(self.stop_num, [self.stop_num, 2])
        # Critic网络：一个线性层，从最终特征输出一个标量（价值估计）。
        self.critic_linear = init_(nn.Linear(self.stop_num, 1))
    # 从局部观测中提取特征。 输入为局部观测（节点特征、结构特征、邻居信息、拉普拉斯矩阵）。调用MC-GCN，输出每个停靠点的高维特征（h_tilde_s）。
    def extract_feature_s_from_loc_obs_s(self, obs_X_B_u_s, obs_S_u_s, obs_u_stopid_vector_s,
                                         obs_neighbor_stopids_vector_s, obs_LMatrix_s):
         # 步骤1：只执行MC-GCN，提取初始的非几何特征 h_tilde_s。
         # 这个方法在subp.py中被调用，用于在执行E-Comm通信前准备好输入。
        h_tilde_s = self.gcn_variant(obs_X_B_u_s, obs_S_u_s, obs_u_stopid_vector_s, obs_neighbor_stopids_vector_s,
                                     obs_LMatrix_s)
        return h_tilde_s
    # 生成动作、动作概率和状态价值。 # 这个方法在subp.py中被调用，在完成E-Comm通信后进行决策。
    # 输入为观测、特征、动作掩码。
    def get_action_s(self, obs_X_B_u_s, H_u_s, G_u_s, obs_action_mask_s):
        # 通过E-Comm的readout方法整合特征，得到actor_feature_s。
        actor_feature_s = self.comm_variant.readout(obs_X_B_u_s, H_u_s, G_u_s)
        #  从最终特征用Critic线性层计算状态价值value_s。
        value_s = self.critic_linear(actor_feature_s)
        # 用动作分布生成器生成分布实例
        distribution_instance_s = self.distribution(actor_feature_s, obs_action_mask_s)
        # 从分布中采样一个动作action_s
        action_s = distribution_instance_s.sample()
        # 计算动作的对数概率action_log_prob_s
        action_log_prob_s = distribution_instance_s.log_prob(action_s)
        # 返回状态价值、动作、动作概率。
        return value_s, action_s, action_log_prob_s
    # 只计算状态价值。只用特征经过E-Comm和Critic线性层，输出状态价值。
    def get_value_s(self, obs_X_B_u_s, H_u_s, G_u_s):
        # 只计算价值，用于在episode结束时或不需要动作时估计状态价值。
        actor_feature_s = self.comm_variant.readout(obs_X_B_u_s, H_u_s, G_u_s)
        value_s = self.critic_linear(actor_feature_s)
        return value_s
    # 用于PPO等算法的损失计算，返回价值、熵、动作概率。
    # 在PPO更新时使用，输入所有观测和已经采样的动作，重新评估。
    def evaluate_action_s(self, obs_X_B_u_s, obs_S_u_s, obs_u_stopid_vector_s, obs_neighbor_stopids_vector_s,
                          obs_LMatrix_s, obs_u_x_s, msg_H_neighbor_ls_s, msg_G_neighbor_ls_s, obs_action_mask_s,
                          action_s):
        # 1. 执行完整的MC-GCN提取特征h_tilde_s
        h_tilde_s = self.gcn_variant(obs_X_B_u_s, obs_S_u_s, obs_u_stopid_vector_s, obs_neighbor_stopids_vector_s,
                                     obs_LMatrix_s)
        # 2. 执行完整的E-Comm通信整合特征，得到actor_feature_s。
        actor_feature_s = self.comm_variant(obs_X_B_u_s, h_tilde_s, obs_u_x_s, msg_H_neighbor_ls_s, msg_G_neighbor_ls_s)
        # 3. 用Critic线性层计算状态价值value_s。
        value_s = self.critic_linear(actor_feature_s)
        # 4. 重新 用动作分布生成器计算给定动作的概率action_log_prob_s和分布熵distribution_entropy_s。
        distribution_instance_s = self.distribution(actor_feature_s, obs_action_mask_s)
        action_log_prob_s = distribution_instance_s.log_prob(action_s)
        distribution_entropy_s = distribution_instance_s.entropy().mean()
        # 返回状态价值、分布熵、动作概率。
        return value_s, distribution_entropy_s, action_log_prob_s

# UAV_Network: 一个基于卷积神经网络（CNN）的策略和价值网络，用于处理 UAV 的局部图像观测。
class UAV_Network(nn.Module):
    # 包含多层卷积网络（CNN）用于处理局部观测，动作分布生成器（高斯分布），Critic线性层。
    def __init__(self):
        super(UAV_Network, self).__init__()
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        # 读取隐藏层特征维度，用于后续全连接层。
        self.hidden_size = self.method_conf['hidden_size']
        # 定义权重初始化函数
        # init_ 用于普通线性层，采用正交初始化权重，偏置为0。
        init_ = lambda m: init(m,
                               nn.init.orthogonal_,
                               lambda x: nn.init.constant_(x, 0))
        # cnn_init_ 用于卷积层，正交初始化并根据 ReLU 激活函数的增益调整权重。（专门用于CNN的初始化函数）
        cnn_init_ = lambda m: init(m,
                                   nn.init.orthogonal_,
                                   lambda x: nn.init.constant_(x, 0),
                                   nn.init.calculate_gain('relu'))
        # 定义一个多层卷积神经网络（CNN），用于处理 UAV 的局部图像观测（如局部地图、图像）。
        # 包含三层卷积层，之后展平(Flatten)并连接一个全连接层。
        self.CNN4loc_obs = nn.Sequential(
            # 第一层：输入通道数为 uav_loc_obs_channel_num，输出32通道，卷积核8，步长4，填充4。
            cnn_init_(nn.Conv2d(self.method_conf['uav_loc_obs_channel_num'], 32, 8, stride=4, padding=4)),
            nn.ReLU(),
            # 第二层：32通道输入输出，卷积核5，步长1，填充1。
            cnn_init_(nn.Conv2d(32, 32, 5, stride=1, padding=1)),
            nn.ReLU(),
            # 第三层：32通道输入输出，卷积核4，步长1，填充1。
            cnn_init_(nn.Conv2d(32, 32, 4, stride=1, padding=1)),
            nn.ReLU(), # 每层卷积后都接 ReLU 激活函数。
            Flatten(), # Flatten()：将卷积输出展平成一维向量。
            # nn.Linear(32 * 3 * 3, self.hidden_size)：全连接层，将展平后的特征映射到隐藏层维度。32*3*3 是卷积层输出展平后的大小。
            cnn_init_(nn.Linear(32 * 3 * 3, self.hidden_size)),
            nn.ReLU() # 最后再接一个 ReLU 激活。
        )
        # 实例化动作分布模块。UAV的动作是连续的二维向量，所以使用对角高斯分布。输入特征维度为 hidden_size，输出动作维度为 uav_action_dim。
        self.distribution = DiagGaussian(self.hidden_size, self.method_conf['uav_action_dim'])
        # 定义 Critic 网络（价值网络），输入为隐藏特征，输出为一个标量（状态价值）。
        self.critic_linear = init_(nn.Linear(self.hidden_size, 1))

    # 用于“推理/采样”阶段，即智能体在与环境交互时，根据当前观测生成动作。这是“实际决策”时用的接口。
    # 用于策略推理/采样，即给定观测，输出动作、动作概率和状态价值。输入：loc_obs_s，UAV的局部观测（如局部地图）。从UAV局部观测生成动作
    def get_action_s(self, loc_obs_s):
        # 1. 用 CNN 提取特征，得到 loc_actor_feature_s。
        loc_actor_feature_s = self.CNN4loc_obs(loc_obs_s)
        actor_feature_s = loc_actor_feature_s
        # 2. 用 Critic 网络计算状态价值 value_s。
        value_s = self.critic_linear(actor_feature_s)
        # 3. 用特征生成动作分布 distribution_instance_s。
        distribution_instance_s = self.distribution(actor_feature_s)
        # 4. 从分布中采样动作 action_s。
        action_s = distribution_instance_s.sample()
        # 5. 计算该动作的对数概率 action_log_prob_s。（用于后续训练）
        action_log_prob_s = distribution_instance_s.log_probs(action_s)
        # 6. 返回状态价值、动作、动作概率。
        return value_s, action_s, action_log_prob_s
    # 只计算状态价值。输入：loc_obs_s，UAV的局部观测。
    def get_value_s(self, loc_obs_s):
        # 1. 用 CNN 提取特征
        loc_actor_feature_s = self.CNN4loc_obs(loc_obs_s)
        actor_feature_s = loc_actor_feature_s
        # 2. 用 Critic 网络计算状态价值。
        value_s = self.critic_linear(actor_feature_s)
        # 3. 返回状态价值。
        return value_s
    # 用于“训练/评估”阶段，即在PPO等算法的损失计算时，评估已采样动作的概率和熵。这是“反向传播/优化”时用的接口。
    # 返回价值、熵、动作概率。输入：loc_obs_s（局部观测），action_s（已采样动作）。
    def evaluate_action_s(self, loc_obs_s, action_s):
        # 1. 用 CNN 提取特征。
        loc_actor_feature_s = self.CNN4loc_obs(loc_obs_s)
        actor_feature_s = loc_actor_feature_s
        # 2. 用 Critic 网络计算状态价值。
        value_s = self.critic_linear(actor_feature_s)
        # 3. 用特征生成动作分布。
        distribution_instance_s = self.distribution(actor_feature_s)
        # 4. 计算给定动作的对数概率 action_log_prob_s。
        action_log_prob_s = distribution_instance_s.log_probs(action_s)
        # 5. 计算分布的熵 distribution_entropy_s（衡量策略的探索性）。
        distribution_entropy_s = distribution_instance_s.entropy().mean()
        # 6. 返回状态价值、分布熵、动作概率。
        return value_s, distribution_entropy_s, action_log_prob_s

# get_action_s 是“让智能体行动”的接口，采样动作。
# evaluate_action_s 是“训练时评估损失”的接口，评估已知动作的概率和熵。

# 本文件实现了UGV和UAV的神经网络结构，分别采用图神经网络+通信机制和卷积神经网络。
# 主要分为特征提取、通信、动作分布、价值评估等模块。
# 这些网络结构是整个空地协同强化学习系统的核心，直接决定了智能体的决策能力。