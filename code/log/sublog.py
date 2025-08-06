from util import *

# 子进程的日志记录器，用于记录每个环境实例的指标。 为每个子进程创建独立的日志路径。
class SubLog:
    def __init__(self, process_id=None, log_path=None):
        # 初始化时会从全局配置中读取四类配置
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        # 初始化时会创建一个字典，用于存储每个环境的结果，定义了一个字典 episode_metrics_result，用于存储多个评估指标的结果。
        self.episode_metrics_result = {}
        self.episode_metrics_result['eff'] = []
        self.episode_metrics_result['fairness'] = []
        self.episode_metrics_result['dcr'] = []
        self.episode_metrics_result['hit'] = []
        self.episode_metrics_result['ec'] = []
        self.episode_metrics_result['ecr'] = []
        self.episode_metrics_result['cor'] = []
        # 设置日志根路径和日志路径
        self.root_log_path = log_path
        # 创建一个日志存储路径 self.log_path，如果路径不存在，会自动创建
        self.log_path = os.path.join(log_path, 'process_' + str(process_id))

        if not os.path.exists(self.log_path):
            os.makedirs(self.log_path)

    # 存储子回合（sub-rollout）的数据。将 sub_rollout_manager.sub_rollout_dict 以 .npy 格式保存到 self.log_path 目录下。
    def record_sub_rollout_dict(self, sub_rollout_manager):
        sub_rollout_dict_path = os.path.join(self.log_path, 'sub_rollout_dict.npy')
        np.save(sub_rollout_dict_path, sub_rollout_manager.sub_rollout_dict)

    # 生成评估指标结果。主要是基于环境 env 的状态，根据环境信息计算多个评估指标，并存储到 self.episode_metrics_result 字典中。
    # 根据当前 episode 的环境状态 (env) 计算各项评估指标，如效率 (eff)、公平性 (fairness)、数据收集率 (dcr)、碰撞次数 (hit)、能量消耗 (ec)、能量消耗率 (ecr) 和合作率 (cor)。这些指标的定义与论文中的 Eq. (3)-(7) 基本一致。
    def gen_metrics_result(self, iter_id, env):
        # fairness
        fairness = 0.0
        final_poi_visit_time = np.clip(env.episode_log_info_dict['final_poi_visit_time'][-1], 0, 2)
        square_of_sum = np.square(np.sum(final_poi_visit_time))
        sum_of_square = np.sum(np.square(final_poi_visit_time))
        if sum_of_square > 1e-5:
            fairness = square_of_sum / sum_of_square / final_poi_visit_time.shape[0]
        self.episode_metrics_result['fairness'].append(fairness)

        # 数据收集率（dcr, Data Collection Ratio）：计算 POI 采集数据的变化量与初始值的比率。# data_collection_ratio (dcr)
        # data_collection_ratio (dcr)
        dcr = np.sum(env.poi_init_value_array - env.poi_cur_value_array) / np.sum(env.poi_init_value_array)
        self.episode_metrics_result['dcr'].append(dcr)

        # hit  命中率（hit）：记录 UAV（无人机）对目标的命中数。
        hit = env.final_total_hit
        self.episode_metrics_result['hit'].append(hit)

        # energy_consumption (ec) 能量消耗（ec, Energy Consumption）：记录 UAV/UGV 在执行任务时的总能耗。
        ec = env.final_energy_consumption
        self.episode_metrics_result['ec'].append(ec)

        # energy_consumption_ratio (ecr) 能量消耗率（ecr, Energy Consumption Ratio）：计算能量消耗与设定的最大值的比率。
        ecr = ec / env.ec_upper_bound
        self.episode_metrics_result['ecr'].append(ecr)

        # UGV_UAV_cooperation_ratio (cor) 协作比率（cor, UGV-UAV Cooperation Ratio）：衡量无人机与地面车辆（UGV）的合作时间占比。
        if env.final_total_relax_time > 0:
            cor = env.final_total_eff_relax_time / env.final_total_relax_time
        else:
            cor = 0
        self.episode_metrics_result['cor'].append(cor)

        # eff 这个指标综合考虑了公平性、数据收集、协作程度和能效比。
        eff = 0.0
        if ecr > min_value:
            eff = fairness * dcr * cor / ecr
        self.episode_metrics_result['eff'].append(eff)

    # 记录评估指标结果。将 self.episode_metrics_result 字典以 .npy 格式保存到 self.log_path 目录下。
    def record_metrics_result(self):
        np.save(self.log_path + '/episode_metrics_result.npy', self.episode_metrics_result)


# sublog.py 主要用于记录和评估多智能体强化学习训练过程中的性能指标，它的核心作用是：

# 存储子回合数据（rollout 过程中产生的数据）。

# 计算多个关键评估指标（公平性、公平性、能量消耗、数据收集率等）。

# 保存评估结果，用于后续训练分析。