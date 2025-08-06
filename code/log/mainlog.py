from util import *

# 这是一个日志管理类MainLog，主要用于处理训练和测试过程中的日志记录。让我们逐部分分析
class MainLog:
    loss_dict = {}
    envs_info = {}

    # 初始化方法，接受一个模式参数mode，默认为'train'
    def __init__(self, mode='train'):
        # 从全局字典中获取配置信息
        self.dataset_conf = get_global_dict_value('dataset_conf')
        self.env_conf = get_global_dict_value('env_conf')
        self.method_conf = get_global_dict_value('method_conf')
        self.log_conf = get_global_dict_value('log_conf')
        # 设置模式参数
        self.mode = mode
        # 设置日志根路径
        self.root_path = '/' + os.path.join(*os.path.abspath(__file__).split('/')[:-3], 'log')
        # 设置数据集名称
        self.dataset_name = self.dataset_conf['dataset_name']
        # 设置方法名称
        self.method_name = self.method_conf['method_name']
        # 根据模式（训练/测试）创建不同的日志路径，如果是训练模式，会清空并重新创建日志目录
        if mode == 'train':
            # 设置训练日志路径，路径为：log/dataset_name/method_name
            self.log_path = os.path.join(self.root_path, self.dataset_name, self.method_name)
            # 如果日志路径存在，则删除
            if os.path.exists(self.log_path):
                shutil.rmtree(self.log_path)
            # 创建日志路径
            os.makedirs(self.log_path)
        elif mode == 'test':
            # 设置测试日志根路径，路径为：log/dataset_name/method_name
            self.log_root_path = os.path.join(self.root_path, self.dataset_name, self.method_name)
            # 设置测试日志路径，路径为：log/dataset_name/method_name/test
            self.log_path = os.path.join(self.log_root_path, 'test')
            # 如果日志路径不存在，则创建
            if not os.path.exists(self.log_path):
                os.makedirs(self.log_path)

    # 保存模型方法，接受模型名称model_name和模型model，用于保存模型参数到指定路径
    # 使用PyTorch的save函数将模型状态保存为.pth文件
    def save_model(self, model_name, model):
        # 设置模型路径
        self._model_path = os.path.join(self.log_path, model_name + '.pth')
        # 保存模型
        torch.save(model.state_dict(), self._model_path)

    # 加载环境信息方法，接受模式参数mode，默认为'train'，从所有子进程的日志文件中加载并整合环境评估指标。
    def load_envs_info(self, mode='train'):
        # 初始化环境信息列表
        episode_metrics_result_list = []
        env_num = self.method_conf['env_num']
        if mode == 'test':
            env_num = self.method_conf['test_num']
        # 遍历每个环境，加载环境信息，从每个环境的日志目录中读取episode_metrics_result.npy文件
        for env_id in range(env_num):
            episode_metrics_result_list.append(
                np.load(os.path.join(self.log_path, 'process_' + str(env_id), 'episode_metrics_result.npy'),
                        allow_pickle=True)[()])
        # 遍历每个环境，将环境信息添加到envs_info字典中
        for key in episode_metrics_result_list[0]:
            self.envs_info[key] = [episode_metrics_result_list[env_id][key] for env_id in range(env_num)]
        # 使用numpy的concatenate函数将所有环境的数据合并成一个数组
        for key in self.envs_info:
            self.envs_info[key] = np.concatenate(
                [np.expand_dims(np.array(info_list), axis=1) for info_list in self.envs_info[key]], axis=1)
    # 加载子回放字典方法，接受环境IDenv_id，加载指定子进程的 rollout 数据。
    def load_sub_rollout_dict(self, env_id):
        sub_rollout_dict_path = os.path.join(self.log_path, 'process_' + str(env_id), 'sub_rollout_dict.npy')
        sub_rollout_dict = np.load(sub_rollout_dict_path, allow_pickle=True)[()]
        return sub_rollout_dict
    # 删除子回放字典方法，接受环境IDenv_id，用于删除指定环境的子回放字典，删除子进程的 rollout 数据文件。
    def delete_sub_rollout_dict(self, env_id):
        sub_rollout_dict_path = os.path.join(self.log_path, 'process_' + str(env_id), 'sub_rollout_dict.npy')
        if os.path.exists(sub_rollout_dict_path):
            os.remove(sub_rollout_dict_path)

# 主要特点：
# 使用了全局配置管理，通过get_global_dict_value获取配置信息
# 支持训练和测试两种模式
# 使用numpy进行数据处理和存储
# 实现了文件系统操作，包括创建目录、删除文件等
# 支持多环境并行训练/测试的场景
# 这个类在整个项目中扮演着重要的日志管理角色，主要用于：
# 管理训练和测试过程中的日志文件
# 保存和加载模型参数
# 收集和整理多个环境的信息
# 管理回放缓冲区数据
# 这是一个典型的机器学习项目中的日志管理模块，特别适合处理多环境强化学习场景。