from util import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()  # 创建一个命令行解析器，命令行参数设置如下
    parser.add_argument('dataset_name', type=str, help='the name of dataset (KAIST or UCLA)')
    parser.add_argument('method_name', type=str, help='the name of method (GARL)')
    parser.add_argument('mode', type=str, help='train or test')  # mode：运行模式（训练或测试）
    args = parser.parse_args()   # 解析命令行参数，并返回一个包含解析结果的Namespace对象
    # 配置文件导入-导入数据集配置、环境配置和方法配置、日志配置
    dataset_conf = importlib.import_module('datasets.' + args.dataset_name + '.conf_temp').DATASET_CONF
    env_conf = importlib.import_module('env.conf_temp').ENV_CONF
    method_conf = importlib.import_module('methods.' + args.method_name + '.conf_temp_' + args.dataset_name).METHOD_CONF
    log_conf = importlib.import_module('log.conf_temp').LOG_CONF

    log_conf['dataset_name'] = args.dataset_name
    log_conf['method_name'] = args.method_name
    # 全局配置设置-全局字典初始化-初始化全局字典，用于存储配置信息
    global_dict_init()
    set_global_dict_value('dataset_conf', dataset_conf)   # 将数据集配置存储到全局字典中
    set_global_dict_value('env_conf', env_conf)           # 将环境配置存储到全局字典中
    set_global_dict_value('method_conf', method_conf)     # 将方法配置存储到全局字典中
    set_global_dict_value('log_conf', log_conf)           # 将日志配置存储到全局字典中

    fix_random_seed(get_global_dict_value('method_conf')['seed'])   # 设置随机种子以确保实验的可重复性
    if args.mode == 'train':
        main = importlib.import_module('methods.' + args.method_name + '.main')
        main.main()
    elif args.mode == 'test':
        main_test = importlib.import_module('methods.' + args.method_name + '.main_test')
        main_test.main()

# 根据模式参数选择执行训练或测试：
# 训练模式：导入并执行对应方法的 main.py
# 测试模式：导入并执行对应方法的 main_test.py

# 这个文件是整个项目的入口点，它：
# 处理命令行参数
# 加载必要的配置
# 设置全局环境
# 根据用户指定的模式（训练/测试）执行相应的主程序
