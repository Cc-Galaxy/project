from util import *

ENV_CONF = {
    # field conf 场地配置
    'margin_width': 10,  # meter  10米，表示场地边界宽度
    # ROAD conf 道路配置
    'road_width': 20,  # meter  20米，表示道路宽度
    'roads_cellset_grid_size': 1000,  # 1000，道路网格大小
    # STOP conf 停靠点配置
    'stop_gap': 100,  # meter  停靠点之间的间隔： 相邻两个停靠点之间的物理距离（单位通常是米或其他长度单位）。
    'stop_poi_max_dis': 250,  # meter  停靠点到兴趣点(POI)的最大距离
    # UGV_UAVs_Group conf   UGV-UAV组配置
    'UGV_UAVs_Group_num': 4,  # UGV-UAV组的数量
    'uav_num_each_group': 2,  # 每组中的UAV数量
    'uav_ugv_max_dis': 250,  # meter UAV和UGV之间的最大距离
    # UGV conf
    'max_ugv_move_dis_each_step': 400,  # meter UGV每步最大移动距离
    # UAV conf
    'uav_cellset_grid_size': 1000,  # UAV网格大小
    'uav_sensing_range': 60,  # meter UAV的感知范围
    'uav_init_energy': 10., # UAV的初始能量
    'uav_collect_speed_per_poi': 5, # UAV从每个POI收集数据的速度
    'max_uav_move_dis_each_step': 100.,  # meter UAV每步最大移动距离
    'uav_move_energy_consume_ratio': 0.01,  # UAV移动时的能量消耗比率
    'uav_move_check_hit_gap': 2,  # meter  UAV移动时的碰撞检测间隔
    # POI conf
    'poi_value_max': 3 * 4, # poi最大价值
    'poi_value_min': 2 * 4, # poi最小价值
    # EPISODE conf 回合配置
    'max_step_num': 100, # 最大步数
    'wait_step_num': 10, # 等待步数
    'call_step_num': 1,  # 调用步数
}

# 这个配置文件看起来是用于一个包含UGV（地面无人车）和UAV（无人机）的协同系统，主要用于数据收集任务。系统中有多个UGV-UAV组，每个组包含一个UGV和两个UAV。
# UAV负责感知和收集数据，而UGV则作为移动基站。整个系统在有限步数内运行，需要考虑能量消耗、移动距离限制等因素。
