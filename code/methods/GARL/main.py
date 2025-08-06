from log.mainlog import *
from .PPO import *
from .rollout_manager import *
from .subp import *
# 导入日志管理、PPO算法、采样管理、子进程相关的模块和类。
# 定义主函数，整个训练流程的入口。
def main():
    # 读取全局配置，包括数据集、环境、方法、日志等参数。
    dataset_conf = get_global_dict_value('dataset_conf')
    env_conf = get_global_dict_value('env_conf')
    method_conf = get_global_dict_value('method_conf')
    log_conf = get_global_dict_value('log_conf')
    # mp 通常是 import multiprocessing as mp 的别名，也就是 Python 的多进程模块 multiprocessing。
    # 这是设置多进程启动方式的方法。 "spawn" 表示生成新进程时会启动一个全新的 Python 解释器进程，而不是复制父进程的内存空间。
    # force=True 表示即使已经设置过启动方式，也强制重新设置
    mp.set_start_method("spawn", force=True)
    # 创建日志管理对象，用于模型保存、日志记录等。
    mainlog = MainLog()
    # 初始化环境对象，获取停靠点数量
    tmp_env = Env()
    stop_num = tmp_env.stop_num
    # 创建UGV（地面车辆）网络，并放到指定GPU上
    ugv_network = UGV_Network(stop_num).to('cuda:' + str(method_conf['gpu_id']))
    # 设置为评估模式。
    ugv_network.eval()
    # 创建UGV的PPO智能体。
    ugv_agent = PPO(ac=ugv_network)
    # 建UAV（无人机）网络，并放到指定GPU上，设置为评估模式。
    uav_network = UAV_Network().to('cuda:' + str(method_conf['gpu_id']))
    uav_network.eval()
    # 创建UAV的PPO智能体。
    uav_agent = PPO(ac=uav_network)
    # 保存当前UGV和UAV的模型参数。
    mainlog.save_model(model_name='cur_ugv_model', model=ugv_network)
    mainlog.save_model(model_name='cur_uav_model', model=uav_network)

    # add sub_rollouts for ugvs and uavs 定义UGV和UAV采样数据的字段名列表。
    rollout_element_name_list4ugv_rollout = ['obs_X_B_u_s', 'obs_S_u_s', 'obs_u_stopid_vector_s',
                                             'obs_neighbor_stopids_vector_s', 'obs_LMatrix_s',
                                             'obs_action_mask_s', 'obs_u_x_s', 'msg_H_neighbor_ls_s',
                                             'msg_G_neighbor_ls_s', 'value_s', 'action_s', 'action_log_prob_s',
                                             'return_s']
    rollout_element_name_list4uav_rollout = ['loc_obs_s', 'value_s', 'action_s', 'action_log_prob_s', 'return_s']
    # 创建UGV和UAV的采样管理器（RolloutManager），用于存储和管理采样数据。
    ugv_rollout = RolloutManager(rollout_element_name_list4ugv_rollout)
    uav_rollout = RolloutManager(rollout_element_name_list4uav_rollout)
    # 创建一个多进程共享的布尔值列表，用于标记每个环境进程是否完成采样。
    shared_ifdone_list = [mp.Value('b', False) for _ in range(method_conf['env_num'])]
    # 创建多个仿真环境子进程，每个进程运行subp函数，传入环境ID、日志路径、共享完成标志和各类配置。
    simulator_processes = []
    for env_id in range(method_conf['env_num']):
        p = mp.Process(target=subp,
                       args=(env_id,
                             mainlog.log_path,
                             shared_ifdone_list[env_id],
                             dataset_conf,
                             env_conf,
                             method_conf,
                             log_conf,
                             )
                       )
        simulator_processes.append(p)
        p.start()  # 启动所有子进程。
    # 初始化最大平均效率为0。
    max_avg_eff = 0
    # 进入训练迭代循环，迭代次数为train_iter。
    for iter_id in range(method_conf['train_iter']):
        ################################## gen samples ####################################
        # 不断检查所有环境进程是否都完成采样（即shared_ifdone.value为True）。只有全部完成后才进入后续流程。
        while True:
            global_ifdone = 0
            for shared_ifdone in shared_ifdone_list:
                if shared_ifdone.value:
                    global_ifdone += 1
                else:
                    break
            if global_ifdone == method_conf['env_num']:
                ################################## save good model ####################################
                mainlog.load_envs_info()
                # 加载所有环境的评估信息，计算最近50次的平均效率。
                avg_eff = np.mean(mainlog.envs_info['eff'][-50:])
                # 如果当前平均效率超过历史最大值，则更新最大值并保存当前模型为“最优模型”。
                if avg_eff > max_avg_eff:
                    max_avg_eff = avg_eff
                    mainlog.save_model(model_name='avg_good_ugv_model', model=ugv_network)
                    mainlog.save_model(model_name='avg_good_uav_model', model=uav_network)
                ################################## load sub_rollouts into rollout ##################################
                # 重置UGV和UAV的采样管理器。
                ugv_rollout.reset()
                uav_rollout.reset()
                # 加载每个环境进程采集的采样数据，分别追加到UGV和UAV的采样管理器中。
                for env_id in range(method_conf['env_num']):
                    sub_rollout_dict = mainlog.load_sub_rollout_dict(env_id)
                    for ugv_id in range(env_conf['UGV_UAVs_Group_num']):
                        ugv_sub_rollout_id = str(ugv_id)
                        ugv_rollout.append_episodes_data(
                            sub_rollout_dict['UGV'][ugv_sub_rollout_id].sub_episode_buffer_list)
                        for uav_id in range(env_conf['uav_num_each_group']):
                            uav_sub_rollout_id = str(ugv_id) + '_' + str(uav_id)
                            uav_rollout.append_episodes_data(
                                sub_rollout_dict['UAV'][uav_sub_rollout_id].sub_episode_buffer_list)
                # delete sub_rollouts 如果是最后一次迭代，删除所有子采样数据，节省空间。
                if iter_id == method_conf['train_iter'] - 1:
                    for env_id in range(method_conf['env_num']):
                        mainlog.delete_sub_rollout_dict(env_id)
                ################################## update params ####################################
                # 切换UGV和UAV网络到训练模式，分别用采样数据更新参数（PPO算法），再切回评估模式。
                ugv_network.train()
                ugv_agent.update(ugv_rollout, iter_id)
                ugv_network.eval()
                uav_network.train()
                uav_agent.update(uav_rollout, iter_id)
                uav_network.eval()
                ################################## mainlog work ####################################
                # 保存当前UGV和UAV模型。
                mainlog.save_model(model_name='cur_ugv_model', model=ugv_network)
                mainlog.save_model(model_name='cur_uav_model', model=uav_network)
                # ------------------------------------------------------------
                # 统计并打印本轮训练的各项指标（效率、公平性、数据收集率、能量消耗率、碰撞率等）。
                eff = np.mean(mainlog.envs_info['eff'][iter_id])
                fairness = np.mean(mainlog.envs_info['fairness'][iter_id])
                dcr = np.mean(mainlog.envs_info['dcr'][iter_id])
                ecr = np.mean(mainlog.envs_info['ecr'][iter_id])
                cor = np.mean(mainlog.envs_info['cor'][iter_id])

                report_str = '#' * 100 \
                             + '\n' \
                             + 'iter: ' + str(iter_id) \
                             + ' max_avg_eff: ' + str(np.round(max_avg_eff, 5)) \
                             + ' eff: ' + str(np.round(eff, 5)) \
                             + ' fairness: ' + str(np.round(fairness, 5)) \
                             + ' dcr: ' + str(np.round(dcr, 5)) \
                             + ' cor: ' + str(np.round(cor, 5)) \
                             + ' ecr: ' + str(np.round(ecr, 5)) \
                             + '\n'
                print(report_str)
                # 重置所有环境进程的完成标志，准备下一轮采样。
                for shared_ifdone in shared_ifdone_list:
                    shared_ifdone.value = False
                break
    # 等待所有仿真环境子进程结束，确保主进程不会提前退出。
    for p in simulator_processes:
        p.join()

# 整体流程总结：
# 初始化环境、模型、采样管理器和多进程环境。
# 多进程并行采样，主进程等待所有采样完成。
# 汇总采样数据，更新模型参数，保存模型和日志。
# 重复采样-训练-评估流程，直到训练结束。

# 1. 为什么要创建多个子进程？
# 并行采样/仿真：在强化学习训练中，环境采样（即智能体与环境交互，收集数据）通常是最耗时的部分。通过多进程并行采样，可以大幅提升数据采集效率，加快训练速度。
# 避免主进程阻塞：每个子进程独立运行环境，不会互相干扰，也不会阻塞主进程。
# 充分利用多核CPU：Python 的多进程可以突破GIL（全局解释器锁）限制，充分利用多核CPU资源。
# 2. 创建了多少个子进程？
# 子进程的数量由 method_conf['env_num'] 决定。
# 也就是说，有多少个环境并行采样，就创建多少个子进程。
# 例如：如果 env_num=8，就会创建8个子进程，每个进程独立采样。
# 3. 运行 subp 函数的作用是什么？
# subp 是每个子进程的主函数，负责在该进程中运行一个独立的环境实例。
# 主要作用包括：
# 初始化环境和相关配置
# 智能体与环境交互，采集采样数据（rollout）
# 将采样数据保存到共享位置（如磁盘、共享内存等）
# 采样完成后，设置 shared_ifdone_list[env_id] = True，通知主进程本进程已完成采样
# 这样主进程只需等待所有 shared_ifdone.value 都为 True，即可汇总所有采样数据，进行后续训练。
