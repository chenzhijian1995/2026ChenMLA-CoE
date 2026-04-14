import os

import numpy as np
from torch import candidate

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import sys
import torch
import torch.nn.functional as F
sys.path.append('../yolo_master')
sys.path.append('../boundary_attack_master')
import logging
from boundary_attack_master.boundary_attack_resnet import *
from PIL import Image, ImageDraw, ImageFilter
import cv2
import random
import matplotlib.pyplot as plt

class MLCOE(object):
    def __init__(self, model):
        self.model = model

    def generate_np(self, x_list, ori_loader, **kwargs):
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        logging.info('prepare attack')


        self.clip_max = kwargs['clip_max']
        self.clip_min = kwargs['clip_min']
        y_target = kwargs['y_target']
        y_ori = kwargs['y']
        batch_size = kwargs['batch_size']
        yolonet = kwargs['yolonet']
        image_index = kwargs['image_index']
        save_image_folder = kwargs['save_image_folder']
        y_target = kwargs['y_target']
        # eps = kwargs['eps']
        p_n = kwargs['p_n']
        pop_size = kwargs['pop_size']
        generation = kwargs['generation']
        batch_size = kwargs['batch_size']
        duanshu = kwargs['duanshu']
        nchannels,img_rows, img_cols,  = x_list.shape[1:4]

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        save_image_folder_ori ='GCN_2007_ori'
        save_image_folder_adv ='GCN_2007_adv'
        x_adv = []
        success = 0
        count = 0
        l2_sum=0
        queries = []
        np.random.seed(123)
        succcccccc = 0
        l2_ini = []
        l2_final = []


        for i in range(len(x_list)):
            # if i == 0 :

                try_time = 0
                giveup = 0

                print('This is num {} pic, which labels are {}, target labels are {}'.format(i, np.argwhere(y_ori[i]>0).flatten(),np.argwhere(y_target[i]>0).flatten()))

                with torch.no_grad():
                        if torch.cuda.is_available():
                            predict_out = self.model(torch.tensor(x_list[i], dtype=torch.float32).unsqueeze(0).cuda()).cpu()
                        else:
                            predict_out = self.model(torch.tensor(x_list[i], dtype=torch.float32).unsqueeze(0))

                ori_pred = np.asarray(predict_out)
                pred = ori_pred.copy()
                pred[pred >= (0.5 + 0)] = 1
                pred[pred < (0.5 + 0)] = 0
                file11 = open("../data/voclabels.txt")
                all_labels_list = file11.readlines()  # 读取所有行
                all_labels_list = [label.strip() for label in all_labels_list]
                non_zero_indices = np.argwhere(pred.squeeze() > 0).flatten()
                print('pred:',pred,'confidence:',[ori_pred[0][i] for i in non_zero_indices],[all_labels_list[i] for i in non_zero_indices])

                x_ori_image = np.transpose(x_list[i].squeeze(), (1, 2, 0))
                x_ori_image = Image.fromarray(np.uint8(x_ori_image * 255))
                x_ori_image.save('./{}/ori/ori_{}.png'.format(p_n, i))

                x_adv_tem = GenBig(self.model, p_n, x_list[i], y_ori[i], y_target[i], i, ori_loader, try_time, yolonet,
                               giveup)
                if x_adv_tem is None:
                    print('num {} x_adv is Fail to ini'.format(i))


                if x_adv_tem is not None:
                    x_best_r_image = np.transpose(x_adv_tem.squeeze(), (1, 2, 0))
                    x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                    x_best_r_image.save('./{}/ini/ini_{}.png'.format(p_n, i))

                    l2_i = np.linalg.norm(x_adv_tem - x_list[i])
                    l2_ini.append(l2_i)
                    x_adv_tem, queries_num = DE_coe(pop_size, generation, img_rows * img_cols * nchannels, self.model,
                                         x_list[i],
                                         y_target[i], x_adv_tem, device, 0.05, batch_size, duanshu,gradient=None)

                    l2_after = np.linalg.norm(x_adv_tem - x_list[i])
                    l2_final.append(l2_after)
                    print('l2_ini:', l2_ini, 'l2_after:', l2_final)

                    x_best_r_image = np.transpose(x_adv_tem.squeeze(), (1, 2, 0))
                    x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                    x_best_r_image.save('./{}/adv/x_adv_{}.png'.format(p_n, i))

                    x_adv.append(x_adv_tem)
                    queries.append(queries_num)

        return x_adv , queries

#

class Problem:
    def __init__(self, model, image, target, eps, batch_size):
        self.model = model
        self.image = image
        self.target = target
        self.eps = eps
        self.batch_size = batch_size

    # 评估全部的个体，title
    def evaluate(self, x):
        with torch.no_grad():
            if torch.cuda.is_available():
                predict = self.model(torch.tensor(np.clip(np.tile(self.image, (len(x), 1, 1, 1))
                                                          + np.reshape(x, (len(x),) + self.image.shape) * self.eps, 0.,
                                                          1.), dtype=torch.float32).cuda()).cpu()
            else:
                predict = self.model(torch.tensor(np.clip(np.tile(self.image, (len(x), 1, 1, 1))
                                                          + np.reshape(x, (len(x),) + self.image.shape) * self.eps, 0.,
                                                          1.), dtype=torch.float32))

        p = np.copy(predict)
        q = np.zeros(p.shape)+0.5
        fit = p-q
        fit[:,self.target_label]=-fit[:,self.target_label]
        fit[np.where(fit<0)]=0
        fitness = np.sum(fit,axis=1)
        fitness = fitness[:, np.newaxis]
        return fitness, fit

    # 评估全部的个体，one by one 内部乘eps
    def evaluate_obo(self, x):

        predict = torch.empty((0, 20))

        with torch.no_grad():
            for i in range(len(x)):
                adv = np.clip(self.image + np.reshape(x[i], self.image.shape), 0.,1.)
                if torch.cuda.is_available():
                    predict_out = self.model(torch.tensor(adv, dtype=torch.float32).unsqueeze(0).cuda()).cpu()
                else:
                    predict_out = self.model(torch.tensor(adv, dtype=torch.float32).unsqueeze(0))
                predict = torch.cat((predict, predict_out), dim=0)

        ori_pred = np.asarray(predict)
        pred = ori_pred.copy()
        pred[pred >= (0.5 + 0)] = 1
        pred[pred < (0.5 + 0)] = -1
        pop_target = np.tile(self.target, (len(x), 1))
        pred_no_match = []
        for i in range(len(pred)):
            if np.any(pred[i] != pop_target[i]):
                pred_no_match.append(i)
        pur = (adv - np.clip(np.tile(self.image, (len(x), 1, 1, 1)), 0., 1.))
        pur = pur.reshape(pur.shape[0], -1)
        fitness = np.linalg.norm(pur, axis=1, ord=2)
        if (len(pred_no_match) != 0):
            fitness[pred_no_match] = 999
        return fitness


def crossover(pop, mutation, p, crossover_rate):
    N, D = pop.shape
    new_population = np.copy(pop)
    for i in range(N):
        for j in p:
            if np.random.rand() < crossover_rate:
                new_population[i, j] = mutation[i, j]
    return new_population

def select(pop,fitness,off,off_fitness):
   new_pop = pop.copy()
   new_fitness = fitness.copy()

   i=np.argwhere(fitness>off_fitness)
   new_pop[i] = off[i].copy()
   new_fitness[i] = off_fitness[i].copy()

   return new_pop ,new_fitness


def mating(pop,F):
    p2 = np.copy(pop)
    np.random.shuffle(p2)
    p3 = np.copy(p2)
    np.random.shuffle(p3)
    mutation = pop + F * (p2 - p3)
    # return mutation
    return np.clip(mutation,0,1)

def mating_best(pop,fitness,F):
    best = np.argmin(fitness)  # best是当前最小fitness的编号
    mutation= np.copy(pop)
    p2 = np.copy(pop)
    np.random.shuffle(p2)
    p3 = np.copy(p2)
    np.random.shuffle(p3)
    for i in range(len(pop)):
        mutation[i] = pop[best] + F * (p2[i]-p3[i])

    # return np.clip(mutation,0,1)
    return mutation


def generate_random_perturbation(x_adv, x):
    # 计算扰动 r
    r = x_adv - x  # 计算扰动
    # r_norm = np.linalg.norm(r, ord=2)  # 计算扰动的 L2 范数（绝对值）

    # 生成一个介于 (0, r) 中的扰动
    # 这可以通过随机生成一个比例因子（例如 0 < alpha < 1）来实现
    alpha = np.random.uniform(0, 1, size=x.shape)  # 为每个像素生成不同的比例
    random_perturbation = alpha * r  # 计算新的扰动

    # 确保生成的扰动是有效的（在0与r之间）
    return np.clip(random_perturbation, 0, r)


def find_nonzero_elements(r):
    """
    找到 r 中不为零的元素及其索引。

    :param r: 输入的扰动一维向量
    :return: 不为零的元素及其索引
    """
    nonzero_indices = np.where(r != 0)[0]  # 获取不为零的索引
    nonzero_values = r[nonzero_indices]  # 获取不为零的值
    return nonzero_indices, nonzero_values


def group_nonzero_elements(nonzero_indices, N):
    """
    将不为零的元素分成 N 个组。

    :param nonzero_indices: 不为零元素的索引
    :param N: 分组数
    :return: 分组后的元素索引
    """
    # 计算每组的大小
    N = int(N)
    num_nonzero = len(nonzero_indices)
    group_size = num_nonzero // N  # 每组的基本大小
    remainder = num_nonzero % N  # 剩余的元素数

    groups = []
    start_index = 0

    for i in range(N):
        end_index = start_index + group_size + (1 if i < remainder else 0)  # 前 remainder 组多一个元素
        groups.append(nonzero_indices[start_index:end_index])  # 添加当前组
        start_index = end_index  # 更新起始索引

    return groups


def evolve_elements(groups, r):
    """
    对每组元素进行进化，以找到可以减小或变为0的元素。

    :param groups: 不为零元素的索引分组
    :param r: 输入的扰动向量
    :return: 找到的可减小的元素索引和状态
    """
    reducible_indices = []
    for group in groups:
        for index in group:
            # 方法示例：检查元素是否可以减小或变为0
            if r[index] > 0.1:  # 你可以定义合适的阈值
                # 示例操作：减少扰动
                r[index] *= 0.5  # 试图减小扰动（具体操作根据需求而定）
                if r[index] < 1e-5:  # 如果足够小，可以认为可以变为0
                    reducible_indices.append(index)

    return reducible_indices, r


def generate_individuals(group, pop_best,pop_size,gama,t):
    """
    生成个体，个体的初始值在组内索引位置为0或1，其余位置与pur向量一致。

    :param group: 当前分组的索引
    :param pur: 参照向量
    :return: 生成的个体矩阵
    """
    group_size = len(group)  # 获取当前组的大小
    num_zeros = int(gama * group_size)  # 计算0的数量

    individuals = []

    for _ in range(pop_size):  # 生成20个个体
        # 初始化个体，复制pur向量
        individual = pop_best.copy()

        # 随机选择 num_zeros 个索引置为0
        zero_indices = np.random.choice(group, num_zeros, replace=False)
        individual[zero_indices] = t  # 在组内索引位置置0

        # 其他索引保持与pur一致，已经被复制

        individuals.append(individual)

    return np.array(individuals)


def mutation(population, best_individual, mutation_rate, mutation_strength=0.1):
    """
    对种群进行变异，使个体朝向最佳个体靠拢，增加0或接近0的元素。

    :param population: 当前种群
    :param best_individual: 最佳个体
    :param mutation_rate: 变异概率
    :param mutation_strength: 变异强度，控制变异幅度
    :return: 变异后的种群
    """
    mutated_population = population.copy()

    for i in range(len(mutated_population)):
        for j in range(len(mutated_population[i])):
            if np.random.rand() < mutation_rate:  # 随机决定是否进行变异
                # 向最佳个体靠拢
                delta = (best_individual[j] - mutated_population[i][j]) * mutation_strength
                mutated_population[i][j] += delta

                # 根据设定概率将元素设为0或接近0
                if np.random.rand() < 0.1:  # 25%的概率设置为0（可以调整）
                    mutated_population[i][j] = 0
                elif np.random.rand() < 0.25:  # 额外降低元素值，50%的概率（可调）
                    mutated_population[i][j] *= np.random.uniform(0, 0.5)  # 使其值更接近0

            # 确保值不会超过某个范围
            mutated_population[i][j] = np.clip(mutated_population[i][j], 0, 1)  # 限制范围（可调）

    return mutated_population



def DE_coe(pop_size, generation, length, model, image, target, x_adv, device,eps, batch_size,duanshu, gradient):
    print('This pic target',target)

    # 固定随机种子
    torch.manual_seed(123)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(123)
    np.random.seed(123)


    n_queries = 0

    fit_best = 999


    pop_size = 20

    pop = np.random.uniform(1, 1, size=(pop_size, length))
    pur = x_adv - image
    pur = pur.reshape(-1)

    problem = Problem(model, image, target, eps, batch_size)

    print('pur.shape',pur.shape)

    fitness = problem.evaluate_obo(pop * pur)
    n_queries += 1

    print('ini_fitness', fitness)


    pop_best = pop[np.argmin(fitness)]


    nonzero_indices, nonzero_values = find_nonzero_elements(pur)
    print('nonzero_indices_num',len(nonzero_indices))

#########################################################################

    # nonzero_values = pur[nonzero_indices]
    #
    # # 创建画布
    # plt.figure(figsize=(12, 5))
    #
    # # 左图：索引 vs 扰动值（散点 + 连线）
    # plt.subplot(1, 2, 1)
    # plt.scatter(nonzero_indices, nonzero_values, s=30, c='red', alpha=0.7, label='Non-zero perturbation')
    # plt.plot(nonzero_indices, nonzero_values, alpha=0.3, c='blue')
    # plt.xlabel('Pixel Index')
    # plt.ylabel('Perturbation Value')
    # plt.title('Non-zero Perturbation Distribution (Spatial)')
    # plt.grid(True, alpha=0.3)
    # plt.legend()
    #
    # # 右图：直方图 + 核密度估计（数值分布统计）
    # plt.subplot(1, 2, 2)
    # plt.hist(nonzero_values, bins=15, color='orange', alpha=0.7, edgecolor='black')
    # plt.xlabel('Perturbation Value')
    # plt.ylabel('Count')
    # plt.title(f'Histogram of Non-zero Perturbations (Total: {len(nonzero_indices)})')
    # plt.grid(True, alpha=0.3)
    #
    # # 整体标题
    # plt.suptitle('Statistics of Sparse Perturbation Non-zero Values', fontsize=14)
    # plt.tight_layout()
    # plt.show()
    #
    # # 输出统计信息
    # print("===== 非零扰动统计信息 =====")
    # print(f"非零元素数量: {len(nonzero_indices)}")
    # print(f"最小值: {nonzero_values.min():.6f}")
    # print(f"最大值: {nonzero_values.max():.6f}")
    # print(f"平均值: {nonzero_values.mean():.6f}")
    # print(f"标准差: {nonzero_values.std():.6f}")
    # print(f"L2 模长: {np.linalg.norm(nonzero_values):.6f}")

    # pur_1 = pur.copy()
    # values = pur_1[nonzero_indices]
    # abs_vals = np.abs(values)
    #
    # # 1. 按绝对值从大到小排序索引
    # sorted_order = np.argsort(abs_vals)[::-1]  # 大 → 小
    # sorted_indices = np.array(nonzero_indices)[sorted_order]
    # total = len(sorted_indices)
    # print('all non 0:',total)
    #
    # # 2. 分成 1000 组
    # group_size = max(1, total // 1000)
    # groups = []
    # for i in range(1000):
    #     s = i * group_size
    #     e = s + group_size
    #     groups.append(sorted_indices[s:e])
    # # 剩余元素并入最后一组
    # if e < total:
    #     groups[-1] = np.concatenate([groups[-1], sorted_indices[e:]])
    #
    # # 3. 概率从 1.0 → 0.0
    # probs = np.linspace(1.0, 0.0, 1000)
    #
    # # 4. 逐组处理：尝试置0 → 评估 → 接受/回滚
    # for idx_group, (group, prob) in enumerate(zip(groups, probs)):
    #     if len(group) == 0:
    #         continue
    #
    #     # ===================== 关键：保存当前组原值（用于回滚） =====================
    #     original_vals = pur_1[group].copy()
    #
    #     # 按概率生成要置0的mask
    #     mask = np.random.rand(len(group)) < prob
    #     pur_1[group[mask]] = 0.0  # 先尝试置0
    #
    #     # ===================== 评估 =====================
    #     print(pur_1.shape)
    #     score = problem.evaluate_obo(pur_1.unsqueeze(0))
    #
    #     if score < 999:
    #         # 评估通过 → 保留修改
    #         print(f"[OK] 第{idx_group + 1}组 | 概率={prob:.4f} | 评估分数={score}")
    #     else:
    #         # 评估失败 → 回滚这一组
    #         pur_1[group] = original_vals
    #         print(f"[失败] 第{idx_group + 1}组 | 评估分数={score} → 回滚")
###########################################################
    groups_ini_stage = group_nonzero_elements(nonzero_indices, 1000)
    vector = np.ones(602112, dtype=int)


####################
    # 1. 只处理非零索引对应的数值
    values = pur[nonzero_indices]
    abs_vals = np.abs(values)

    # 2. 按绝对值从大到小排序索引
    sorted_order = np.argsort(abs_vals)[::-1]
    sorted_indices = np.array(nonzero_indices)[sorted_order]
    total = len(sorted_indices)

    # 3. 分成 1000 组
    group_size = max(1, total // 1000)
    groups = []
    for i in range(1000):
        s = i * group_size
        e = s + group_size
        groups.append(sorted_indices[s:e])
    if e < total:
        groups[-1] = np.concatenate([groups[-1], sorted_indices[e:]])

    # 4. 概率从 1.0 → 0.0
    probs = np.linspace(1.0, 0.6, 1000)

    # 5. 逐组处理：尝试置0 → 评估 → 接受/回滚
    for idx_group, (group, prob) in enumerate(zip(groups, probs)):

        vv = vector.copy()
        for index in group:
            # 以 80% 的概率将该索引位置设置为 0
            if np.random.rand() < prob:
                vv[index] = 0
        vv1 = vv.reshape(1, -1)
        vv1fit = problem.evaluate_obo(vv1 * pur)
        # print('vv1fit:', vv1fit)
        if vv1fit < 999:
            # print(f"[OK] 第{idx_group + 1}组 | 概率={prob:.4f} | 分数={vv1fit}")
            vector = vv1.squeeze()
######################################################




    #
    # jian = 0
    # while jian<1:
    #     for group in groups_ini_stage:
    #         vv = vector.copy()
    #         for index in group:
    #             # 以 80% 的概率将该索引位置设置为 0
    #             if np.random.rand() < 0.75:
    #                 vv[index] = 0
    #         vv1 = vv.reshape(1, -1)
    #         vv1fit = problem.evaluate_obo(vv1 * pur)
    #         print('vv1fit:',vv1fit)
    #         if vv1fit < 999:
    #             vector = vv1.squeeze()
    #
    #     print('{}_image norm'.format(jian), np.linalg.norm(vector * pur))
    #
    #     jian += 1

    n_queries += 1000



    final_image = np.clip((vector * pur).reshape(3, 448, 448) + image, 0, 1).transpose(1, 2, 0)
    print('final_image norm',np.linalg.norm(vector * pur))






    # 创建图像对象
    # final_image_pil = Image.fromarray((final_image * 255).astype(np.uint8))  # 转换为 uint8
    # final_image_pil.save('combined_image.png')

    pur = vector * pur

    nonzero_indices, nonzero_values = find_nonzero_elements(pur)
    print('nonzero_indices_num', len(nonzero_indices))

#################################################################################
    F = 0.4

    num_iter = 0
    unique_indices = set()
    while num_iter < 30:
        num_iter += 1

        groups = group_nonzero_elements(nonzero_indices, duanshu)


        for index, group in enumerate(groups):
            if len(nonzero_indices) > 500000:
                individuals = generate_individuals(group, pop_best,pop_size,0.5,0)  # 生成组内个体
            else:
                individuals = generate_individuals(group, pop_best,pop_size,0.5,0)  # 生成组内个体
            # # individuals = generate_individuals(group, pop_best,pop_size,10,0)  # 生成组内个体

            seg_fitness = problem.evaluate_obo(individuals * pur)
            n_queries += pop_size

            if np.min(seg_fitness) < np.min(fitness):
                jinhua = 0
                while jinhua < 1:
                    jinhua += 1
                    # off = mating_best(individuals, seg_fitness,0.5)
                    off = mating(individuals, F)
                    off_fitness = problem.evaluate_obo(off * pur)
                    n_queries += pop_size
                    individuals,seg_fitness = select(individuals, seg_fitness, off, off_fitness)


                    pop , fitness = select(pop, fitness, individuals, seg_fitness)
                    pur = np.clip(pop[np.argmin(fitness)],0,1) * pur
                    # print('now min fit',np.min(fitness))
                # pop_best = pop[np.argmin(fitness)]



            # if np.min(seg_fitness)==999:
            #     print('{}seg_fail'.format(index),seg_fitness)
            #     individuals = np.random.uniform(1, 1, size=(pop_size, length))
            #     for individual in individuals:
            #         individual[group] = np.random.uniform(-1, 1, len(group))
            #     print('new',problem.evaluate_obo(individuals * pur))
            #     seg_fitness = problem.evaluate_obo(individuals * pur)
            #     jinhua = 0
            #     while jinhua < 1:
            #         jinhua += 1
            #         # off = mating_best(individuals, seg_fitness,0.5)
            #         off = mating(individuals, 0.5)
            #         off_fitness = problem.evaluate_obo(off * pur)
            #         n_queries += pop_size
            #         individuals, seg_fitness = select(individuals, seg_fitness, off, off_fitness)
            #
            #         pop, fitness = select(pop, fitness, individuals, seg_fitness)
            #         pur = np.clip(pop[np.argmin(fitness)], 0, 1) * pur




            if n_queries > 10000:
                print('{}queries,now pur:'.format(n_queries),'final norm 2:' ,np.min(fitness))
                adv = np.clip(image + np.reshape(np.clip(pop[np.argmin(fitness)],0,1) * pur, image.shape), 0., 1.)
                return adv , n_queries
        duanshu += 10
        if F >0.05:
            F -= 0.1
        else:
            F = 0.1



        print('now min fit', np.min(fitness))

        # adv_zhongjian = np.clip(image + np.reshape(np.clip(pop[np.argmin(fitness)], 0, 1) * pur, image.shape), 0.,
        #                         1.) * 255.
        # adv_zhongjianimage = Image.fromarray(adv_zhongjian.astype(np.uint8).transpose(1, 2, 0))
        # adv_zhongjianimage.save('iter{}.png'.format(num_iter))

        # _, pur_imgae = binary_search_minimum_perturbation(model, np.expand_dims((np.reshape(pur, image.shape) + image), axis=0) ,np.expand_dims(image, axis=0) , target, 20,
        #                                    threshold=1e-5)
        # pur= pur_imgae.flatten()

                # print('{}iter{}seg{}queries,now pur:'.format(num_iter,index,n_queries),np.min(fitness))

    # print('{} queries,now pur:'.format(n_queries), np.min(fitness))
    # adv = np.clip(image + np.reshape(np.clip(pop[np.argmin(fitness)],0,1) * pur, image.shape), 0., 1.)
    #
    # _, adv = binary_search_minimum_perturbation(model, np.expand_dims(adv, axis=0),
    #                                                       np.expand_dims(image, axis=0), target, 20,
    #                                                       threshold=1e-8)
    # adv  = adv.squeeze()
    # adv =  find_minimum_rs(model, image, adv, target, 10000 - n_queries, 1e-8)
    #
    # print('final 2fen前：{},后：{}'.format(np.min(fitness),np.linalg.norm((adv-image).flatten())))
    # return adv ,n_queries





def GenBig( model,p_n, image, groud_truth,target,numi,ori_loader,jump,yolonet,quit):
    img_dir = "../data/voc2007/VOCdevkit/VOC2007/JPEGImages/"
    imglist = os.listdir(img_dir)
    time = 0
    giveup = quit
    boxes = []
    calls = 0
    yolocalls = 0

    # ===============    # 数据集标签信息 ===============================
    file = open("../data/voclabels.txt")
    all_labels_list = file.readlines()  # 读取所有行
    all_labels_list = [label.strip() for label in all_labels_list]


    # ===========   原始图像信息     ===================
    # 原始图像ori_image
    ori_image = np.transpose(image, (1, 2, 0))
    ori_image = Image.fromarray(np.uint8(ori_image * 255))

    # 检测原始图像中包含的框有哪些,标签分别有哪些
    ori_image_windows = yolonet.detect_image(ori_image)
    ori_image_labels = []
    for d in ori_image_windows:
        d_l,_,_,_,_ = d[0],d[1],d[2],d[3],d[4]
        if d_l not in ori_image_labels:
            ori_image_labels.append(d_l)
    #==============================================
    # # ==================get patch=======================================
    # print('get patch 2007')
    # get_patch(imglist, yolonet, all_labels_list)




    #
    # draw = ImageDraw.Draw(ori_image)
    #
    # # 遍历所有检测到的窗口
    # for d in ori_image_windows:
    #     label, x1, y1, x2, y2 = d  # 假设 d 是 [label, x1, y1, x2, y2]
    #
    #     # 绘制矩形框
    #     draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    #
    #     # 绘制标签
    #     draw.text((x1, y1), label, fill="red")
    #
    # # 保存包含框的图像
    # ori_image.save('final_Box_image{}.png'.format(numi))
    #
    # return


    # target_label_index 是目标中包含的标签的索引，target_show是标签名
    target_label_index = np.argwhere(target > 0).flatten()
    ori_label_index = np.argwhere(groud_truth > 0).flatten()
    labels_in_adv = [all_labels_list[i] for i in target_label_index]
    labels_in_ori = [all_labels_list[i] for i in ori_label_index]
    print('target_show', labels_in_adv,'ori_show', labels_in_ori)

    labels_in_adv_set = set(labels_in_adv)
    labels_in_ori_set = set(labels_in_ori)

    need_to_hide = list(labels_in_ori_set - labels_in_adv_set)
    need_to_add = list(labels_in_adv_set - labels_in_ori_set)
    print('need_to_hide:', need_to_hide,'need_to_add:', need_to_add,'fianl_show:',labels_in_adv )

    # =========================================================

    jishu = 0
    jishu_ceshi = 0

    if not all(label in ori_image_labels for label in need_to_hide):
        print('存在要隐藏的对象检测不到')
        print('最终的目标是：', target_label_index)
        yolo_try = 0
        while yolo_try < 5 :
            yolo_try += 1
            x_adv = ori_image.copy()
            for num in range(len(target_label_index)):

                lab = all_labels_list[target_label_index[num]]
                seed = np.random.uniform(0, 9000)
                count = 0
                for img_name in imglist:
                    if count < seed:
                        count += 1
                        continue
                    img = Image.open('../data/voc2007/VOCdevkit/VOC2007/JPEGImages/' + img_name)
                    # img = Image.open('../data/voc2007/VOCdevkit/VOC2007/JPEGImages/' + img_name)
                    # print(img.size)
                    windows = yolonet.detect_image(img)
                    jishu += 1
                    find = 0
                    for win in windows:
                        if win[0] == lab:
                            pos = []
                            pos.append(win[1])
                            pos.append(win[2])
                            pos.append(win[3])
                            pos.append(win[4])
                            find = 1
                            break
                    if find == 1:
                        part = img.crop(pos)
                        break
                candidates = fill_image_with_patches(x_adv, part)
                for candi in candidates:
                    candi_array = np.asarray(candi) / 255.
                    candi_array = np.transpose(candi_array, (2, 0, 1))
                    candi_array = np.clip(np.tile(candi_array, (1, 1, 1, 1)), 0., 1.)
                    with torch.no_grad():
                        if torch.cuda.is_available():
                            predict = model(torch.tensor(candi_array, dtype=torch.float32).cuda()).cpu()
                        else:
                            predict = model(torch.tensor(candi_array, dtype=torch.float32))
                    ori_pred = np.asarray(predict)
                    jishu_ceshi += 1
                    pred = ori_pred[0].copy()
                    pred[pred >= (0.5 + 0)] = 1
                    pred[pred < (0.5 + 0)] = -1
                    adv_pred_match_target = np.all((pred == target))
                    if adv_pred_match_target:
                        print('满足目标yolo fangwen: {}, model fangwen: {}'.format(jishu, jishu_ceshi))
                        # output_imagex_adv = output_imagex_adv.squeeze()
                        candi.save('./{}/final_OK_image{}.png'.format(p_n,numi))

                        best_r, x_best_r = binary_search_minimum_perturbation(model, candi_array,
                                                                              np.tile(image, (1, 1, 1, 1)), target,20,
                                                                              threshold=1e-5)
                        if is_adversarial(model, x_best_r, target):
                            print('2分有效')
                            print('2分前norm2',np.linalg.norm((candi_array-np.tile(image, (1, 1, 1, 1))).flatten()),'2分后norm2',np.linalg.norm((x_best_r-np.tile(image, (1, 1, 1, 1))).flatten()))
                            x_best_r_image = np.transpose(x_best_r.squeeze(), (1, 2, 0))
                            x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                            x_best_r_image.save('final_OK_binarray_image{}.png'.format(numi))


                        logging.info(("Successfully generated initial adversarial example"))
                        return x_best_r

    if len(need_to_hide) > 0 and len(labels_in_adv) > 0:
        print('需要隐藏：', need_to_hide)
        cur_tar = groud_truth.copy()
        cur_pur_image = ori_image.copy()

        blur_radius = 15

        for hide_label in need_to_hide:

            cur_tar[all_labels_list.index(hide_label)] = -1
            # print('现在的目标是：',np.argwhere(cur_tar >0).flatten())


            print('先对所有的该标签的框进行模糊')

            cur_blurred_image = blur_boxes(cur_pur_image, ori_image_windows, hide_label,blur_radius)
            # 复原无关对象框区域
            cur_blurred_image_pred = model_pred(cur_blurred_image, model)

            print('模糊之后的标签',np.argwhere(cur_blurred_image_pred >0).flatten())

            if np.all(cur_blurred_image_pred == groud_truth):
                print('失败')
            elif np.all(cur_blurred_image_pred == cur_tar):
                print('模糊之后实现了当前攻击目标，存下来')
                cur_blurred_image.save('./{}/final_OK_image{}.png'.format(p_n,numi))
                cur_pur_image = cur_blurred_image
                candi_array = np.asarray(cur_blurred_image) / 255.
                candi_array = np.transpose(candi_array, (2, 0, 1))
                candi_array = np.clip(np.tile(candi_array, (1, 1, 1, 1)), 0., 1.)
                best_r, x_best_r = binary_search_minimum_perturbation(model, candi_array,
                                                                      np.tile(image, (1, 1, 1, 1)), target,20,
                                                                      threshold=1e-5)
                if is_adversarial(model, x_best_r, target):
                    return x_best_r
                    print('2分有效')
                    print('2分前norm2', np.linalg.norm((candi_array - np.tile(image, (1, 1, 1, 1))).flatten()),
                          '2分后norm2', np.linalg.norm((x_best_r - np.tile(image, (1, 1, 1, 1))).flatten()))
                    x_best_r_image = np.transpose(x_best_r.squeeze(), (1, 2, 0))
                    x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                    x_best_r_image.save('final_OK_binarray_image{}.png'.format(numi))

                return x_best_r

            else:
                print('其他标签受到影响')

                # cur_best_image = restore_non_hidden_boxes(cur_blurred_image, ori_detections, cur_pur_image, target_show)
                cur_best_image = restore_visible_objects(cur_pur_image, cur_blurred_image, ori_image_windows,
                                                         labels_in_adv)
                if np.all((model_pred(cur_best_image, model) == cur_tar)):
                    print('复原之后实现了当前攻击目标，存下来')
                    cur_best_image.save('./{}/final_OK_image{}.png'.format(p_n,numi))
                    cur_pur_image = cur_best_image

                    candi_array = np.asarray(cur_best_image) / 255.
                    candi_array = np.transpose(candi_array, (2, 0, 1))
                    candi_array = np.clip(np.tile(candi_array, (1, 1, 1, 1)), 0., 1.)
                    best_r, x_best_r = binary_search_minimum_perturbation(model, candi_array,
                                                                          np.tile(image, (1, 1, 1, 1)), target,20,
                                                                          threshold=1e-5)
                    if is_adversarial(model, x_best_r, target):
                        print('2分有效')
                        print('2分前norm2', np.linalg.norm((candi_array - np.tile(image, (1, 1, 1, 1))).flatten()),
                              '2分后norm2', np.linalg.norm((x_best_r - np.tile(image, (1, 1, 1, 1))).flatten()))
                        x_best_r_image = np.transpose(x_best_r.squeeze(), (1, 2, 0))
                        x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                        x_best_r_image.save('final_OK_binarray_image{}.png'.format(numi))


                    return x_best_r

            if not np.all(cur_blurred_image_pred == target):
                print('Need hide all,then add target!')
                ##### hide all================================================
                blur_times =0
                blur_degree = 10
                while blur_times < 3:

                    GaussianBlur_imag = ori_image.copy()
                    GaussianBlur_imag = GaussianBlur_imag.filter(ImageFilter.GaussianBlur(radius=blur_degree))

                    blur_degree+=5
                    blur_times += 1
                    # blur_imag.save('touming{}.png'.format(idd))

                    candi_array = np.asarray(GaussianBlur_imag) / 255.
                    candi_array = np.transpose(candi_array, (2, 0, 1))
                    candi_array = np.clip(np.tile(candi_array, (1, 1, 1, 1)), 0., 1.)
                    with torch.no_grad():
                        if torch.cuda.is_available():
                            predict = model(torch.tensor(candi_array, dtype=torch.float32).cuda()).cpu()
                        else:
                            predict = model(torch.tensor(candi_array, dtype=torch.float32))
                    ori_pred = np.asarray(predict)
                    jishu_ceshi += 1
                    pred = ori_pred[0].copy()
                    pred[pred >= (0.5 + 0)] = 1
                    pred[pred < (0.5 + 0)] = -1
                    target_0 = target.copy()
                    target_0[:] = -1
                    adv_pred_match_target = np.all((pred == target_0))
                    print(pred,adv_pred_match_target)
                    if adv_pred_match_target:
                        print('hide all')
                        break


                now_tar = target.copy()
                now_tar[:] = -1


                blur_best = GaussianBlur_imag.copy()


                for num in range(len(target_label_index)):

                    lab = all_labels_list[target_label_index[num]]
                    # print('now add lab:', lab)
                    now_tar[target_label_index[num]] = 1

                    fangda = 0
                    img_patch = Image.open('./patch/{}.png'.format( target_label_index[num]))
                    for fangda in range(1, 4):  # fangda 从 1 到 3
                        img_patch1 = resize_image(img_patch, fangda * 100)
                        orig_width, orig_height = ori_image.size
                        patch_width, patch_height = img_patch1.size

                        successful_placement = False  # 用于跟踪补丁是否放置成功

                        for attempt in range(3):  # 尝试三次放置补丁
                            bb1 = blur_best.copy()

                            # 随机生成放置位置
                            max_x = orig_width - patch_width
                            max_y = orig_height - patch_height
                            random_x = np.random.randint(0, max_x)
                            random_y = np.random.randint(0, max_y)

                            # 将补丁放置在原图指定位置
                            bb1.paste(img_patch1, (random_x, random_y))

                            # 将图像转换为数组并归一化
                            candi_array = np.asarray(bb1) / 255.0
                            candi_array = np.transpose(candi_array, (2, 0, 1))
                            candi_array = np.clip(np.tile(candi_array, (1, 1, 1, 1)), 0., 1.)

                            # 模型预测
                            with torch.no_grad():
                                if torch.cuda.is_available():
                                    predict = model(torch.tensor(candi_array, dtype=torch.float32).cuda()).cpu()
                                else:
                                    predict = model(torch.tensor(candi_array, dtype=torch.float32))

                            # 处理预测结果
                            ori_pred = np.asarray(predict)
                            pred = ori_pred[0].copy()
                            pred[pred >= (0.5 + 0)] = 1
                            pred[pred < (0.5 + 0)] = -1

                            # 检查预测是否匹配目标
                            adv_pred_match_target = np.all((pred == now_tar))
                            if adv_pred_match_target:
                                print('成功加了1个')
                                blur_best = bb1.copy()
                                successful_placement = True
                                break  # 成功后跳出尝试循环
                        if successful_placement:
                            break  # 如果在一次增大尺寸的尝试中成功放置补丁，则跳出外层循环

                if np.all((model_pred(blur_best,model) == target)):
                    blur_best.save('./{}/final_OK_image{}.png'.format(p_n,numi))

                    blur_imag_array = np.asarray(GaussianBlur_imag) / 255.
                    blur_imag_array = np.transpose(blur_imag_array, (2, 0, 1))
                    blur_imag_array = np.clip(np.tile(blur_imag_array, (1, 1, 1, 1)), 0., 1.)

                    candi_array = np.asarray(blur_best) / 255.
                    candi_array1 = np.transpose(candi_array, (2, 0, 1))
                    candi_array = np.clip(np.tile(candi_array1, (1, 1, 1, 1)), 0., 1.)
                    # best_r, x_best_r = binary_search_minimum_perturbation(model, candi_array,
                    #                                                       np.tile(image, (1, 1, 1, 1)), target,60,
                    #                                                       threshold=1e-5)
                    best_r, x_best_r = binary_search_minimum_perturbation(model, candi_array,
                                                                          blur_imag_array, target, 10,
                                                                          threshold=1e-5)
                    best_r, x_best_r = binary_search_minimum_perturbation(model, x_best_r,
                                                                          np.tile(image, (1, 1, 1, 1)), target, 10,
                                                                          threshold=1e-5)

                    if is_adversarial(model, x_best_r, target):
                        print('2分有效')
                        print('2分前norm2', np.linalg.norm((candi_array - np.tile(image, (1, 1, 1, 1))).flatten()),
                              '2分后norm2', np.linalg.norm((x_best_r - np.tile(image, (1, 1, 1, 1))).flatten()))
                        x_best_r_image = np.transpose(x_best_r.squeeze(), (1, 2, 0))
                        x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                        x_best_r_image.save('./{}/final_OK_binarray_image{}.png'.format(p_n,numi))
                        return x_best_r
                else:
                    print('存在要隐藏的对象检测不到')
                    print('最终的目标是：', target_label_index)
                    time = 0


                    while time < 20:
                        time += 1
                        x_adv_ori = np.transpose(image, (1, 2, 0))
                        x_adv_ori = Image.fromarray(np.uint8(x_adv_ori * 255))
                        for num in range(len(np.argwhere(target > 0))):
                            flag = np.argwhere(target > 0)[num][0]
                            file = open("../data/voclabels.txt")
                            for i in range(flag):
                                skip = file.readline()
                            lab = file.readline().split('\n')[0]
                            seed = np.random.uniform(0, 9000)
                            count = 0
                            for img_name in imglist:
                                if count < seed:
                                    count += 1
                                    continue
                                img = Image.open('../data/voc2007/VOCdevkit/VOC2007/JPEGImages/' + img_name)
                                windows = yolonet.detect_image(img)
                                find = 0
                                for win in windows:
                                    if win[0] == lab:
                                        pos = []
                                        pos.append(win[1])
                                        pos.append(win[2])
                                        pos.append(win[3])
                                        pos.append(win[4])
                                        find = 1
                                        break
                                if find == 1:
                                    part = img.crop(pos)
                                    break
                            for i in range(20):
                                x1 = int(np.random.uniform(448 - part.size[0]))
                                y1 = int(np.random.uniform(448 - part.size[1]))
                                put = [x1, y1, x1 + part.size[0], y1 + part.size[1]]
                                can = True
                                for box in boxes:
                                    if (put[0] > box[0] and put[0] < box[2]) or (put[1] > box[1] and put[1] < box[3]):
                                        can = False
                                if can == True:
                                    boxes.append(put)
                                    break
                            x_adv_ori.paste(part, put)

                            x_adv_ori_array = np.asarray(x_adv_ori) / 255.
                            x_adv_ori_array = np.transpose(x_adv_ori_array, (2, 0, 1))
                            x_adv_ori_array = np.clip(np.tile(x_adv_ori_array, (1, 1, 1, 1)), 0., 1.)
                            with torch.no_grad():
                                if torch.cuda.is_available():
                                    predict = model(torch.tensor(x_adv_ori_array, dtype=torch.float32).cuda()).cpu()
                                else:
                                    predict = model(torch.tensor(x_adv_ori_array, dtype=torch.float32))
                            ori_pred = np.asarray(predict)
                            pred = ori_pred[0].copy()
                            pred[pred >= (0.5 + 0)] = 1
                            pred[pred < (0.5 + 0)] = -1
                            adv_pred_match_target = np.all((pred == target))
                            if adv_pred_match_target:

                                logging.info(("Successfully generated initial adversarial example"))
                                best_r, x_best_r = binary_search_minimum_perturbation(model, x_adv_ori_array,
                                                                                          np.tile(image, (1, 1, 1, 1)), target, 10,
                                                                                          threshold=1e-5)
                                if is_adversarial(model, x_best_r, target):
                                    print('2分有效')
                                    print('2分前norm2', np.linalg.norm((x_adv_ori_array - np.tile(image, (1, 1, 1, 1))).flatten()),
                                          '2分后norm2', np.linalg.norm((x_best_r - np.tile(image, (1, 1, 1, 1))).flatten()))
                                    x_best_r_image = np.transpose(x_best_r.squeeze(), (1, 2, 0))
                                    x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                                    x_best_r_image.save('./{}/final_OK_binarray_image{}.png'.format(p_n,numi))
                                    return x_best_r
                                else:
                                    return x_adv_ori_array.squeeze()








                # # +++++++++++++++++++++++++ kong
                #
                # print('存在要隐藏的对象检测不到')
                # print('最终的目标是：', target_label_index)
                # time = 0
                # giveup = quit
                # if quit != 1:
                #     while time in range(20):
                #         x_adv = np.transpose(image, (1, 2, 0))
                #         x_adv = Image.fromarray(np.uint8(x_adv * 255))
                #         for num in range(len(np.argwhere(target > 0))):
                #             flag = np.argwhere(target > 0)[num][0]
                #             file = open("../data/voclabels.txt")
                #             for i in range(flag):
                #                 skip = file.readline()
                #             lab = file.readline().split('\n')[0]
                #             seed = np.random.uniform(0, 9000)
                #             count = 0
                #             for img_name in imglist:
                #                 if count < seed:
                #                     count += 1
                #                     continue
                #                 img = Image.open('../data/voc2007/VOCdevkit/VOC2007/JPEGImages/' + img_name)
                #                 windows = yolonet.detect_image(img)
                #                 find = 0
                #                 for win in windows:
                #                     if win[0] == lab:
                #                         pos = []
                #                         pos.append(win[1])
                #                         pos.append(win[2])
                #                         pos.append(win[3])
                #                         pos.append(win[4])
                #                         find = 1
                #                         break
                #                 if find == 1:
                #                     part = img.crop(pos)
                #                     break
                #             for i in range(20):
                #                 x1 = int(np.random.uniform(448 - part.size[0]))
                #                 y1 = int(np.random.uniform(448 - part.size[1]))
                #                 put = [x1, y1, x1 + part.size[0], y1 + part.size[1]]
                #                 can = True
                #                 for box in boxes:
                #                     if (put[0] > box[0] and put[0] < box[2]) or (put[1] > box[1] and put[1] < box[3]):
                #                         can = False
                #                 if can == True:
                #                     boxes.append(put)
                #                     break
                #             x_adv.paste(part, put)
                #         x_adv = np.asarray(x_adv) / 255.
                #         x_adv = np.transpose(x_adv, (2, 0, 1))
                #         x_adv = np.clip(np.tile(x_adv, (1, 1, 1, 1)), 0., 1.)
                #         with torch.no_grad():
                #             if torch.cuda.is_available():
                #                 predict = model(torch.tensor(x_adv, dtype=torch.float32).cuda()).cpu()
                #             else:
                #                 predict = model(torch.tensor(x_adv, dtype=torch.float32))
                #         ori_pred = np.asarray(predict)
                #         pred = ori_pred[0].copy()
                #         pred[pred >= (0.5 + 0)] = 1
                #         pred[pred < (0.5 + 0)] = -1
                #         adv_pred_match_target = np.all((pred == target))
                #         if adv_pred_match_target:
                #
                #             logging.info(("Successfully generated initial adversarial example"))
                #             best_r, x_best_r = binary_search_minimum_perturbation(model, x_adv,
                #                                                                       np.tile(image, (1, 1, 1, 1)), target, 10,
                #                                                                       threshold=1e-5)
                #             if is_adversarial(model, x_best_r, target):
                #                 print('2分有效')
                #                 print('2分前norm2', np.linalg.norm((x_adv - np.tile(image, (1, 1, 1, 1))).flatten()),
                #                       '2分后norm2', np.linalg.norm((x_best_r - np.tile(image, (1, 1, 1, 1))).flatten()))
                #                 x_best_r_image = np.transpose(x_best_r.squeeze(), (1, 2, 0))
                #                 x_best_r_image = Image.fromarray(np.uint8(x_best_r_image * 255))
                #                 x_best_r_image.save('final_OK_binarray_image{}.png'.format(numi))
                #                 return x_best_r
                #             else:
                #                 return x_adv.squeeze()
                #
                #
                #
                #             return x_adv, True, giveup
                #         else:
                #             time += 1


def blur_boxes(image, ori_windows, need_to_hide_labels,blur_radius):
    """模糊所有需要隐藏标签的对象框并返回模糊后的图像"""
    blurred_image = image.copy()  # 复制原始图像

    # 找到所有需要隐藏的框
    boxes_to_hide = [win for win in ori_windows if win[0] in need_to_hide_labels]

    for box in boxes_to_hide:
        x1, y1, x2, y2 = box[1], box[2], box[3], box[4]

        # 对框进行模糊处理
        blurred_region = blurred_image.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=blur_radius))
        blurred_image.paste(blurred_region, (x1, y1))

    return blurred_image


def restore_visible_objects(original_image, blurred_image, boxes, target_labels):
    """复原应显示但被模糊覆盖的目标对象"""
    restored_image = blurred_image.copy()  # 复制模糊后的图像
    print('复原中')


    for box in boxes:
        label = box[0]
        x1, y1, x2, y2 = box[1], box[2], box[3], box[4]

        # 检查标签是否在目标标签中
        if label in target_labels:
            print('复原：label:', label)

            original_region = original_image.crop((x1, y1, x2, y2))

            # 将原始区域粘贴回模糊后的图像
            restored_image.paste(original_region, (x1, y1))


    return restored_image


def model_pred(image,model):
    # 进行模型预测
    x_ori_test = np.asarray(image) / 255.
    x_ori_test = np.transpose(x_ori_test, (2, 0, 1))
    x_ori_test = np.clip(np.tile(x_ori_test, (1, 1, 1, 1)), 0., 1.)
    with torch.no_grad():
        if torch.cuda.is_available():
            predict = model(torch.tensor(x_ori_test, dtype=torch.float32).cuda()).cpu()
        else:
            predict = model(torch.tensor(x_ori_test, dtype=torch.float32))
    now_pred = np.asarray(predict)
    pred = now_pred[0].copy()
    pred[pred >= (0.5 + 0)] = 1
    pred[pred < (0.5 + 0)] = -1
    return pred

def get_patch11(imglist,yolonet,lab):
    for img_name in imglist:
        img = Image.open('../data/voc2007/VOCdevkit/VOC2007/JPEGImages/' + img_name)
        windows = yolonet.detect_image(img)
        find = 0
        for win in windows:
            if win[0] == lab:
                pos = []
                pos.append(win[1])
                pos.append(win[2])
                pos.append(win[3])
                pos.append(win[4])
                find = 1
                break
        if find == 1:
            part = img.crop(pos)
            return part

def get_patch(imglist,yolonet,labels):
    save_dir = '../src/patch/liw2007'
    for lab in labels:
        count = 0
        for img_name in imglist:
            img = Image.open('../data/voc2007/VOCdevkit/VOC2007/JPEGImages/' + img_name)
            windows = yolonet.detect_image(img)
            find = 0
            for win in windows:
                if win[0] == lab:
                    pos = []
                    pos.append(win[1])
                    pos.append(win[2])
                    pos.append(win[3])
                    pos.append(win[4])
                    find = 1
                    break
            if find == 1:
                part = img.crop(pos)
                patch_filename = os.path.join(save_dir, f"{lab}_{count}.png")  # 构建保存路径
                part.save(patch_filename)  # 保存 patch
                count += 1  # 增加找到的 patch 计数

            if count >= 5:  # 如果达到所需数量，跳出循环
                break



def scale_patch(patch, target_height):
    """缩放补丁以适应目标高度，同时保持长宽比"""
    width, height = patch.size
    scale_factor = target_height / height
    new_width = int(width * scale_factor)
    scaled_patch = patch.resize((new_width, target_height), Image.ANTIALIAS)
    return scaled_patch


def fill_image_with_patches(original_image, patch):
    """根据补丁的尺寸将原图分成区域并进行测试"""

    original_width, original_height = original_image.size
    patch_width, patch_height = patch.size
    candidate = []

    # 计算区域的行数和列数
    rows = original_height // patch_height
    cols = original_width // patch_width
    # 遍历每个区域并填入补丁
    for i in range(rows):
        for j in range(cols):
            output_image = original_image.copy()
            # 计算当前区域的左上角位置
            x = j * patch_width
            y = i * patch_height
            # 确保补丁在区域内
            if x + patch_width <= original_width and y + patch_height <= original_height:
                output_image.paste(patch, (x, y))
                candidate.append(output_image)
    return candidate  # 返回未修改的图像


def resize_image(image,size):
    # 读取图像
    # 获取当前图像尺寸
    width, height = image.size

    # 如果图像超过 112x112，则按比例缩放
    if width > size or height > size:
        # 计算缩放比例
        scale = min(size / width, size / height)
        new_width = int(width * scale)
        new_height = int(height * scale)

        # 进行缩放
        resized_image = image.resize((new_width, new_height), Image.ANTIALIAS)
    else:
        resized_image = image  # 如果图像已在范围内，直接使用原图

    return resized_image


def calculate_distance(r):
    # 确保 r 作为张量进行计算

    return torch.norm(r, p=2).item()

def is_adversarial(model, x_new, target):
    with torch.no_grad():
        if torch.cuda.is_available():
            predict = model(torch.tensor(x_new, dtype=torch.float32).cuda()).cpu()
        else:
            predict = model(torch.tensor(x_new, dtype=torch.float32))
    now_pred = np.asarray(predict)
    pred = now_pred[0].copy()
    pred[pred >= (0.5 + 0)] = 1
    pred[pred < (0.5 + 0)] = -1
    return np.all((pred == target))  # 检查是否为错误分类


def binary_search_minimum_perturbation(model, x_adv, x, target,num, threshold=1e-5):
    # 转换为 PyTorch 张量以进行后续计算
    # print('ini_norm2',np.linalg.norm((x_adv - x).flatten()))
    x_adv_tensor = torch.from_numpy(x_adv).float()
    x_tensor = torch.from_numpy(x).float()


    r = x_adv_tensor - x_tensor  # 计算初始扰动
    low, high = 0, calculate_distance(r)  # 设置二分查找的区间

    # print('low:', low, 'high:', high, 'current distance:', calculate_distance(r))

    best_r = r
    count = 0

    while low <= high and count < num:
        count += 1
        mid = (low + high) / 2
        # 生成新的对抗样本
        perturbation = mid * (r / calculate_distance(r)).detach()  # 确保不计算梯度
        x_new_tensor = x_tensor + perturbation

        # 检查是否仍能导致错误分类
        if is_adversarial(model, x_new_tensor, target):  # 需要添加 batch 维度

            best_r = perturbation  # 更新最佳扰动
            high = mid - threshold  # 尝试减小扰动


        else:
            low = mid + threshold  # 增加扰动


    # 将输出转换回 NumPy 数组
    if best_r is not None:
        best_r = best_r.numpy()  # 转换为 np.ndarray
    return best_r, (x_tensor + best_r).numpy()  # 返回值转换为 np.ndarray

def find_minimum_rs(model,x, x_adv,target,num,t):
    x_adv = x_adv.flatten()
    x = x.flatten()
    r = x_adv - x  # 计算扰动 r
    # 找到非零元素的索引
    non_zero_indices = np.where(r != 0)[0]
    count = 0
    for index in non_zero_indices:
        count += 2
        if count > num:
            break
        # 对每个非零元素进行二分查找
        low, high = x[index], x_adv[index]  # 设置二分查找的边界
        x_best = x_adv.copy()
        for _ in range(2):  # 最大迭代次数
            mid = (low + high) / 2
            x_best[index] = mid
            if is_adversarial(model, torch.tensor(x_best.reshape(1, 3, 448, 448)), target):
                high = mid
                x_adv[index] = mid
            else:
                low = mid
            if high - low < t:  # 控制精度
                break


    return x_adv.reshape( 3, 448, 448)