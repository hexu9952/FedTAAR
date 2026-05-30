import copy
import torch
import random
import logging
import numpy as np
from collections import defaultdict
from multiprocessing import Process, Queue


# 设置日志
def set_logger(log_path):
    """
    设置日志，保存日志信息到 log_path 中。可以将在终端的输出信息保存下来。
    """
    logger = logging.getLogger()
    logger.handlers.clear()

    logger.setLevel(logging.INFO)
    # Logging to a file
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s:%(levelname)s: %(message)s'))
    logger.addHandler(file_handler)

    # Logging to console
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(stream_handler)


# 取样
def random_neq(l, r, s):
    t = np.random.randint(l, r)
    while t in s:
        t = np.random.randint(l, r)
    return t


def sample_function(user_train, usernum, itemnum, batch_size, maxlen, result_queue, SEED):
    def sample():
        user_list = list(user_train.keys())
        user = random.choice(user_list)
        while len(user_train[user]) <= 1:
            user = random.choice(user_list)

        seq = np.zeros([maxlen], dtype=np.int32)
        pos = np.zeros([maxlen], dtype=np.int32)
        neg = np.zeros([maxlen], dtype=np.int32)

        # ===== 关键 1：取目标 item 和它的 time_seg =====
        nxt_item, nxt_time_seg = user_train[user][-1]
        time_seg = nxt_time_seg  # 这个就是你要喂给模型的 time_segs

        idx = maxlen - 1
        item_set = {x[0] for x in user_train[user]}

        # ===== 关键 2：历史序列只用 item，不用 time =====
        for item, _ in reversed(user_train[user][:-1]):
            seq[idx] = item
            pos[idx] = nxt_item
            if nxt_item != 0:
                neg[idx] = random_neq(1, itemnum + 1, item_set)
            nxt_item = item
            idx -= 1
            if idx == -1:
                break

        return (user, seq, pos, neg, time_seg)

    np.random.seed(SEED)
    while True:
        one_batch = []
        for i in range(batch_size):
            one_batch.append(sample())

        result_queue.put(zip(*one_batch))


class WarpSampler(object):
    def __init__(self, User, usernum, itemnum, batch_size, maxlen, n_workers):
        self.result_queue = Queue(maxsize=n_workers * 10)
        self.processors = []
        for i in range(n_workers):
            self.processors.append(
                Process(target=sample_function, args=(User,
                                                      usernum,
                                                      itemnum,
                                                      batch_size,
                                                      maxlen,
                                                      self.result_queue,
                                                      np.random.randint(2e9)
                                                      )))
            self.processors[-1].daemon = True
            self.processors[-1].start()

    def next_batch(self):
        return self.result_queue.get()

    def close(self):
        for p in self.processors:
            p.terminate()
            p.join()
from datetime import datetime
def time_to_segment(time_str):
    # 定义与时间字符串匹配的格式串（关键：占位符顺序、分隔符与原字符串完全一致）
    format_str = "%a %b %d %H:%M:%S %z %Y"
    # 使用strptime()方法解析为datetime对象
    ts = datetime.strptime(time_str, format_str)
    hour = ts.hour
    if 7 <= hour < 10:
        return 0
    elif 10 <= hour < 17:
        return 1
    elif 17 <= hour < 21:
        return 2
    else:
        return 3

# 获取全局数据
def get_global_data(dataset):
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    user_list = []
    num_user = 1000
    usernum = 0
    itemnum = 0

    f = open('data/' + dataset + '.txt', 'r', encoding='ISO-8859-1')
    for line in f:
        if len(user_list) > num_user:
            break
        u, i, v_cat_id, v_cat, lat, lon, time, time_UTC = line.rstrip().split('\t')
        u = int(u)
        i = int(i)
        if u in user_list:
            usernum = max(u, usernum)
            itemnum = max(i, itemnum)
            User[u].append(i)
        else:
            user_list.append(u)
            # 添加，每个用户的第一个签到记录
            User[u].append(i)

    f.close()
    user_list.pop(-1)

    # for user in User:
    # 修改，User中有1001个用户
    for user in user_list:
        nfeedback = len(User[user])

        if nfeedback < 3:
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user] = []
        else:
            user_train[user] = User[user][:-2]
            user_valid[user] = []
            user_valid[user].append(User[user][-2])
            user_test[user] = []
            user_test[user].append(User[user][-1])
    global_data = [user_train, user_valid, user_test, usernum, itemnum]
    return global_data


# 获取客户端本地数据，返回值count表示该客户端示例数
def get_local_data(dataset, c_id):
    User = defaultdict(list)
    user_traj = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    user_list = []
    item_list = []
    usernum = 0
    itemnum = 0
    count = 0

    f = open('data/' + dataset + '/client_{}_data.txt'.format(c_id), 'r', encoding='ISO-8859-1')
    for line in f:
        u_id, v_id, v_cat_id, v_cat, lat, lon, time, time_UTC = line.rstrip().split('\t')
        u_id = int(u_id)
        v_id = int(v_id)
        lat = float(lat)
        lon = float(lon)
        ts = time_to_segment(time_UTC)

        if u_id in user_list:
            usernum = max(u_id, usernum)
            itemnum = max(v_id, itemnum)
            User[u_id].append([v_id, ts])
            # User[u_id].append([v_id, lat, lon])
        else:
            user_list.append(u_id)
            User[u_id].append([v_id, ts])
            # User[u_id].append([v_id, lat, lon])

    for user in User:
        nfeedback = len(User[user])
        count += len(User[user])

        if nfeedback < 3:
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user] = []
        else:
            user_train[user] = User[user][:-2]
            user_valid[user] = []
            user_valid[user].append(User[user][-2])
            user_test[user] = []
            user_test[user].append(User[user][-1])
    client_data = [user_train, user_valid, user_test, usernum, itemnum]
    return client_data, count


# 获取公共数据集
def get_server_data(dataset):
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    user_list = []
    item_list = []

    usernum = 0
    itemnum = 0

    f = open('data/' + dataset + '/server_data.txt', 'r', encoding='ISO-8859-1')
    for line in f:
        if len(user_list) > 999:
            break
        u, i, v_cat_id, v_cat, lat, lon, time, time_UTC = line.rstrip().split('\t')
        u = int(u)
        i = int(i)
        ts = time_to_segment(time_UTC)
        if u in user_list:
            usernum = max(u, usernum)
            itemnum = max(i, itemnum)
            User[u].append([i, ts])
        else:
            user_list.append(u)
            # 添加，每个用户的第一个签到记录
            User[u].append([i, ts])

    for user in User:
        nfeedback = len(User[user])

        if nfeedback < 3:
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user] = []
        else:
            user_train[user] = User[user][:-2]
            user_valid[user] = []
            user_valid[user].append(User[user][-2])
            user_test[user] = []
            user_test[user].append(User[user][-1])
    server_data = [user_train, user_valid, user_test, usernum, itemnum]
    return server_data


def print_client_result(client_results_list, config, ser_avg_results):
    # print("正在处理输出结果\n")
    logging.info("Processing the output")
    client_data_ndcg10 = []
    client_data_ht10 = []
    total_client = {'NDCG@1': 0.0, 'NDCG@5': 0.0, 'NDCG@10': 0.0, 'NDCG@20': 0.0,
                    'HT@1': 0.0, 'HT@5': 0.0, 'HT@10': 0.0, 'HT@20': 0.0}
    average_client = {'NDCG@1': 0.0, 'NDCG@5': 0.0, 'NDCG@10': 0.0, 'NDCG@20': 0.0,
                    'HT@1': 0.0, 'HT@5': 0.0, 'HT@10': 0.0, 'HT@20': 0.0}

    for i in range(len(client_results_list)):
        client_data_ndcg10.append(client_results_list[i]["NDCG@10"])
    for i in range(len(client_results_list)):
        client_data_ht10.append(client_results_list[i]["HT@10"])

    # Step 2: 获取前五个客户端的训练指标
    top_10_clients = sorted(client_results_list, key=lambda x: x['NDCG@10'], reverse=True)[:10]

    # Step 3: 获取最差的五个客户端的训练指标
    worst_10_clients = sorted(client_results_list, key=lambda x: x['NDCG@10'])[:10]

    # Step 4: 计算全部客户端的平均训练指标
    for key in total_client:
        for c in range(config['num_clients']):
            total_client[key] += client_results_list[c][key]

    for key in total_client:
        average_client[key] = round(total_client[key] / (config['num_clients']), 6)

    with open(f"./wo_AAA/{config['algorithm']}/{config['dataset']}/" + f"{config['dataset']}" + f"_global_epoch_{config['global_epochs']}" + f"_local_epoch_{config['client_epochs']}" + '_train_result.txt', 'w') as f:
        f.write(
            "Args:   \n ,num_client: {}\n, global_epochs: {}\n ,client_epochs:{}\n ,server_epochs:{}\n ,eva_epochs:{}\n ,maxlen:{}\n dataset:{}\n,datalen_all_client:{}\n,datalen_all_server:{}\n,dropout_rate:{}\n,learning_rate:{}\n,device:{}\n,client_batch_size:{}\n, server_batch_size:{}\n, num_neg:{}, aggregation_type:{}\n, num_test\n".format(
                config['num_clients'], config['global_epochs'], config['client_epochs'], config['server_epochs'],
                config['eval_epochs'], config['maxlen'], config['dataset'], config['datalen_client'],
                config['datalen_server'], config['dropout_rate'], config['lr'], config['device'],
                config['client_batch_size'], config['server_batch_size'], config['num_neg'], config['algorithm'],
                config['num_test']))

        f.write("\n Top 10 clients sorted by NDCG@10:\n")
        for client in top_10_clients:
            f.write(str(client) + "\n")

        f.write("\n Worst 10 clients sorted by NDCG@10:\n")
        for client in worst_10_clients:
            f.write(str(client) + "\n")

        f.write("\n Average client result:\n")
        f.write(str(average_client) + "\n")

        f.write("\n\n all round avg_Server_results:\n")
        f.write(str(ser_avg_results) + "\n")



def get_test_data(fname): # 1000-1050
    input_file = f"../Data2TemHet/data/" + fname
    # input_file = f"../../Pycharm Project/DCFed/data/" + fname
    usernum = 0
    itemnum = 0
    user_list = []
    item_list = []
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}
    # assume user/item index starting from 1
    f = open(input_file + '.txt', 'r', encoding='ISO-8859-1')
    for line in f:
        u, i, v_cat_id, v_cat, lat, lon, time, time_UTC = line.rstrip().split('\t')
        u = int(u)
        i = int(i)
        lat = float(lat)
        lon = float(lon)
        ts = time_to_segment(time_UTC)
        if u in user_list:
            usernum = max(u, usernum)
            itemnum = max(i, itemnum)
            User[u].append([i, ts])
            # User[u].append([i, lat, lon])
        else:
            user_list.append(u)
            User[u].append([i, ts])
            # User[u].append([i, lat, lon])

    f.close()
    user_list.pop(-1)
    for user in User:
            nfeedback = len(User[user])
            if nfeedback < 3:
                user_train[user] = User[user]
                user_valid[user] = []
                user_test[user] = []
            else:
                user_train[user] = User[user][:-2]
                user_valid[user] = []
                user_valid[user].append(User[user][-2])
                user_test[user] = []
                user_test[user].append(User[user][-1])

    test_dataset = [user_train, user_valid, user_test, usernum, itemnum, user_list]
    return test_dataset

def evaluate(model, dataset, config):
    """
    dataset:
        train[u] = [[item_id, time_seg], ...]
        valid[u] = [[item_id, time_seg]]
        test[u]  = [[item_id, time_seg]]
    """

    [train, valid, test, usernum, itemnum, userlist] = copy.deepcopy(dataset)

    NDCG_list = [0, 0, 0, 0]
    HT_list = [0, 0, 0, 0]
    valid_user = 0.0
    topk_list = [1, 5, 10, 20]

    rank_list = []

    if usernum > 10000:
        users = random.sample(range(1, usernum + 1), 10000)
    else:
        users = userlist

    for u in users:

        if len(train[u]) < 1 or len(test[u]) < 1:
            continue

        # =========================
        # 构造序列 (只用 item)
        # =========================
        seq = np.zeros([config['maxlen']], dtype=np.int32)
        idx = config['maxlen'] - 1

        # valid item
        seq[idx] = valid[u][0][0]   # [item_id, time_seg]
        idx -= 1

        for item, _ in reversed(train[u]):
            seq[idx] = item
            idx -= 1
            if idx == -1:
                break

        # =========================
        # 构造负采样集合
        # =========================
        rated = {item for item, _ in train[u]}
        rated.add(0)

        # =========================
        # 测试 item & time_seg
        # =========================
        test_item, test_time_seg = test[u][0]

        item_idx = [test_item]
        for _ in range(config['num_neg']):
            t = np.random.randint(1, itemnum + 1)
            while t in rated:
                t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        # time segment（batch-level）
        time_segs = np.array([test_time_seg])

        # =========================
        # 模型预测
        # =========================
        predictions = -model.predict(
            np.array([u]),
            np.array([seq]),
            item_idx,
            time_segs
        )
        predictions = predictions[0]

        # =========================
        # 排名 & 指标计算
        # =========================
        rank = predictions.argsort().argsort()[0].item()
        rank_list.append(rank)
        valid_user += 1

        for k in topk_list:
            if rank < k:
                NDCG_list[topk_list.index(k)] += 1 / np.log2(rank + 2)
                HT_list[topk_list.index(k)] += 1

    # =========================
    # 平均
    # =========================
    for i in range(len(topk_list)):
        NDCG_list[i] /= valid_user
        HT_list[i] /= valid_user

    NDCG_list = [round(x, 6) for x in NDCG_list]
    HIT_list = [round(x, 6) for x in HT_list]

    return NDCG_list, HIT_list, rank_list


def model_equal(model1, model2):
    weights1 = model1.state_dict()  # Get the weight parameters of model 1
    weights2 = model2.state_dict()  # Get the weight parameters of model 2

    if weights1.keys() == weights2.keys():
        for key in weights1.keys():
            if not torch.all(torch.eq(weights1[key], weights2[key])):
                logging.info("The weight parameters of the two models are different")
                break
        else:
            logging.info("The weight parameters of the two models are the same")
    else:
        logging.info("The weight parameters of the two models are different")