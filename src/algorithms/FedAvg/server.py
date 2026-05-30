import math
import time
import logging
from src.util import *
from src.models import *
from copy import deepcopy
import matplotlib.pyplot as plt
from src.algorithms.FedAvg.client import FedAvgClient


class FedAvgServer:
    """
    服务器：聚合客户端参数，更新全局模型，并使用公共数据集训练全局模型，并将新的全局模型参数传递给客户端
    FedServer 类属性：
        config：参数
        model：全局模型
        clients：客户端
        result：用来保存使用公共数据集训练全局模型的测试结果
    """
    def __init__(self, config, global_model, global_data):
        self.config = config
        self.model = global_model
        self.server_data = global_data

        self.anchor_stats = {}
        self.clients = None
        self.result = {'NDCG@1': 0.0, 'NDCG@5': 0.0, 'NDCG@10': 0.0, 'NDCG@20': 0.0, 'HT@1': 0.0, 'HT@5': 0.0,
                       'HT@10': 0.0, 'HT@20': 0.0}

        self.count = {}
        # 添加通信量记录
        self.communication_log = []  # 记录每轮通信量
        self.downlink_total = 0  # 总下行通信量
        self.uplink_total = 0  # 总上行通信量
    # 创建客户端
    def create_client(self):
        clients = []
        for c_id in range(self.config['num_clients']):
            client_data, client_count = get_local_data(self.config['dataset'], c_id)
            client = FedAvgClient(self.config, c_id, client_data, client_count, client_model=deepcopy(self.model))
            clients.append(client)
        self.clients = clients
        return clients

    def send_model(self):
        # 计算模型参数量（字节）
        model_size = 0
        for param in self.model.parameters():
            if param.requires_grad:
                # 每个参数4字节（float32）
                model_size += param.numel() * 4

        # 记录下行通信量（服务器->所有客户端）
        downlink_bytes = model_size * self.config['num_clients']
        self.downlink_total += downlink_bytes

        # 发送模型
        global_state = self.model.state_dict()
        for client in self.clients:
            local_state = client.model.state_dict()
            for k in global_state:
                if not k.startswith('time_') and ('anchor_emb' not in k):  # 只同步 SASRec
                    local_state[k].data = global_state[k].data.clone()
            client.model.load_state_dict(local_state)
    # 接收客户端权重
    def receive_model(self):
        # 计算模型参数量（字节）
        model_size = 0
        for param in self.model.parameters():
            if param.requires_grad:
                model_size += param.numel() * 4

        # 记录上行通信量（所有客户端->服务器）
        uplink_bytes = model_size * self.config['num_clients']
        self.uplink_total += uplink_bytes

        # 清空前一轮的统计
        self.anchor_stats = {}

        for client in self.clients:
            self.count[client.id] = client.count

            # 收集客户端的锚点统计信息
            if hasattr(client, 'anchor_stat') and client.anchor_stat is not None:
                self.anchor_stats[client.id] = client.anchor_stat
                logging.info(f"Client {client.id} anchor_stat collected: shape {client.anchor_stat.shape}")
            else:
                # 如果客户端没有anchor_stat，使用默认值
                anchor_num = self.config.get('anchor_num', 16)
                self.anchor_stats[client.id] = torch.ones(anchor_num) / anchor_num
                logging.warning(f"Client {client.id} has no anchor_stat, using uniform distribution")

        return model_size

    # Anchor-aware mixing
    def aggregate(self, count):

        # =====================================================
        # 0. 计算 anchor_weight（client-level scalar）
        #    假设 self.anchor_stats 已在 receive_model() 中填充
        # =====================================================
        anchor_weight = {}
        for j, val in self.anchor_stats.items():
            if torch.is_tensor(val):
                # entropy-based anchor strength
                p = val / (val.sum() + 1e-8)
                entropy = -(p * torch.log(p + 1e-8)).sum()
                anchor_weight[j] = (math.log(len(p)) - entropy).item()
            else:
                anchor_weight[j] = float(val)

        # =====================================================
        # 1. 计算 anchor-aware mixing coefficient α_j
        #    （用 tanh 保证稳定性）
        # =====================================================
        alpha = {}
        for j in anchor_weight:
            alpha[j] = 1.0 + self.config['anchor_gamma'] * math.tanh(anchor_weight[j])

        # =====================================================
        # 2. 原本的 sum_count → anchor-aware normalization
        # =====================================================
        norm = 0.0
        for j in count:
            norm += count[j] * alpha[j]
        norm = norm + 1e-8

        # =====================================================
        # 3. 初始化累加器（保持你原有逻辑）
        #    ❌ time_* 不聚合
        #    ❌ anchor_emb 不聚合
        # =====================================================
        agg_state = {
            k: torch.zeros_like(v)
            for k, v in self.model.state_dict().items()
            if (not k.startswith('time_')) and (not k.startswith('anchor_'))
        }

        # =====================================================
        # 4. Anchor-aware 加权求和（只加这一行）
        # =====================================================
        for client in self.clients:
            w = client.model.state_dict()
            cid = client.id
            c = count[cid]
            scale = c * alpha[cid]  # ⭐ 新增：anchor-aware 权重

            for k in agg_state:
                agg_state[k] += w[k] * scale

        # =====================================================
        # 5. Anchor-aware 归一化（替换 sum_count）
        # =====================================================
        for k in agg_state:
            agg_state[k] /= norm

        # =====================================================
        # 6. 更新全局模型（只更新 SASRec shared）
        # =====================================================
        global_state = self.model.state_dict()
        for k in agg_state:
            global_state[k] = agg_state[k]

        self.model.load_state_dict(global_state)
        return global_state

    # 聚合客户端模型参数
    """ FedAvg: https://arxiv.org/pdf/1602.05629.pdf"""
    def aggregateWO_AAA(self, count):

        w_global = self.model.state_dict()

        sum_count = 0
        for key in count:
            sum_count += count[key]
        w_mul = []
        tmp = copy.deepcopy(w_global)

        for j in range(self.config['num_clients']):
            w_avg = copy.deepcopy(self.clients[j].model.state_dict())

            for i in w_avg.keys():
                if "user_embedding" in i or "embedding_user" in i or "user_bias" in i:
                    tmp[i][j] = w_avg[i][j]
                else:
                    w_avg[i] = torch.mul(w_avg[i], count[j])

            w_mul.append(w_avg)

        w_updated = copy.deepcopy(w_mul[0])

        for k in w_updated.keys():
            if "user_embedding" in k or "embedding_user" in k or "user_bias" in k:
                w_updated[k] = tmp[k]
            for i in range(1, len(w_mul)):
                w_updated[k] += w_mul[i][k]
            w_updated[k] = w_updated[k] / sum_count

        return w_updated

    def server_update(self, r):

        config = self.config

        # =========================
        # 1. 参数聚合，初始化全局模型
        # =========================
        w_update = self.aggregateWO_AAA(self.count)
        self.model.load_state_dict(w_update)

        # 使用公共数据集训练全局模型
        [user_train, user_valid, user_test, usernum, itemnum] = self.server_data
        user_list = []
        user_list.extend(user_train.keys())

        server_data_proceed = [user_train, user_valid, user_test, usernum, itemnum, user_list]

        num_batch = len(user_train) // config['server_batch_size']

        sampler = WarpSampler(user_train, usernum, itemnum, config['server_batch_size'], config['maxlen'], 1)

        global_model = deepcopy(self.model)
        global_model.train()

        T = 0.0
        t0 = time.time()
        num = 0
        server_loss = []
        total_results = [0 for i in range(8)]
        avg_max_results = [0 for i in range(8)]

        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(global_model.parameters(), lr=config['lr'])

        for epoch in range(config['server_epochs']):
            if config['inference_only'] == 1: break

            for step in range(num_batch):
                u, seq, pos, neg, time_segs = sampler.next_batch()  # tuples to ndarray
                u, seq, pos, neg, time_segs = np.array(u), np.array(seq), np.array(pos), np.array(neg), np.array(
                    time_segs)
                pos_logits, neg_logits, anchor_weight = global_model(u, seq, pos, neg, time_segs)

                pos_labels, neg_labels = torch.ones(pos_logits.shape, device=config['device']), torch.zeros(
                    neg_logits.shape, device=config['device'])
                optimizer.zero_grad()
                indices = np.where(pos != 0)
                loss = criterion(pos_logits[indices], pos_labels[indices])
                loss += criterion(neg_logits[indices], neg_labels[indices])
                for param in global_model.item_emb.parameters(): loss += config['l2_emb'] * torch.norm(param)

                if step == 0:
                    with open(f"wo_AAA/{config['algorithm']}/{config['dataset']}/loss/server/first_step/Server_loss.txt", "a") as f:
                        f.write(f"Round: {r}, Epoch: {epoch}, Server_loss: {loss.item()}\n")

                if step == num_batch - 1:
                    with open(f"wo_AAA/{config['algorithm']}/{config['dataset']}/loss/server/last_step/Server_loss.txt", "a") as f:
                        f.write(f"Round: {r}, Epoch: {epoch}, Server_loss: {loss.item()}\n")

                with open(f"wo_AAA/{config['algorithm']}/{config['dataset']}/loss/server/all_step/Server_loss.txt", "a") as f:
                    f.write(f"Round: {r}, Epoch: {epoch}, Server_loss: {loss.item()}\n")

                loss.backward()
                optimizer.step()
                pos = torch.tensor(pos).to(config['device'])
                top_k_indices = torch.topk(neg_logits, 20, dim=1)[1]
                if r == config['global_epochs'] - 1:
                    server_loss.append(loss.item())
                pos1 = pos.view(-1, 1)
                acc1 = torch.eq(top_k_indices[:, 0], pos1).float().mean()

                if epoch % 20 == 0:
                    logging.info(
                        f"Round:{r}, server loss in epoch {epoch} iteration {step}: {loss.item()}")

            if epoch % 20 == 0:
                num += 1
                result = []
                global_model.eval()
                t1 = time.time() - t0
                T += t1
                t_test = evaluate(global_model, server_data_proceed, config)
                # logging.info('Round: {},Server test epoch:{}, time: {}, Sever_Test_Result: NDCG: {},HT {}'.format(r, epoch, T,
                #                                                                                            t_test[0],
                #                                                                                            t_test[1]))
                result.extend(t_test[0])
                result.extend(t_test[1])
                for i in range(len(result)):
                    total_results[i] += result[i]

        for i in range(len(total_results)):
            if num == 0:
                avg_max_results[i] = total_results[i]
            else:
                avg_max_results[i] = total_results[i] / num

        results = {'NDCG@1': avg_max_results[0], 'NDCG@5': avg_max_results[1], 'NDCG@10': avg_max_results[2],
                   'NDCG@20': avg_max_results[3], 'HT@1': avg_max_results[4], 'HT@5': avg_max_results[5],
                   'HT@10': avg_max_results[6], 'HT@20': avg_max_results[7]}

        if r == config['global_epochs'] - 1:
            plt.plot(server_loss, label='Server_loss')
            plt.xlabel('num_iter')
            plt.ylabel('Loss')
            plt.legend()
            plt.savefig(f"./wo_AAA/{config['algorithm']}/{config['dataset']}/server_loss.png")

        self.model = deepcopy(global_model)
        self.result = results
        logging.info(f'round{r} server result:{results}')
        # return global_model, results

        # 记录本轮通信量
        model_size = 0
        for param in self.model.parameters():
            if param.requires_grad:
                model_size += param.numel() * 4

        round_downlink = model_size * config['num_clients']
        round_uplink = model_size * config['num_clients']

        self.communication_log.append({
            'round': r,
            'downlink_bytes': round_downlink,
            'uplink_bytes': round_uplink,
            'model_size_bytes': model_size,
            'num_clients': config['num_clients']
        })

        # 记录到日志
        logging.info(f'Round {r} Communication: Downlink={round_downlink / (1024 ** 2):.2f} MB, '
                     f'Uplink={round_uplink / (1024 ** 2):.2f} MB, '
                     f'Model Size={model_size / (1024 ** 2):.2f} MB')

