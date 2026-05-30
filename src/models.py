import numpy as np
import torch


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs

import torch.nn as nn
import torch.nn.functional as F

class FedAnchorSASRec(nn.Module):
    """
    Time-Decoupled + Learnable Anchor SASRec
    """
    def __init__(self, user_num, item_num, args):
        super(FedAnchorSASRec, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.hidden_units = args.hidden_units

        # =========================
        # Shared Backbone (θ_shared)
        # =========================
        self.item_emb = nn.Embedding(item_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(args.maxlen, args.hidden_units)
        self.emb_dropout = nn.Dropout(args.dropout_rate)

        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            self.attention_layernorms.append(
                nn.LayerNorm(args.hidden_units, eps=1e-8)
            )
            self.attention_layers.append(
                nn.MultiheadAttention(
                    args.hidden_units,
                    args.num_heads,
                    args.dropout_rate
                )
            )
            self.forward_layernorms.append(
                nn.LayerNorm(args.hidden_units, eps=1e-8)
            )
            self.forward_layers.append(
                PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            )

        # ========== Temporal Adapter (θ_temp^k) ==========
        self.time_emb = nn.Embedding(args.time_segment_num, args.hidden_units)

        # --- Step 2: FiLM (gamma & beta) ---
        self.time_mlp_gamma = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units),
            nn.ReLU(),
            nn.Linear(args.hidden_units, args.hidden_units)
        )
        self.time_mlp_beta = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units),
            nn.ReLU(),
            nn.Linear(args.hidden_units, args.hidden_units)
        )

        # --- Step 4: Residual weight α_t ---
        self.time_alpha = nn.Sequential(
            nn.Linear(args.hidden_units, 1),
            nn.Sigmoid()
        )

        # =========================
        # Learnable Semantic Anchors
        # =========================
        self.anchor_num = args.anchor_num  # e.g. 8 / 16
        self.anchor_emb = nn.Parameter(
            torch.randn(self.anchor_num, args.hidden_units)
        )

        self.anchor_query = nn.Linear(args.hidden_units, args.hidden_units)
        self.anchor_key = nn.Linear(args.hidden_units, args.hidden_units)


    def anchor_routing(self, log_feats):
        """
        log_feats: (B, T, C)
        return:
            anchor_feat: (B, C)
            anchor_weight: (B, A)
        """
        # 使用最后一个时刻作为 query
        q = self.anchor_query(log_feats[:, -1, :])   # (B, C)
        k = self.anchor_key(self.anchor_emb)          # (A, C)

        attn_score = torch.matmul(q, k.T) / (self.hidden_units ** 0.5)
        anchor_weight = F.softmax(attn_score, dim=-1)  # (B, A)

        anchor_feat = torch.matmul(anchor_weight, self.anchor_emb)  # (B, C)
        return anchor_feat, anchor_weight

    # 时间解耦 + 锚点注入
    def log2feats(self, log_seqs, time_segs):
        """
        log_seqs: (B, T)
        time_segs: (B,)
        """
        B, T = log_seqs.shape

        # ----- Embedding Layer -----
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        seqs *= self.hidden_units ** 0.5

        positions = np.tile(np.arange(T), [B, 1])
        seqs += self.pos_emb(torch.LongTensor(positions).to(self.dev))
        seqs = self.emb_dropout(seqs)

        # ===== Temporal Adapter Preparation =====
        time_emb = self.time_emb(torch.LongTensor(time_segs).to(self.dev))  # (B, C)

        gamma = self.time_mlp_gamma(time_emb).unsqueeze(1)   # (B, 1, C)
        beta  = self.time_mlp_beta(time_emb).unsqueeze(1)    # (B, 1, C)

        alpha = self.time_alpha(time_emb).unsqueeze(1)       # (B, 1, 1)

        # ===== Step 2 + 3 + 4: Initial FiLM Modulation =====
        seqs = seqs * (1 + alpha * gamma) + alpha * beta
        # ----- Masking -----
        timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.dev)
        seqs *= ~timeline_mask.unsqueeze(-1)
        # ----- Causal Attention Mask -----
        tl = seqs.shape[1]
        attention_mask = ~torch.tril(
            torch.ones((tl, tl), dtype=torch.bool, device=self.dev)
        )

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)  # (T, B, C)

            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](
                Q, seqs, seqs, attn_mask=attention_mask
            )
            seqs = Q + mha_outputs
            seqs = torch.transpose(seqs, 0, 1)  # (B, T, C)

            # ---- Temporal Modulation Again (Block-level) ----
            seqs = seqs * (1 + alpha * gamma) + alpha * beta

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *= ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs)

        # ===== Anchor Routing & Fusion =====
        anchor_feat, anchor_weight = self.anchor_routing(log_feats)
        log_feats = log_feats + anchor_feat.unsqueeze(1)

        return log_feats, anchor_weight


    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs, time_segs):
        log_feats, anchor_weight = self.log2feats(log_seqs, time_segs)

        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        return pos_logits, neg_logits, anchor_weight

    def predict(self, user_ids, log_seqs, item_indices, time_segs):
        log_feats, _ = self.log2feats(log_seqs, time_segs)
        final_feat = log_feats[:, -1, :]

        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev))
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        return logits

class FedAnchorSASRecWO_SAR(nn.Module):
    """
    Time-Decoupled + Learnable Anchor SASRec
    """
    def __init__(self, user_num, item_num, args):
        super(FedAnchorSASRecWO_SAR, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.hidden_units = args.hidden_units

        # =========================
        # Shared Backbone (θ_shared)
        # =========================
        self.item_emb = nn.Embedding(item_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(args.maxlen, args.hidden_units)
        self.emb_dropout = nn.Dropout(args.dropout_rate)

        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            self.attention_layernorms.append(
                nn.LayerNorm(args.hidden_units, eps=1e-8)
            )
            self.attention_layers.append(
                nn.MultiheadAttention(
                    args.hidden_units,
                    args.num_heads,
                    args.dropout_rate
                )
            )
            self.forward_layernorms.append(
                nn.LayerNorm(args.hidden_units, eps=1e-8)
            )
            self.forward_layers.append(
                PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            )

        # ========== Temporal Adapter (θ_temp^k) ==========
        self.time_emb = nn.Embedding(args.time_segment_num, args.hidden_units)

        # --- Step 2: FiLM (gamma & beta) ---
        self.time_mlp_gamma = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units),
            nn.ReLU(),
            nn.Linear(args.hidden_units, args.hidden_units)
        )
        self.time_mlp_beta = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units),
            nn.ReLU(),
            nn.Linear(args.hidden_units, args.hidden_units)
        )

        # --- Step 4: Residual weight α_t ---
        self.time_alpha = nn.Sequential(
            nn.Linear(args.hidden_units, 1),
            nn.Sigmoid()
        )

        # =========================
        # Learnable Semantic Anchors
        # =========================
        self.anchor_num = args.anchor_num  # e.g. 8 / 16
        self.anchor_emb = nn.Parameter(
            torch.randn(self.anchor_num, args.hidden_units)
        )

        self.anchor_query = nn.Linear(args.hidden_units, args.hidden_units)
        self.anchor_key = nn.Linear(args.hidden_units, args.hidden_units)


    def anchor_routing(self, log_feats):
        """
        log_feats: (B, T, C)
        return:
            anchor_feat: (B, C)
            anchor_weight: (B, A)
        """
        # 使用最后一个时刻作为 query
        q = self.anchor_query(log_feats[:, -1, :])   # (B, C)
        k = self.anchor_key(self.anchor_emb)          # (A, C)

        attn_score = torch.matmul(q, k.T) / (self.hidden_units ** 0.5)
        anchor_weight = F.softmax(attn_score, dim=-1)  # (B, A)

        anchor_feat = torch.matmul(anchor_weight, self.anchor_emb)  # (B, C)
        return anchor_feat, anchor_weight

    # 时间解耦 + 锚点注入
    def log2feats(self, log_seqs, time_segs):
        """
        log_seqs: (B, T)
        time_segs: (B,)
        """
        B, T = log_seqs.shape

        # ----- Embedding Layer -----
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        seqs *= self.hidden_units ** 0.5

        positions = np.tile(np.arange(T), [B, 1])
        seqs += self.pos_emb(torch.LongTensor(positions).to(self.dev))
        seqs = self.emb_dropout(seqs)

        # ===== Temporal Adapter Preparation =====
        time_emb = self.time_emb(torch.LongTensor(time_segs).to(self.dev))  # (B, C)

        gamma = self.time_mlp_gamma(time_emb).unsqueeze(1)   # (B, 1, C)
        beta  = self.time_mlp_beta(time_emb).unsqueeze(1)    # (B, 1, C)

        alpha = self.time_alpha(time_emb).unsqueeze(1)       # (B, 1, 1)

        # ===== Step 2 + 3 + 4: Initial FiLM Modulation =====
        seqs = seqs * (1 + alpha * gamma) + alpha * beta
        # ----- Masking -----
        timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.dev)
        seqs *= ~timeline_mask.unsqueeze(-1)
        # ----- Causal Attention Mask -----
        tl = seqs.shape[1]
        attention_mask = ~torch.tril(
            torch.ones((tl, tl), dtype=torch.bool, device=self.dev)
        )

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)  # (T, B, C)

            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](
                Q, seqs, seqs, attn_mask=attention_mask
            )
            seqs = Q + mha_outputs
            seqs = torch.transpose(seqs, 0, 1)  # (B, T, C)

            # ---- Temporal Modulation Again (Block-level) ----
            seqs = seqs * (1 + alpha * gamma) + alpha * beta

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *= ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs)

        # ===== Anchor Routing & Fusion =====
        anchor_feat, anchor_weight = self.anchor_routing(log_feats)
        log_feats = log_feats
        # log_feats = log_feats + anchor_feat.unsqueeze(1)

        return log_feats, anchor_weight


    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs, time_segs):
        log_feats, anchor_weight = self.log2feats(log_seqs, time_segs)

        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        return pos_logits, neg_logits, anchor_weight

    def predict(self, user_ids, log_seqs, item_indices, time_segs):
        log_feats, _ = self.log2feats(log_seqs, time_segs)
        final_feat = log_feats[:, -1, :]

        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev))
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        return logits

class FedAnchorSASRecwithoutTA(nn.Module):
    """
    Time-Decoupled + Learnable Anchor SASRec
    """
    def __init__(self, user_num, item_num, args):
        super(FedAnchorSASRecwithoutTA, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.hidden_units = args.hidden_units

        # =========================
        # Shared Backbone (θ_shared)
        # =========================
        self.item_emb = nn.Embedding(item_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(args.maxlen, args.hidden_units)
        self.emb_dropout = nn.Dropout(args.dropout_rate)

        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            self.attention_layernorms.append(
                nn.LayerNorm(args.hidden_units, eps=1e-8)
            )
            self.attention_layers.append(
                nn.MultiheadAttention(
                    args.hidden_units,
                    args.num_heads,
                    args.dropout_rate
                )
            )
            self.forward_layernorms.append(
                nn.LayerNorm(args.hidden_units, eps=1e-8)
            )
            self.forward_layers.append(
                PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            )

        # ========== Temporal Adapter (θ_temp^k) ==========
        # self.time_emb = nn.Embedding(args.time_segment_num, args.hidden_units)

        # --- Step 2: FiLM (gamma & beta) ---
        # self.time_mlp_gamma = nn.Sequential(
        #     nn.Linear(args.hidden_units, args.hidden_units),
        #     nn.ReLU(),
        #     nn.Linear(args.hidden_units, args.hidden_units)
        # )
        # self.time_mlp_beta = nn.Sequential(
        #     nn.Linear(args.hidden_units, args.hidden_units),
        #     nn.ReLU(),
        #     nn.Linear(args.hidden_units, args.hidden_units)
        # )

        # --- Step 4: Residual weight α_t ---
        # self.time_alpha = nn.Sequential(
        #     nn.Linear(args.hidden_units, 1),
        #     nn.Sigmoid()
        # )

        # =========================
        # Learnable Semantic Anchors
        # =========================
        self.anchor_num = args.anchor_num  # e.g. 8 / 16
        self.anchor_emb = nn.Parameter(
            torch.randn(self.anchor_num, args.hidden_units)
        )

        self.anchor_query = nn.Linear(args.hidden_units, args.hidden_units)
        self.anchor_key = nn.Linear(args.hidden_units, args.hidden_units)


    def anchor_routing(self, log_feats):
        """
        log_feats: (B, T, C)
        return:
            anchor_feat: (B, C)
            anchor_weight: (B, A)
        """
        # 使用最后一个时刻作为 query
        q = self.anchor_query(log_feats[:, -1, :])   # (B, C)
        k = self.anchor_key(self.anchor_emb)          # (A, C)

        attn_score = torch.matmul(q, k.T) / (self.hidden_units ** 0.5)
        anchor_weight = F.softmax(attn_score, dim=-1)  # (B, A)

        anchor_feat = torch.matmul(anchor_weight, self.anchor_emb)  # (B, C)
        return anchor_feat, anchor_weight

    # 时间解耦 + 锚点注入
    def log2feats(self, log_seqs, time_segs):
        """
        log_seqs: (B, T)
        time_segs: (B,)
        """
        B, T = log_seqs.shape

        # ----- Embedding Layer -----
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        seqs *= self.hidden_units ** 0.5

        positions = np.tile(np.arange(T), [B, 1])
        seqs += self.pos_emb(torch.LongTensor(positions).to(self.dev))
        seqs = self.emb_dropout(seqs)

        # ===== Temporal Adapter Preparation =====
        # time_emb = self.time_emb(torch.LongTensor(time_segs).to(self.dev))  # (B, C)
        #
        # gamma = self.time_mlp_gamma(time_emb).unsqueeze(1)   # (B, 1, C)
        # beta  = self.time_mlp_beta(time_emb).unsqueeze(1)    # (B, 1, C)
        #
        # alpha = self.time_alpha(time_emb).unsqueeze(1)       # (B, 1, 1)

        # ===== Step 2 + 3 + 4: Initial FiLM Modulation =====
        # seqs = seqs * (1 + alpha * gamma) + alpha * beta
        # ----- Masking -----
        timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.dev)
        seqs *= ~timeline_mask.unsqueeze(-1)
        # ----- Causal Attention Mask -----
        tl = seqs.shape[1]
        attention_mask = ~torch.tril(
            torch.ones((tl, tl), dtype=torch.bool, device=self.dev)
        )

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)  # (T, B, C)

            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](
                Q, seqs, seqs, attn_mask=attention_mask
            )
            seqs = Q + mha_outputs
            seqs = torch.transpose(seqs, 0, 1)  # (B, T, C)

            # ---- Temporal Modulation Again (Block-level) ----
            # seqs = seqs * (1 + alpha * gamma) + alpha * beta

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *= ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs)

        # ===== Anchor Routing & Fusion =====
        anchor_feat, anchor_weight = self.anchor_routing(log_feats)
        log_feats = log_feats + anchor_feat.unsqueeze(1)

        return log_feats, anchor_weight


    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs, time_segs):
        log_feats, anchor_weight = self.log2feats(log_seqs, time_segs)

        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        return pos_logits, neg_logits, anchor_weight

    def predict(self, user_ids, log_seqs, item_indices, time_segs):
        log_feats, _ = self.log2feats(log_seqs, time_segs)
        final_feat = log_feats[:, -1, :]

        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev))
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        return logits
