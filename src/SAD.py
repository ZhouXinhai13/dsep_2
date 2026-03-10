import math
import torch
from torch.nn import functional as F
from torch.nn.parameter import Parameter


class SeConvTransR(torch.nn.Module):
    def __init__(self, num_relations, embedding_dim, semantic_dim, input_dropout=0, hidden_dropout=0, feature_map_dropout=0, channels=50, kernel_size=3, num_k=7):
        super(SeConvTransR, self).__init__()
        self.num_k = num_k
        self.inp_drop = torch.nn.Dropout(input_dropout)
        self.hidden_drop = torch.nn.Dropout(hidden_dropout)
        self.feature_map_drop = torch.nn.Dropout(feature_map_dropout)

        self.conv1 = torch.nn.Conv1d(4 + num_k, channels, kernel_size, stride=1, padding=int(math.floor(kernel_size / 2)))
        self.bn0 = torch.nn.BatchNorm1d(4 + num_k)
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.bn2 = torch.nn.BatchNorm1d(embedding_dim)
        self.register_parameter('b', Parameter(torch.zeros(num_relations*2)))
        self.fc = torch.nn.Linear(embedding_dim * channels, embedding_dim)

        self.inverse_projection = torch.nn.Sequential(
            torch.nn.Linear(semantic_dim, semantic_dim),
            torch.nn.GELU(),
            torch.nn.Linear(semantic_dim, semantic_dim),
        )

        self.w2 = torch.nn.Parameter(torch.Tensor(semantic_dim, embedding_dim)).float()
        torch.nn.init.normal_(self.w2)

        self.self_attn = torch.nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=4, batch_first=True)

    def forward(self, embedding, emb_rel, emb_time, triplets, e_e_his_emb=None, partial_embeding=None):
        e1_embedded_all = F.tanh(embedding)
        batch_size = len(triplets)
        e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
        e2_embedded = e1_embedded_all[triplets[:, 2]].unsqueeze(1)

        emb_time_1, emb_time_2 = emb_time
        emb_time_1 = emb_time_1.unsqueeze(1)
        emb_time_2 = emb_time_2.unsqueeze(1)

        r_e_e_his_emb = e_e_his_emb[len(e_e_his_emb)//2:, ]          # [B, k, D_s]
        r_e_e_his_emb = self.inverse_projection(r_e_e_his_emb)        # [B, k, D_s]
        e_e_his_emb = torch.cat([e_e_his_emb[:len(e_e_his_emb)//2, ], r_e_e_his_emb], 0)  # [B*2, k, D_s]
        e_e_his_emb = torch.matmul(e_e_his_emb, self.w2)              # [B*2, k, d]

        static_tokens = torch.cat([e1_embedded, e2_embedded, emb_time_1, emb_time_2], 1)  # [B*2, 4, d]
        stacked_inputs = torch.cat([static_tokens, e_e_his_emb], 1)                        # [B*2, 4+k, d]
        attn_out, _ = self.self_attn(stacked_inputs, stacked_inputs, stacked_inputs)
        stacked_inputs = stacked_inputs + attn_out                     # residual
        stacked_inputs = self.bn0(stacked_inputs)
        x = self.inp_drop(stacked_inputs)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        x = self.hidden_drop(x)
        x = self.bn2(x)
        x = F.relu(x)
        if partial_embeding is None:
            x = torch.mm(x, emb_rel.transpose(1, 0))
        else:
            x = torch.mm(x, emb_rel.transpose(1, 0))
            x = torch.mul(x, partial_embeding)
        return x


class SeConvTransE(torch.nn.Module):
    def __init__(self, num_entities, embedding_dim, semantic_dim, input_dropout=0, hidden_dropout=0, feature_map_dropout=0, channels=50, kernel_size=3, num_k=7):

        super(SeConvTransE, self).__init__()
        self.num_k = num_k

        self.inp_drop = torch.nn.Dropout(input_dropout)
        self.hidden_drop = torch.nn.Dropout(hidden_dropout)
        self.feature_map_drop = torch.nn.Dropout(feature_map_dropout)
        self.loss = torch.nn.BCELoss()

        self.conv1 = torch.nn.Conv1d(4 + num_k, channels, kernel_size, stride=1,
                               padding=int(math.floor(kernel_size / 2)))
        self.bn0 = torch.nn.BatchNorm1d(4 + num_k)
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.bn2 = torch.nn.BatchNorm1d(embedding_dim)
        self.register_parameter('b', Parameter(torch.zeros(num_entities)))
        self.fc = torch.nn.Linear(embedding_dim * channels, embedding_dim)
        self.fc1 = torch.nn.Linear(semantic_dim, embedding_dim)
        self.self_attn = torch.nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=4, batch_first=True)

    def forward(self, embedding, emb_rel, emb_time, triplets, e_r_his_emb=None, partial_embeding=None):
        e1_embedded_all = F.tanh(embedding)
        batch_size = len(triplets)
        e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)  # batch_size,1,h_dim
        rel_embedded = emb_rel[triplets[:, 1]].unsqueeze(1)  # batch_size,1,h_dim

        emb_time_1, emb_time_2 = emb_time
        emb_time_1 = emb_time_1.unsqueeze(1)
        emb_time_2 = emb_time_2.unsqueeze(1)

        e_r_his_emb = self.fc1(e_r_his_emb)                                                # [B, k, d]
        static_tokens = torch.cat([e1_embedded, rel_embedded, emb_time_1, emb_time_2], 1)  # [B, 4, d]
        stacked_inputs = torch.cat([static_tokens, e_r_his_emb], 1)                        # [B, 4+k, d]
        attn_out, _ = self.self_attn(stacked_inputs, stacked_inputs, stacked_inputs)
        stacked_inputs = stacked_inputs + attn_out                                          # residual
        stacked_inputs = self.bn0(stacked_inputs)                                           # [B, 4+k, d]
        x = self.inp_drop(stacked_inputs)  # batch_size,2,h_dim
        x = self.conv1(x)  # batch_size,2,h_dim
        x = self.bn1(x)  # batch_size,channels,h_dim
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)  # batch_size,channels*h_dim
        x = self.fc(x)  # batch_size,channels*h_dim
        x = self.hidden_drop(x)  # batch_size,h_dim
        if batch_size > 1:
            x = self.bn2(x)
        x = F.relu(x)
        if partial_embeding is None:
            x = torch.mm(x, e1_embedded_all.transpose(1, 0))
        else:
            x = torch.mm(x, e1_embedded_all.transpose(1, 0))
            x = torch.mul(x, partial_embeding)
        return x

