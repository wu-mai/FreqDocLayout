# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
# Minimal subset for HyperACE only

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ✅ 修改成你工程里 Conv / DSConv 的实际导入路径
from .conv import Conv, DSConv


# -----------------------------
# Lightweight blocks required
# -----------------------------
class DSBottleneck(nn.Module):
    """
    Depthwise Separable Bottleneck (轻量瓶颈)
    """
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = DSConv(c1, c_, k1, s=1, p=None, d=1)
        self.cv2 = DSConv(c_, c2, k2, s=1, p=None, d=d2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class DSC3k(nn.Module):
    """
    C3 结构的极简复刻版（不继承原 C3），内部用 DSBottleneck 作为堆叠块。
    用法和维度行为与原 C3 类似：输出通道 = c2，空间尺寸不变。
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k1=3, k2=5, d2=1):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[
            DSBottleneck(c_, c_, shortcut=shortcut, e=1.0, k1=k1, k2=k2, d2=d2)
            for _ in range(n)
        ])
        self.cv3 = Conv(2 * c_, c2, 1)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


# -----------------------------
# Hypergraph computation stack
# -----------------------------
class AdaHyperedgeGen(nn.Module):
    """
    自适应超边生成器：根据全局上下文生成超边原型，并得到节点-超边参与度矩阵 A (B, N, E)
    """
    def __init__(self, node_dim, num_hyperedges, num_heads=4, dropout=0.1, context="both"):
        super().__init__()
        self.num_heads = num_heads
        self.num_hyperedges = num_hyperedges
        self.head_dim = node_dim // num_heads
        self.context = context

        self.prototype_base = nn.Parameter(torch.Tensor(num_hyperedges, node_dim))
        nn.init.xavier_uniform_(self.prototype_base)

        if context in ("mean", "max"):
            self.context_net = nn.Linear(node_dim, num_hyperedges * node_dim)
        elif context == "both":
            self.context_net = nn.Linear(2 * node_dim, num_hyperedges * node_dim)
        else:
            raise ValueError("context must be one of ['mean', 'max', 'both']")

        self.pre_head_proj = nn.Linear(node_dim, node_dim)
        self.dropout = nn.Dropout(dropout)
        self.scaling = math.sqrt(self.head_dim)

    def forward(self, X):  # X: (B, N, D)
        B, N, D = X.shape
        if self.context == "mean":
            context_cat = X.mean(dim=1)
        elif self.context == "max":
            context_cat, _ = X.max(dim=1)
        else:
            avg_context = X.mean(dim=1)
            max_context, _ = X.max(dim=1)
            context_cat = torch.cat([avg_context, max_context], dim=-1)

        prototype_offsets = self.context_net(context_cat).view(B, self.num_hyperedges, D)
        prototypes = self.prototype_base.unsqueeze(0) + prototype_offsets  # (B, E, D)

        X_proj = self.pre_head_proj(X)  # (B, N, D)
        X_heads = X_proj.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)         # (B, H, N, Hd)
        proto_heads = prototypes.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, E, Hd)

        X_heads_flat = X_heads.reshape(B * self.num_heads, N, self.head_dim)               # (BH, N, Hd)
        proto_heads_flat = proto_heads.reshape(B * self.num_heads, self.num_hyperedges, self.head_dim).transpose(1, 2)  # (BH, Hd, E)

        logits = torch.bmm(X_heads_flat, proto_heads_flat) / self.scaling                  # (BH, N, E)
        logits = logits.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1)        # (B, N, E)
        logits = self.dropout(logits)
        # 原代码使用 dim=1（按 N 归一化），这里保持一致；若想按超边归一化可改为 dim=-1
        return F.softmax(logits, dim=1)                                                    # (B, N, E)


class AdaHGConv(nn.Module):
    """
    自适应超图卷积：V->E->V 两步消息传递，带残差
    """
    def __init__(self, embed_dim, num_hyperedges=16, num_heads=4, dropout=0.1, context="both"):
        super().__init__()
        self.edge_generator = AdaHyperedgeGen(embed_dim, num_hyperedges, num_heads, dropout, context)
        self.edge_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU())
        self.node_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU())

    def forward(self, X):  # X: (B, N, D)
        A = self.edge_generator(X)                # (B, N, E)
        He = torch.bmm(A.transpose(1, 2), X)      # (B, E, D)   vertex -> edge
        He = self.edge_proj(He)
        X_new = torch.bmm(A, He)                  # (B, N, D)   edge -> vertex
        X_new = self.node_proj(X_new)
        return X_new + X


class AdaHGComputation(nn.Module):
    """
    对 4D feature map 的包装：展平为 token -> AdaHGConv -> 还原回 (B, C, H, W)
    """
    def __init__(self, embed_dim, num_hyperedges=16, num_heads=8, dropout=0.1, context="both"):
        super().__init__()
        self.embed_dim = embed_dim
        self.hgnn = AdaHGConv(embed_dim, num_hyperedges, num_heads, dropout, context)

    def forward(self, x):  # x: (B, C, H, W)
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)     # (B, N, C)
        tokens = self.hgnn(tokens)
        return tokens.transpose(1, 2).view(B, C, H, W)


class C3AH(nn.Module):
    """
    C3-style + 自适应超图分支
    输入：x (B, c1, H, W)，输出： (B, c2, H, W)
    """
    def __init__(self, c1, c2, e=1.0, num_hyperedges=8, context="both"):
        super().__init__()
        c_ = int(c2 * e)
        assert c_ % 16 == 0, "AdaHGComputation 的通道数需要是 16 的倍数（用于设定多头数）"
        num_heads = c_ // 16
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = AdaHGComputation(
            embed_dim=c_,
            num_hyperedges=num_hyperedges,
            num_heads=num_heads,
            dropout=0.1,
            context=context,
        )
        self.cv3 = Conv(2 * c_, c2, 1)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


# -----------------------------
# Multi-scale fuse + HyperACE
# -----------------------------
class FuseModule(nn.Module):
    """
    三尺度融合：把 [x_small, x_mid, x_large] 对齐到 mid 尺度后 concat，再 1x1 融合到 c_in
    约定：三路输入的通道数一致 = c_in
    """
    def __init__(self, c_in, channel_adjust=False):
        super().__init__()
        self.downsample = nn.AvgPool2d(kernel_size=2)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        # 原始版本 channel_adjust=True 分支用 4*c_in 似乎是笔误；这里统一用 3*c_in -> c_in
        self.conv_out = Conv(3 * c_in, c_in, 1)

    def forward(self, x_list):
        # x_list: [x_small(2x), x_mid(1x), x_large(0.5x)]  —— 尺度相邻
        x1_ds = self.downsample(x_list[0])  # -> mid
        x3_up = self.upsample(x_list[2])    # -> mid
        x_cat = torch.cat([x1_ds, x_list[1], x3_up], dim=1)
        return self.conv_out(x_cat)


class HyperACE(nn.Module):
    """
    Hypergraph-based Adaptive Correlation Enhancement (HyperACE)

    入参：
      - X: list[Tensor] = [feat_small, feat_mid, feat_large]，三路通道相同 = c1
      - c1: 三路输入的通道数
      - c2: 输出通道数
    """
    def __init__(
        self,
        c1,
        c2,
        n=1,
        num_hyperedges=8,
        dsc3k=True,
        shortcut=False,
        e1=0.5,
        e2=1.0,
        context="both",
        channel_adjust=True,
    ):
        super().__init__()
        self.c = int(c2 * e1)
        self.fuse = FuseModule(c1, channel_adjust)

        # split & mix
        self.cv1 = Conv(c1, 3 * self.c, 1, 1)                  # 对齐到 3 份
        self.branch1 = C3AH(self.c, self.c, e2, num_hyperedges, context)
        self.branch2 = C3AH(self.c, self.c, e2, num_hyperedges, context)

        # 低阶分支（可选 DSC3k 或 DSBottleneck 堆叠）
        self.m = nn.ModuleList(
            DSC3k(self.c, self.c, 2, shortcut, k1=3, k2=7) if dsc3k
            else DSBottleneck(self.c, self.c, shortcut=shortcut)
            for _ in range(n)
        )

        # 融合输出
        self.cv2 = Conv((4 + n) * self.c, c2, 1)               # 3 路切片 + 两个 C3AH + n 个块

    def forward(self, X):
        """
        X: [x1, x2, x3]  —— x2 的空间尺寸是目标尺度；x1 会被 2x 下采样，x3 会被 2x 上采样到与 x2 对齐。
        三路输入的通道数必须一致 = c1。
        """
        x = self.fuse(X)                                       # (B, c1, Hm, Wm)
        y = list(self.cv1(x).chunk(3, 1))                      # 3 份 (B, c, Hm, Wm)
        out1 = self.branch1(y[1])
        out2 = self.branch2(y[1])

        # 堆叠的轻量块串行作用在最后一份 y[-1] 上
        y.extend(m(y[-1]) for m in self.m)

        # 用 C3AH 的两个输出替换/追加
        y[1] = out1
        y.append(out2)

        return self.cv2(torch.cat(y, 1))
