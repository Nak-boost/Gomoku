import torch
import numpy as np
from NNs import Actor, Critic

class Gomoku_agent():  # 五子棋
    def __init__(self, batchsize, boardsize, device):
        self.batchsize = batchsize  # batch size
        self.boardsize = boardsize  # 棋盘大小，标准大小
        self.device = device
        self.state = torch.zeros(boardsize, boardsize, device = device)  # 初始化棋盘
        # 矩阵表示棋盘上的黑白棋子值，+1 表示黑棋，-1表示白棋

    def reset(self):  # 棋盘归零
        self.state = torch.zeros(self.batchsize, self.boardsize, self.boardsize, device=self.device)


def Reward_compute_v0(state, op_action, action, startflg):  # 检测Reward的规则函数
    """
    :param state: boardsize * boardsize 的 tensor，表示当前棋盘情况
    :param op_action: 对方的上一步动作， boardsize * boardsize 的tensor，除了下棋的位置其他全是0
    :param action: 在当前state下采取的动作
    :param startflg: 是否先手标志位
    :return: total_reward, 当前action的总体reward
    :return: winflag, 判断我方下完这一步是否获胜
    """
    reward = 0

    if start_flg :  # 是否是先手，棋盘全空
        if action[8,8] == 1:  # 下中间位置给reward，其余惩罚
            reward = 5
        else:
            reward = -5

    # 我方胜利reward：
    # 如果有四个棋子连一起，一定补全五个，不补全给惩罚
    # 尽量离自己的棋子更近
    # 尽量跟自己的棋子在一条线上

    # 对方失败reward：
    # 对方有三个/四个棋子连一起，一定堵截一头，不堵截给惩罚
    # 尽量离对面的棋子更近？
    # 尽量堵截在对方棋子的大致连线的交线处。


    # 获取action下棋的位置r,c
    idx = torch.nonzero(action).squeeze(0)
    r, c = idx
    r = int(r)
    c = int(c)

    # =================以下为对我方正向的奖励reward=========================
    # 检测下当前action之后我方连线情况
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    direction_reward = torch.zeros(4)  # 四个方向的下棋连续性reward
    direction_consis_count = torch.ones((4,2))  # 四个方向连续棋子个数累计

    for di in range(0, 4):  # 四个方向，横竖两斜
        dr, dc = directions[di]
        for sign in [-1, 1]:  # 遍历给定方向的前后
            nr, nc = r, c
            consis_flag = 1
            for _ in range(self.boardsize/2+1):
                nr += sign * dr
                nc += sign * dc
                if 0 <= nr < self.boardsize and 0 <= nc < self.boardsize: # 有效棋盘内位置
                    if self.board[nr, nc] == 1:  # 相同棋子
                        if consis_flag:  # 计算连续棋子
                            direction_consis_count[(sign+1)/2, di] += 1

                        now_distance = max(abs(nr-r),abs(nc-c))  # 当前棋子与action位置棋子的距离
                        consistency_reward = consis_flag * torch.exp(now_distance)  # 连续性奖励，如连续，则连续越多奖励越高，如不连续则为零
                        direction_reward[di] += 5 * torch.exp(-now_distance) + consistency_reward  # 5 只是系数
                    else: # 不同棋子或无棋子
                        consis_flag = 0

    direction_consis_count_total = torch.sum(direction_consis_count, dim=1)
    winflag = (direction_consis_count_total >= 5).any()
    win_reward  = 30 * winflag.float()
    total_d_reward = sum(direction_reward)
    # =================以上为对我方正向的奖励reward=========================

    # =================以下为对敌方负向的奖励reward=========================
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    op_direction_reward = torch.zeros(4)  # 阻断地方四个方向的下棋连续性的reward

    for di in range(0, 4):  # 四个方向，横竖两斜
        dr, dc = directions[di]
        for sign in [-1, 1]:  # 遍历给定方向的前后
            nr, nc = r, c
            consis_flag = 1
            for _ in range(self.boardsize / 2 + 1):
                nr += sign * dr
                nc += sign * dc
                if 0 <= nr < self.boardsize and 0 <= nc < self.boardsize:  # 有效棋盘内位置
                    if self.board[nr, nc] == -1:  # 敌方，不同棋子
                        now_distance = max(abs(nr - r), abs(nc - c))  # 当前棋子与action位置棋子的距离
                        consistency_reward = consis_flag * torch.exp(now_distance)  # 连续性奖励，如连续，则连续越多奖励越高，如不连续则为零
                        op_direction_reward[di] += 5 * torch.exp(-now_distance) + consistency_reward  # 5 只是系数
                    else:  # 我方棋子或无棋子
                        consis_flag = 0
    op_total_d_reward = sum(op_direction_reward)
    # =================以上为对敌方负向的奖励reward=========================

    total_reward = win_reward + total_d_reward + op_total_d_reward
    return total_reward, winflag


def Reward_compute(state, action, cur_step, max_step=4):
    """
    :param state: Tensor [B, N, N], values in {1, -1, 0}
    :param action: Tensor [B, N, N], one-hot 掩码（每 batch 仅一个 1 表示落子位置）
    :param cur_step: Tensor [B], 表示当前步数。
    :param max_step: int, 向落子两侧最多检查多少步(默认4)
    :return: total_reward: Tensor [B] (float)
    :return: winflags: Tensor [B] (bool) 获胜标志
    """

    B, N, _ = state.shape
    device = state.device
    dtype = state.dtype

    # 当前action落子在state棋盘中的横纵坐标
    flat_idx = action.view(B, -1).argmax(dim=1)   # [B]
    r = (flat_idx // N).long()  # [B]
    c = (flat_idx % N).long()   # [B]

    # 方向/符号/步数组合 (broadcast-friendly tensors)
    drs = torch.tensor([1, 0, 1, 1], device=device, dtype=torch.long)   # 4 个方向的行坐标
    dcs = torch.tensor([0, 1, 1, -1], device=device, dtype=torch.long)  # 4 个方向的列坐标
    signs = torch.tensor([-1, 1], device=device, dtype=torch.long)     # 一个方向的正负方向
    steps = torch.arange(1, max_step + 1, device=device, dtype=torch.long)  # S， 这里arrange起始点是1，说明后续计算连续点时不含该步落子

    # reshape for broadcast: r: [B,1,1,1], dr: [1,4,1,1], signs:[1,1,2,1], steps:[1,1,1,S]
    r_b = r.view(B, 1, 1, 1)
    c_b = c.view(B, 1, 1, 1)
    dr = drs.view(1, 4, 1, 1)
    dc = dcs.view(1, 4, 1, 1)
    sgn = signs.view(1, 1, 2, 1)
    stp = steps.view(1, 1, 1, -1)

    # 目标坐标
    r_detect = r_b + sgn * stp * dr   # [B,4,2,S] 当前落子位置 + 在某个方向的某步数，相当于一共检测4*2*Steps个落点
    c_detect = c_b + sgn * stp * dc   # [B,4,2,S]
    # 判断有效性并 clamp 到合法索引以便 indexing
    valid_pos_mask = (r_detect >= 0) & (r_detect < N) & (c_detect >= 0) & (c_detect < N)  # bool [B,4,2,S]
    r_clamped = r_detect.clamp(0, N - 1).long().reshape(-1)   # flatten
    c_clamped = c_detect.clamp(0, N - 1).long().reshape(-1)
    # batch_idx: [B, 4, 2, S] tensor，每个位置都是所属batch的idx
    batch_idx = torch.arange(B, device=device).view(B, 1, 1, 1).expand(B, 4, 2, steps.size(0)).reshape(-1)
    # 取出这些点的棋子值, 然后 reshape 回 [B,4,2,S]
    vals = state[batch_idx, r_clamped, c_clamped].reshape(B, 4, 2, steps.size(0))

    # 分离出我方与敌方落子，并把越界位置mask为 False
    vals_bool = (vals == 1) & valid_pos_mask
    op_vals_bool = (vals == -1) & valid_pos_mask

    # prefix contiguous product: [B,4,2,S] 在最后一个维度上是 从落点出发，某个方向，某个正负，一共走steps步（不含落子）的落子情况
    # 落子为1，没落子为0，因此用累乘，遇到不连续者就断了。
    # 最后把该行所有加起来就是该方向该正负最大连续个数。
    # 但是这种计算方法只能计算一次连续的，即使后面有只中断一个位置的连续区域也无法计算了。
    vals = vals_bool.float()  # [B,4,2,S]
    prefix = vals.cumprod(dim=-1)  # [B,4,2,S]
    op_vals = op_vals_bool.float()
    op_prefix = op_vals.cumprod(dim=-1)
    counts_per_side = prefix.sum(dim=-1)   # [B,4,2] 每侧连续数（不含落子）
    counts_per_dir = 1.0 + counts_per_side.sum(dim=-1)  # 含落子：[B,4]
    # winflag: 我方落子某方向达到 5 （含本步落子）
    winflags = (counts_per_dir >= 5).any(dim=1)  # [B] bool
    win_reward = winflags.float() * 30.0  # 胜利reward

    # reward计算：距离加权求和，连续越多奖励越高，exp增长
    # 我方连续与断对方连续
    steps_f = steps.float().view(1, 1, 1, -1)  # [1,1,1,S]
    weights = torch.pow(steps_f,2)             # [1,1,1,S]  连接己方给平方
    op_weights = torch.exp(steps_f)          # [1,1,1,S]  阻截对面给exp，这个奖励偏防守一些，目前没想到要求对面三连要一定堵住的计算复杂度低的实现方法，
    weighted_per_dir = (prefix * weights).sum(dim=-1).sum(dim=-1)  # sum over steps & signs -> [B,4]
    weighted_op_per_dir = (op_prefix * op_weights).sum(dim=-1).sum(dim=-1)  # [B,4]
    my_reward = weighted_per_dir.sum(dim=1)   # [B]
    op_reward = weighted_op_per_dir.sum(dim=1)   # [B]

    # 先手中心奖励, 仅当 cur_step=0表示先手棋盘为空时
    center = N // 2
    first_hand = cur_step == 0  # [B] bool
    center_hit = ((r == center) & (c == center))  # [B] bool
    center_reward = (center_hit & first_hand).float() * 5.0 + \
                    (~center_hit & first_hand).float() * (-5.0)

    c = 1
    op_c = 1  # 调整阻断对方以及连接我方的奖励权重
    total_reward = center_reward + win_reward + c*my_reward + op_c*op_reward

    return total_reward, winflags



