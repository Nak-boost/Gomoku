import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Actor(nn.Module):
    def __init__(self, board_size=15):
        super(Actor, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(128 * board_size * board_size, 512),
            nn.ReLU(),
            nn.Linear(512, board_size * board_size)   # 输出动作空间大小
        )

    def forward(self, ustate):
        """
        :param unsqueezed state: 棋盘state, batchsize * 1 * boardsize * boardsize
        :return: action_logits: batchsize * (boardsize*boardsize)
        """
        ustate = self.conv_layers(ustate)
        ustate = self.flatten(ustate)
        action_logits = self.fc(ustate)
        return action_logits

    def get_valid_action(self, state, action_logits):
        """
        :param state: 棋盘state, [batchsize, boardsize, boardsize]
        :param action_logits: batchsize * (boardsize*boardsize) 上一个函数得到的action_logits, 要经过mask之后再softmax
        :return: action: batchsize * boardsize * boardsize 把已经有落子的区域mask掉之后取最大值，得到一个落子矩阵，全零只有一点为1。
        :return: policy_prob: [batchsize] 强化学习算法用到的 log(策略动作概率)
        """
        batchsize, boardsize, _ = state.shape
        device = state.device

        valid_action_logits = action_logits.masked_fill(state.reshape(batchsize, -1) != 0, float('-inf'))  # !=表示已经下过的地方，置为-inf，不能再下
        action_probs = F.softmax(valid_action_logits, dim=-1)     # 动作概率分布 [batchsize , bdsize*bdsize]

        dist = torch.distributions.Categorical(action_probs)  # action_probs = π_θ(·|s)
        action_sample = dist.sample()  # [batchsize] 取样，选择当前策略，但是只选到了动作序号，还得变成可用的动作
        policy_prob = dist.log_prob(action_sample)  # batchsize

        # 将动作序号转化为可用动作 [batchsize, boardsize, boardsize]，落点为1，其余为零
        action = torch.zeros(batchsize, boardsize, boardsize, device=action_probs.device)
        action_r = action_sample // boardsize  # [batchsize] pytorch的reshape是按行展开的
        action_c = action_sample % boardsize
        batch_idx = torch.arange(batchsize)
        action[batch_idx, action_r, action_c] = 1

        if state [0, action_r[0], action_c[0]] != 0 :
            error = 1  # 准备下棋的地方已经有棋子了
            error = 2

        return action, policy_prob


class Critic(nn.Module):
    def __init__(self, board_size=15):
        super(Critic, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(128 * board_size * board_size, 512),
            nn.ReLU(),
            nn.Linear(512, 1)   # 输出一个标量 V(s)
        )

    def forward(self, ustate):
        ustate = self.conv_layers(ustate)
        ustate = self.flatten(ustate)
        value = self.fc(ustate)
        return value
