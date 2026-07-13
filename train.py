import torch
import os
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime
from IPython.display import clear_output
from Envs import Gomoku_agent, Reward_compute
from NNs import Actor, Critic


def batch_train(agent, actor, critic, time_str, start_ep=0, num_episodes=1000, gamma=0.99, lr=1e-4):

    batchsize = agent.batchsize
    boardsize = agent.boardsize
    device = agent.device
    actor.to(device)
    critic.to(device)
    actor_optim = optim.Adam(actor.parameters(), lr=lr)
    critic_optim = optim.Adam(critic.parameters(), lr=lr)

    rewards, actor_losses, critic_losses = [], [], []  # 训练数据保存

    for ep in range(start_ep, num_episodes):
        agent.reset()  # reset为全空棋盘
        state = agent.state  # [B, N, N]
        dones = torch.zeros(batchsize, dtype=torch.bool, device=device)
        cur_step = torch.zeros(batchsize, dtype=torch.int, device=device)
        total_reward = torch.zeros(batchsize, dtype=torch.float, device=device)

        while not dones.all():
            
            # 获取当前状态，计算动作action
            ustate = state.unsqueeze(1)
            action_logits = actor(ustate)  # action logits: [B, N*N]
            action, policy_prob = actor.get_valid_action(state, action_logits)  # action: 0-1, [B, N, N], policy_prob: [B]
            # action [batchsize, bdsize, bdsize], policy_prob [batchsize, bdsize, bdsize]
            reward, winflags = Reward_compute(state, action, cur_step)  # 计算奖励和该步是否获胜，都为 [batchsize]

            # compute next_state
            action = action * (~dones).float().view(-1,1,1)  # 已经结束的棋局 action 为全 0
            next_state = state + action
            total_reward += reward * (~dones)  # [B] 已经结束的棋局 total reward增加0

            # critic 
            value = critic(ustate).squeeze(-1)                 # [B]
            next_value = critic(next_state.unsqueeze(1)).squeeze(-1) # [B]
            next_value = next_value * (~dones)  # 已经结束的棋局 next_value = 0

            # 参数网络更新
            # Advantage
            td_target = reward + gamma * next_value
            advantage = td_target - value
            # Critic更新
            critic_loss = advantage.pow(2).mean()
            critic_optim.zero_grad()
            critic_loss.backward()
            critic_optim.step()
            # Actor更新
            actor_loss = -(policy_prob * advantage.detach()).mean()
            actor_optim.zero_grad()
            actor_loss.backward()
            actor_optim.step()


            # 显示当前棋盘，第一步cur_step = 0，后续每次加一
            batch_idx = 0  # 要显示的棋盘编号
            if cur_step[batch_idx] % 2 == 0:
                show_board(next_state, cur_step[batch_idx], batch_idx)
            else:
                show_board(-next_state, cur_step[batch_idx], batch_idx)
            # 下棋步数更新
            cur_step += 1
            # 状态更新
            state = -next_state  # 自己和自己下，下一次要转换位置，Agent永远在+1视角，轮到对方时将 state乘以-1即可。
            dones = dones | winflags  # 获胜即结束，把获胜的例子并上。


        print(f"Episode {ep}: avg_reward = {total_reward.mean():.3f}")

        # 每个episode结束后保存数据
        rewards.append(total_reward.mean().item())
        actor_losses.append(actor_loss.item())
        critic_losses.append(critic_loss.item())

        if ep % 500 == 0:
            current_ep = ep
            # 保存模型参数
            ck_path = f"Checkpoints/model_{time_str}_{current_ep}.pt"
            torch.save({
                'actor': actor.state_dict(),
                'critic': critic.state_dict(),
                'episode': current_ep
            }, ck_path)
            # 保存训练数据
            df = pd.DataFrame({
                "reward": rewards,
                "actor_loss": actor_losses,
                "critic_loss": critic_losses
            })
            log_path = f"Logs/train_log_ep{current_ep}_{time_str}.csv"
            df.to_csv(log_path, index=False)



def plot_training(rewards, actor_losses, critic_losses):
    clear_output(wait=True)  # 清除上次图
    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.plot(rewards)
    plt.title("Reward")

    plt.subplot(1,3,2)
    plt.plot(actor_losses)
    plt.title("Actor Loss")

    plt.subplot(1,3,3)
    plt.plot(critic_losses)
    plt.title("Critic Loss")

    plt.show()

def show_board(state, cur_step, batch_idx=0):
    # 红+1 -> 蓝-1 的state显示，棋盘无网格
    board = state[batch_idx].cpu().numpy()  # [N,N]
    plt.imshow(board, cmap='bwr', origin='upper')
    plt.title(f"Batch index: {batch_idx} cur_step: {cur_step}" )
    plt.grid(True)
    plt.draw()  # 画出当前图像
    plt.pause(0.1)  # 暂停0.1秒，不阻塞程序
    plt.clf()  # 清除上一个图像（否则会叠加）

