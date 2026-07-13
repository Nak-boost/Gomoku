import os
import torch
from NNs import Actor, Critic
from Envs import Gomoku_agent, Reward_compute
from train import batch_train
from datetime import datetime

log_dir = "Logs"
os.makedirs(log_dir, exist_ok=True)
check_dir = "Checkpoints"
os.makedirs(check_dir, exist_ok=True)

# 初始化
boardsize = 15
batchsize = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

agent = Gomoku_agent(batchsize, boardsize, device)
actor = Actor(boardsize)
critic = Critic(boardsize)

start_ep = 0
checkpoint_path = "Checkpoints/model.pt"

# 如果checkpoint存在
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    actor.load_state_dict(checkpoint['actor'])
    critic.load_state_dict(checkpoint['critic'])
    start_ep = checkpoint['episode']
    print(f"Loaded checkpoint from episode {start_ep}")

# 训练
time_str = datetime.now().strftime("%Y%m%d_%H%M")
batch_train(agent, actor, critic, time_str, start_ep=start_ep, num_episodes=5000)

