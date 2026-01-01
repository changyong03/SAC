import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os

from torch.optim import Adam
from config import SacConfig

from replay_buffer import ReplayBuffer

from models import PolicyNetwork
from models import SoftQNetwork
from models import SoftVNetwork

from replay_buffer import ReplayBuffer

import wandb
import gymnasium as gym

class Trainer:
    def __init__(self, config: SacConfig, device=None):
        self.config = config
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else :
            device = torch.device('cpu')

        wandb.init(
            project = "sac",
            config = config.__dict__,
            reinit = True
        )

        self.device = device
        self.env = gym.make(self.config.env_name)


        obs_dim = self.env.observation_space.shape[0] #11 #sahpe (11,)
        act_dim = self.env.action_space.shape[0] #3 [hip, knee, ankle]

        self.policy  = PolicyNetwork(obs_dim, act_dim, self.config.hidden).to(self.device)
        self.policy_optimizer = Adam(self.policy.parameters(), lr = self.config.lr)

        self.q1 = SoftQNetwork(obs_dim, act_dim, self.config.hidden).to(self.device)
        self.q1_optimizer = Adam(self.q1.parameters(), lr = self.config.lr)

        self.q2 = SoftQNetwork(obs_dim, act_dim, self.config.hidden).to(self.device)
        self.q2_optimizer = Adam(self.q2.parameters(), lr = self.config.lr)
    
        self.value = SoftVNetwork(obs_dim, self.config.hidden).to(self.device)
        self.value_optimizer = Adam(self.value.parameters(), lr = self.config.lr)

        self.target_value = SoftVNetwork(obs_dim, self.config.hidden).to(self.device)
        self.target_value.load_state_dict(self.value.state_dict()) # => duplicate target value network

        self.replaybuffer = ReplayBuffer(obs_dim, act_dim, self.config.buffer_size)

        self.alpha = self.config.alpha


    def target_value_update(self):
        for soft_v_param, target_v_param in zip(self.value.parameters(),  self.target_value.parameters()) :
            target_v_param.data = self.config.tau * soft_v_param + (1-self.config.tau) * target_v_param

    #update parameter 구현

    def update_parameters(self, batch_size):
        states, actions, rewards, next_states, masks = self.replaybuffer.sample(batch_size)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device).unsqueeze(1) #(batchsize, 1)
        next_states = torch.FloatTensor(next_states).to(self.device)
        masks = torch.FloatTensor(masks).to(self.device).unsqueeze(1) #(batchsize, 1)

        #V update
        with torch.no_grad():
            actions, log_probs = self.policy.sample(states)
            q1_next_target = self.q1(states, actions)
            q2_next_target = self.q2(states, actions)
            min_q_next_target = torch.min(q1_next_target, q2_next_target)

            v_target = min_q_next_target - self.alpha * log_probs

        v_pred = self.value(states)
        v_loss = F.mse_loss(v_pred, v_target)

        self.value_optimizer.zero_grad()
        v_loss.backward()
        self.value_optimizer.step()


        #Q update
        with torch.no_grad():
            target_v_value = self.target_value(next_states)
            q_target = rewards + self.config.gamma * masks * target_v_value #next step도 고려

        q1_pred = self.q1(states, actions)
        q2_pred = self.q2(states, actions)

        q1_loss = F.mse_loss(q1_pred, q_target)
        q2_loss = F.mse_loss(q2_pred, q_target)

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        #policy update
        pi, log_pi = self.policy.sample(states)

        q1_pi = self.q1(states, pi)
        q2_pi = self.q2(states, pi)

        min_q_pi = torch.min(q1_pi, q2_pi)
        policy_loss = torch.mean(log_pi - min_q_pi)

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        #target value update
        self.target_value_update()

    def train(self, max_steps = None):
        if max_steps is None:
            max_steps = self.config.max_steps 
        state, _ = self.env.reset()
        episode_reward = 0
        episode_steps = 0
        total_steps = 0
        for step in range(1, max_steps + 1):
            total_steps += 1
            if step < self.config.start_steps:
                action = self.env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).to(self.device).unsqueeze(0)
                    
                    action_tensor, _ = self.policy.sample(state_tensor)
                    
                    action = action_tensor.cpu().numpy()[0]
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            mask = not terminated
            
            episode_reward += reward
            episode_steps += 1

            # mask = 1.0 if truncated else float(not done)
            
            self.replaybuffer.push(state, action, reward, next_state, mask)

            state = next_state
            if step >= self.config.update_after and step % self.config.update_every == 0:
                self.update_parameters(self.config.batch_size)

            if done:
                wandb.log({
                    "train/episode_reward": episode_reward,
                    "train/episode_length": episode_steps,
                    "train/total_steps": total_steps
                })
                print(f"Step: {total_steps}, Reward: {episode_reward:.2f}")

                state, _ = self.env.reset()
                episode_reward = 0
                episode_steps = 0

        print("Training finished.")

if __name__ == "__main__":
    config = SacConfig()
    trainer = Trainer(config)
    trainer.train()