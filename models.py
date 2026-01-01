import torch
import torch.nn as nn
from torch.distributions import Normal


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super(PolicyNetwork, self).__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        self.mean = nn.Linear(hidden, act_dim)

        self.std = nn.Sequential(
            nn.Linear(hidden, act_dim),
            nn.Softplus(),
        )

    def forward(self, obs):
        x = self.backbone(obs)
        mean = self.mean(x)
        std = self.std(x)
        return mean, std

    def sample(self, obs):
        mean, std = self(obs)
        dist = Normal(mean, std)
        act_raw = dist.rsample()
        log_prob_raw = dist.log_prob(act_raw)
        act = torch.tanh(act_raw)
        log_prob = log_prob_raw - torch.log(1 - act.pow(2) + 1e-6) #-> action이 1이나 -1에 매우 가까워지는 것을 방지함.
        log_prob = log_prob.sum(dim=1, keepdim=True)

        return act, log_prob

class SoftQNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super(SoftQNetwork, self).__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )

        self.value = nn.Sequential(
            nn.Linear(hidden, 1)
        )

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim = 1)
        x = self.backbone(x)
        q = self.value(x)

        return q
    
class SoftVNetwork(nn.Module):
    def __init__(self, obs_dim, hidden):
        super(SoftVNetwork, self).__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )

        self.value = nn.Sequential(
            nn.Linear(hidden, 1)
        )

    def forward(self, obs):
        x = self.backbone(obs)
        v = self.value(x)

        return v