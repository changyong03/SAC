import random
import numpy as np
from collections import deque

class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, max_size):
        self.replay = deque(maxlen=max_size) 

    def push(self, obs, act, reward, next_obs, done):
        self.replay.append((obs, act, reward, next_obs, done))

    def sample(self, sample_n):
        batch_tuples = random.sample(self.replay, k=sample_n)
        batch_unzipped = list(zip(*batch_tuples))
        
        obs_batch = np.array(batch_unzipped[0])
        act_batch = np.array(batch_unzipped[1])
        reward_batch = np.array(batch_unzipped[2])
        next_obs_batch = np.array(batch_unzipped[3])
        done_batch = np.array(batch_unzipped[4])

        return obs_batch, act_batch, reward_batch, next_obs_batch, done_batch


    
