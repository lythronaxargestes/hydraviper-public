import numpy as np
from torch import Tensor
from torch.autograd import Variable

class MADDPGBuffer:
    def __init__(self, max_steps, num_agents, obs_dims, ac_dims, seed=1):
        self.max_steps = max_steps
        self.num_agents = num_agents
        self.obs_buffs = []
        self.ac_buffs = []
        self.rew_buffs = []
        self.next_obs_buffs = []
        self.done_buffs = []
        for odim, adim in zip(obs_dims, ac_dims):
            self.obs_buffs.append(np.zeros((max_steps, odim)))
            self.ac_buffs.append(np.zeros((max_steps, adim)))
            self.rew_buffs.append(np.zeros(max_steps))
            self.next_obs_buffs.append(np.zeros((max_steps, odim)))
            self.done_buffs.append(np.zeros(max_steps))

        self.filled_i = [0 for _ in range(num_agents)]
        self.curr_i = [0 for _ in range(num_agents)]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return np.min(self.filled_i)

    def push(self, observations, actions, rewards, next_observations, dones, indices=None):
        if indices is not None:
            if isinstance(indices, list):
                agents_to_iter = indices
            else:
                agents_to_iter = [indices]
        else:
            agents_to_iter = list(range(self.num_agents))

        for i, agent_i in enumerate(agents_to_iter):
            nentries = np.atleast_2d(observations[i]).shape[0]
            if self.curr_i[agent_i] + nentries > self.max_steps:
                rollover = self.max_steps - self.curr_i
                self.obs_buffs[agent_i] = np.roll(self.obs_buffs[agent_i],
                                                  rollover, axis=0)
                self.ac_buffs[agent_i] = np.roll(self.ac_buffs[agent_i],
                                                 rollover, axis=0)
                self.rew_buffs[agent_i] = np.roll(self.rew_buffs[agent_i],
                                                  rollover)
                self.next_obs_buffs[agent_i] = np.roll(
                    self.next_obs_buffs[agent_i], rollover, axis=0)
                self.done_buffs[agent_i] = np.roll(self.done_buffs[agent_i],
                                                   rollover)
                self.curr_i[agent_i] = 0
                self.filled_i[agent_i] = self.max_steps

            curr_i = self.curr_i[agent_i]
            self.obs_buffs[agent_i][curr_i:curr_i + nentries] = observations[i]
            self.ac_buffs[agent_i][curr_i:curr_i + nentries] = actions[i]
            self.rew_buffs[agent_i][curr_i:curr_i + nentries] = rewards[i]
            self.next_obs_buffs[agent_i][curr_i:curr_i + nentries] = next_observations[i]
            self.done_buffs[agent_i][curr_i:curr_i + nentries] = dones[i]

            self.curr_i[agent_i] += nentries
            if self.filled_i[agent_i] < self.max_steps:
                self.filled_i[agent_i] += nentries
            if self.curr_i[agent_i] == self.max_steps:
                self.curr_i[agent_i] = 0

    def sample(self, N, index=None, norm_rews=False):
        agent_inds = range(self.num_agents) if index is None else np.atleast_1d(index)
        sample_inds = self.rng.choice(np.arange(np.min(self.filled_i)), size=N,
                               replace=False)
        cast = lambda x: Variable(Tensor(x), requires_grad=False)
        if norm_rews:
            means = [self.rew_buffs[i][:self.filled_i[i]].mean() for i in agent_inds]
            sds = [self.rew_buffs[i][:self.filled_i[i]].std() for i in agent_inds]
            ret_rews = [cast((self.rew_buffs[i][sample_inds] - means[idx]) /
                             (sds[idx] if sds[idx] > 0 else 1))
                        for idx, i in enumerate(agent_inds)]
        else:
            ret_rews = [cast(self.rew_buffs[i][sample_inds]) for i in agent_inds]
        return ([cast(self.obs_buffs[i][sample_inds]) for i in agent_inds],
                [cast(self.ac_buffs[i][sample_inds]) for i in agent_inds],
                ret_rews,
                [cast(self.next_obs_buffs[i][sample_inds]) for i in agent_inds],
                [cast(self.done_buffs[i][sample_inds]) for i in agent_inds])
