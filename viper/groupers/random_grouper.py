import numpy as np

from viper.groupers.base import BaseGrouper

class RandomGrouper(BaseGrouper):
    def __init__(self, experts, env, config):
        super().__init__(experts, env, config)
        if config.group_cluster_num is None:
            self.cluster_num = int(round(np.log(self.n_agents))) + 1
        else:
            self.cluster_num = config.group_cluster_num

    def fit(self):
        self.groups = [[] for _ in range(self.cluster_num)]
        group_idx = self.config.rng.integers(0, self.cluster_num, self.n_agents).astype(int)
        for i in range(self.n_agents):
            self.groups[group_idx[i]].append(i)
