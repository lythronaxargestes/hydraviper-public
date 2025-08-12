import metis
import networkx as nx
import numpy as np

from viper.groupers.base import BaseGrouper

class PartitionGrouper(BaseGrouper):
    def __init__(self, experts, env, config):
        super().__init__(experts, env, config)
        if config.group_cluster_num is None:
            self.cluster_num = int(round(np.log(self.n_agents))) + 1
        else:
            self.cluster_num = config.group_cluster_num

    def _get_agent_graph(self, env):
        if hasattr(env, "graph"):
            G = nx.from_numpy_array(env.graph)
        else:
            G = nx.complete_graph(self.n_agents)
        return G

    def _partition_graph(self, G):
        _, partition = metis.part_graph(G, nparts=self.cluster_num)

        groups = [[] for _ in range(self.cluster_num)]
        for i, p in enumerate(partition):
            groups[p].append(i)
        return groups

    def fit(self):
        agent_graph = self._get_agent_graph(self.env)
        self.groups = self._partition_graph(agent_graph)
