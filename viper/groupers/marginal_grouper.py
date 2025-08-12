from collections import defaultdict
from gymnasium import spaces
import metis
import networkx as nx
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin

from viper.groupers.base import BaseGrouper
from viper.q_store import QValueStore
from viper.rl import get_rollouts
from viper.utils import eps, sample_joint_acts, RolloutMode

class PartitionClustering(ClusterMixin, BaseEstimator):
    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        del y

        self.labels_ = np.zeros(X.shape[0])

        X = np.array(X)
        X_range = np.max(X) - np.min(X)
        X *= (100 / X_range)
        X = X.astype(int)
        A = np.ones_like(X)

        G = nx.from_numpy_array(A)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                G.edges[i, j]["weight"] = X[i, j]

        _, partition = metis.part_graph(G, nparts=self.n_clusters)

        groups = [[] for _ in range(self.n_clusters)]
        for i, p in enumerate(partition):
            groups[p].append(i)
            self.labels_[i] = p
        return groups

class MarginalGrouper(BaseGrouper):
    def __init__(self, experts, env, config):
        super().__init__(experts, env, config)
        self.cluster_alg = config.group_cluster_alg
        if config.group_cluster_num is None:
            self.cluster_num = int(round(np.log(self.n_agents))) + 1
        else:
            self.cluster_num = config.group_cluster_num
        self.n_rollouts = config.n_rollouts_expert

    def _get_rollouts(self):
        expert_trace = get_rollouts(self.env, self.experts, self.n_rollouts,
                                    render=False, config=self.config,
                                    rollout_mode=RolloutMode.JOINT, experts=self.experts)

        state_transformer = self.config.state_transformer

        expert_obss = [state_transformer(obs) for obs, _, _, _ in expert_trace]
        expert_obss = [[np.array(ob).squeeze() for ob in obs] for obs in expert_obss]

        expert_acts = [act for _, act, _, _ in expert_trace]
        expert_acts = [np.array(act).squeeze() for act in expert_acts]

        return expert_obss, expert_acts

    def _get_marginal_graph(self, obss, acts):
        marginal_graph = np.zeros((self.n_agents, self.n_agents))

        store = QValueStore(self.experts, self.n_agents, obss, acts, self.env.action_space)
        n_obss = len(obss)
        k_arr = np.arange(n_obss)

        agent_lists = [np.delete(np.arange(self.n_agents), i) for i in range(self.n_agents)]
        act_counts = [act_space.n if isinstance(act_space, spaces.Discrete) else
                      act_space.shape[0] for act_space in store.action_space]

        for i in range(self.n_agents):
            for j in range(self.n_agents):
                agents_non_j = agent_lists[j]
                worst_acts_j = sample_joint_acts(acts, None, agents_non_j, act_counts,
                                                 self.config.rng, n_act_samples=None,
                                                 enum_self=False)[0]

                n_reps = int(len(worst_acts_j) // n_obss)
                rep_k_arr = np.repeat(k_arr, n_reps)

                expert_q_vals_team = store[i, k_arr, acts]

                worst_q_vals_team = store[i, rep_k_arr, worst_acts_j]
                worst_q_vals_team = np.reshape(worst_q_vals_team, (n_obss, -1))
                worst_q_vals_team = np.min(worst_q_vals_team, axis=1)

                q_val_diff = np.maximum(expert_q_vals_team - worst_q_vals_team, eps(n_obss))
                marginal_graph[i, j] += np.mean(q_val_diff)
                marginal_graph[j, i] += np.mean(q_val_diff)

        return marginal_graph / 2

    def fit(self):
        expert_obss, expert_acts = self._get_rollouts()
        marginal_graph = self._get_marginal_graph(expert_obss, expert_acts)

        clusterer = self.cluster_alg(n_clusters=self.cluster_num)
        clusters = clusterer.fit_predict(marginal_graph)

        group_dict = defaultdict(list)
        for agent, cluster in enumerate(clusters):
            group_dict[cluster].append(agent)

        self.groups = [group_dict[g] for g in sorted(group_dict.keys())]
