from collections.abc import Iterable
from gymnasium import spaces
import numpy as np

from viper.utils import detach, transpose_by_agent
from viper.wrappers import H2HAgentWrapper

class QValueStore:
    def __init__(self, teacher, n_agents, obss, acts, action_space, use_store=False):
        if isinstance(teacher, H2HAgentWrapper):
            self.teacher = teacher.experts
        else:
            self.teacher = teacher
        self.n_agents = n_agents
        self.obss = [None for _ in range(n_agents)]
        self.n_obs = 0
        self.action_space = action_space

        self.store = None
        self.use_store = use_store
        self.update(obss, acts)

    def update(self, obss, acts):
        self.n_obs = len(obss)

        expanded_store = [[{} for _ in range(len(obss))] for _ in range(self.n_agents)]
        expanded_store = np.array(expanded_store, dtype=object)
        expanded_store[:, :self.n_obs] = self.store

        # [agent, sample]
        obss_by_agent = transpose_by_agent(obss)
        obss_by_agent = [np.array(obs).astype(float) for obs in obss_by_agent]
        for i, obss_i in enumerate(obss_by_agent):
            if self.obss[i] is None:
                self.obss[i] = np.array(obss_i)
            else:
                self.obss[i] = np.vstack((self.obss[i], obss_i))

        if not self.use_store:
            return

        n_acts = [act_space.n if isinstance(act_space, spaces.Discrete) else
                  act_space.shape[0] for act_space in self.action_space]
        n_acts_cumsum = np.cumsum(n_acts)

        acts_cat = np.array([np.hstack(np.atleast_1d(act)) for act in acts])
        if np.array(acts[0]).size == self.n_agents:
            acts_by_agent = acts_cat
            act_dims = np.ones(self.n_agents)
        else:
            acts_by_agent = np.split(acts_cat, n_acts_cumsum[:-1], axis=1)
            act_dims = [1 if np.isscalar(acts_by_agent[i][0]) else acts_by_agent[i][0].size
                        for i in range(self.n_agents)]

        for agent_i in range(self.n_agents):
            q_values = self.teacher.predict_q_vals(obss_by_agent, acts_by_agent, agent_i, enum=True)
            q_values = np.atleast_2d(detach(q_values).squeeze())

            for obs_k in range(self.n_obs, len(obss)):
                n_act = n_acts[agent_i]
                act_eye = np.eye(n_act)

                for act_j in range(n_act):
                    n_act_cumsum_i = n_acts_cumsum[agent_i]
                    joint_act = acts_cat[obs_k].copy()

                    if act_dims[agent_i] == 1:
                        joint_act[agent_i] = act_j
                    else:
                        joint_act[n_act_cumsum_i-n_act:n_act_cumsum_i] = act_eye[act_j]

                    expanded_store[agent_i, obs_k][tuple(joint_act)] = q_values[obs_k, act_j]

        self.store = expanded_store

    def __getitem__(self, index):
        # [agent, sample, action]
        if not isinstance(index, tuple):
            agent_i = index
            obs_k = list(range(self.n_obs))
        else:
            agent_i = index[0]
            obs_k = index[1]
            if np.ndim(obs_k) == 0:
                obs_k = [obs_k]

        if np.ndim(agent_i) == 0:
            agent_i = [agent_i]
        else:
            agent_i = agent_i

        if isinstance(index, tuple) and len(index) == 3:
            acts_j = index[2]
            if isinstance(acts_j, np.ndarray):
                acts_j = acts_j.tolist()
            if np.ndim(acts_j) == 0:
                acts_j = [tuple(acts_j)]
            elif np.ndim(acts_j) <= 2 and not isinstance(acts_j[0][0], Iterable):
                acts_j = [tuple(act_j) for act_j in acts_j]
            elif isinstance(acts_j[0][0], Iterable):
                acts_j = [tuple(np.hstack(act_j)) for act_j in acts_j]
            else:
                acts_j = [tuple(sum(act_j, [])) for act_j in acts_j]
        else:
            raise IndexError("Can only index 3 dims into store")

        if len(agent_i) == len(obs_k) == len(acts_j):
            queries = [(agent_i[j], k, acts_j[j]) for j, k in enumerate(obs_k)]
        elif len(obs_k) == len(acts_j):
            queries = [(None, k, acts_j[j]) for j, k in enumerate(obs_k)]
        else:
            queries = [(None, k, j) for k in obs_k for j in acts_j]

        entries = np.zeros((len(agent_i), int(len(queries) / len(agent_i))))
        for idx, i in enumerate(agent_i):
            new_query_idx = []
            for j, query in enumerate(queries):
                query_exists = False
                if not self.use_store:
                    new_query_idx.append(j)
                elif query[0] is None or query[0] == i:
                    query_exists = (query[2] in self.store[i, query[1]].keys())
                    if query_exists:
                        entries[idx, j] = self.store[i, query[1]][query[2]]
                    else:
                        new_query_idx.append(j)

            if len(new_query_idx) > 0:
                new_queries = np.array([queries[j][1:] for j in new_query_idx], dtype=object)
                entries[idx, new_query_idx] = self._get_new_entries(i, new_queries)

        entries = entries.squeeze()
        return entries

    def _get_new_entries(self, agent_i, queries):
        obss_idx = queries[..., 0].astype(int)
        obss = [obss_i[obss_idx].astype(float) for obss_i in self.obss]
        acts = np.vstack(queries[..., 1]).astype(int)

        q_values = self.teacher.predict_q_vals(obss, acts, agent_i, enum=False)
        q_values = np.atleast_1d(detach(q_values).squeeze())

        if self.use_store:
            for idx, k in enumerate(obss_idx):
                self.store[agent_i, k][tuple(acts[idx])] = q_values[idx]

        return q_values
