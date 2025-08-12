# Copyright 2017-2018 MIT
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from viper.algorithms.iviper import IVIPERPolicy

class HYDRAVIPERPolicy(IVIPERPolicy):
    def __init__(self, learner_alg, n_agents, max_depth, min_samples, n_trees,
                 env, rng, visualise_path):
        super().__init__(learner_alg, n_agents, max_depth, min_samples, n_trees,
                         env, rng, visualise_path)

        self.teams = env.teams
        self.teams_map = env.teams_map
        self.n_teams = len(self.teams)

        self.rev_teams_map = [None for _ in range(self.n_agents)]
        for idx, team in enumerate(self.teams):
            for i in team:
                self.rev_teams_map[i] = idx

        self.trees = [None for _ in range(n_agents)]
        self.unique_acts = [None for _ in self.teams]

        self.alg_name = "hydraviper"

    def fit(self, obss, acts, weights, index=None):
        self.n_feat = [obs.shape[-1] for obs in obss]
        self.n_obs_dims = [1 if np.isscalar(obss[i][0]) else obss[i][0].size
                           for i in range(self.n_agents)]
        self.n_act_dims = [1 if np.isscalar(acts[i][0]) else acts[i][0].size
                           for i in range(self.n_agents)]

        if index is None:
            teams_to_iter = range(self.n_teams)
        else:
            teams_to_iter = [self.rev_teams_map[index]]
        team_mems_to_iter = [self.teams[t] for t in teams_to_iter]

        for t in team_mems_to_iter:
            acts_t = np.hstack([acts[i] if self.n_act_dims[i] > 1 else
                                acts[i][:, None] for i in t])
            acts_t_enc = []
            unique_acts_t = {}
            for act_t in acts_t:
                act_tuple = tuple(act_t)
                if act_tuple not in unique_acts_t.keys():
                    unique_acts_t[act_tuple] = len(unique_acts_t.keys())
                acts_t_enc.append(unique_acts_t[act_tuple])
            acts_t_enc = np.array(acts_t_enc)

            unique_acts_t = {v: k for k, v in unique_acts_t.items()}

            if len(t) > 1:
                weights_t = np.mean(np.vstack([weights[i] for i in t]), axis=0)
            else:
                weights_t = weights[t[0]]

            should_dup = False
            if self.learner_alg == HistGradientBoostingClassifier:
                act_counts = np.bincount(acts_t)
                if np.any(act_counts == 1):
                    should_dup = True
                    acts_t = np.concatenate((acts_t, acts_t))
                    weights_t = np.concatenate((weights_t, weights_t))

            for idx, i in enumerate(t):
                obss_i = obss[i]
                if should_dup:
                    obss_i = np.concatenate((obss_i, obss_i))

                self.trees[i] = self.learner_alg(max_depth=self.max_depth,
                                                 min_samples_leaf=self.min_samples,
                                                 **self.supp_args)
                self.trees[i].fit(obss_i, acts_t_enc, weights_t)

                # Relabel actions
                n_acts_before_i = np.sum([self.n_act_dims[j] for j in t[:idx]], dtype=int)
                n_acts_i = n_acts_before_i + self.n_act_dims[i]

                acts_team_i = [np.array(unique_acts_t[c]) for c in self.trees[i].classes_]
                acts_i = np.array([a[n_acts_before_i:n_acts_i] for a in acts_team_i])
                if np.ndim(acts_i) > 1 and acts_i.shape[-1] > 1:
                    acts_i = np.argmax(acts_i, axis=-1)
                self.trees[i].classes_ = acts_i.squeeze()
