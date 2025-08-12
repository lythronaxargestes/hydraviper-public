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

from gymnasium import spaces
import numpy as np
import os
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import export_graphviz
from subprocess import check_call
import time

from viper.algorithms.base import BaseStudent
from viper.visualise import TreeVisualiser, convert_raw_tree

class IVIPERPolicy(BaseStudent):
    def __init__(self, learner_alg, n_agents, max_depth, min_samples, n_trees,
                 env, rng, visualise_path):
        self.learner_alg = learner_alg
        self.n_agents = n_agents
        self.max_depth = max_depth
        self.min_samples = min_samples

        self.supp_args = {"random_state": rng.bit_generator.seed_seq.entropy}
        if self.learner_alg == HistGradientBoostingClassifier:
            self.supp_args["max_iter"] = n_trees
        elif self.learner_alg == RandomForestClassifier:
            self.supp_args["n_estimators"] = n_trees

        self.trees = [None for _ in range(n_agents)]
        self.n_feat = None
        self.n_act_dims = None
        self.n_acts = [env.action_space[i].n
                       if isinstance(env.action_space[i], spaces.Discrete) else
                       env.action_space[i].shape[0]
                       for i in range(self.n_agents)]

        self.visualise_path = visualise_path
        self.visualiser = None if visualise_path is None else TreeVisualiser()
        self.alg_name = "iviper"

    @property
    def feature_set(self):
        if self.n_feat is None or not all(self.trees):
            raise ValueError("Call fit() first")

        feature_sets = [np.zeros(self.n_feat[i], dtype=bool) for i in range(self.n_agents)]

        for i in range(self.n_agents):
            tree = self.trees[i]

            if self.learner_alg == HistGradientBoostingClassifier:
                predictors = tree._predictors
                for predictors_sub in predictors:
                    for predictor in predictors_sub:
                        for node in predictor.nodes:
                            feature = node[2]
                            if feature >= 0:
                                feature_sets[i][feature] = 1

            else:
                if self.learner_alg == RandomForestClassifier:
                    trees_to_it = tree.estimators_
                else:
                    trees_to_it = [tree]

                for tree in trees_to_it:
                    features = tree.tree_.feature
                    for feature in features:
                        if feature >= 0:
                            feature_sets[i][feature] = 1

        return feature_sets

    def fit(self, obss, acts, weights, index=None):
        self.n_feat = [obs.shape[-1] for obs in obss]
        self.n_act_dims = [1 if np.isscalar(acts[i][0]) else acts[i][0].size
                           for i in range(self.n_agents)]

        agents_to_iter = range(self.n_agents) if index is None else [index]
        for i in agents_to_iter:
            obss_i = np.array(obss[i])

            weights_i = np.array(weights[i])
            if self.n_act_dims[i] == 1:
                acts_i = acts[i]
            else:
                acts_i = np.argmax(acts[i], axis=-1)

            if self.learner_alg == HistGradientBoostingClassifier:
                act_counts = np.bincount(acts_i)
                if np.any(act_counts == 1):
                    obss_i = np.concatenate((obss_i, obss_i))
                    acts_i = np.concatenate((acts_i, acts_i))
                    weights_i = np.concatenate((weights_i, weights_i))

            self.trees[i] = self.learner_alg(max_depth=self.max_depth,
                                             min_samples_leaf=self.min_samples,
                                             **self.supp_args)
            self.trees[i].fit(obss_i, acts_i, weights_i)

    def predict(self, obss, index=None):
        agents = [index] if index is not None else range(self.n_agents)
        numpy_obs = [np.atleast_2d(obs).astype(np.float32) for obs in obss]
        acts = [self.trees[i].predict(numpy_obs[idx])
                for idx, i in enumerate(agents)]
        acts = [[act if self.n_act_dims[i] == 1 else np.eye(self.n_act_dims[i])[act]
                for act in acts[idx]] for idx, i in enumerate(agents)]
        return np.array(acts)

    def predict_proba(self, obss, index=None):
        agents = [index] if index is not None else range(self.n_agents)
        numpy_obs = [np.atleast_2d(obs).astype(np.float32) for obs in obss]

        act_probs = []
        for idx, i in enumerate(agents):
            classes = self.trees[i].classes_
            if (self.n_act_dims[i] == 1) and (max(classes) >= self.n_acts[i]):
                classes -= (max(classes) - self.n_acts[i] + 1)
            act_prob = np.zeros((numpy_obs[idx].shape[0], self.n_acts[i]))
            act_prob[:, classes] = self.trees[i].predict_proba(numpy_obs[idx])
            act_probs.append(act_prob)

        return act_probs

    @classmethod
    def init(cls, config, env):
        visualise_path = config.dir_plots if config.enable_plots else None
        instance = cls(config.learner_alg_cls, len(env.agents), config.dt_max_depth,
                       config.dt_min_samples, config.dt_n_trees, env, config.rng, visualise_path)
        return instance

    def visualise(self, path=None, idx=None):
        if self.visualiser is None:
            return

        if idx is None:
            idx = range(len(self.trees))

        visualise_path = self.visualise_path if path is None else path
        for i in idx:
            tree = self.trees[i]
            class_names = list(str(c) for c in tree.classes_)

            if self.learner_alg == HistGradientBoostingClassifier:
                predictors = tree._predictors
                for j, predictors_sub in enumerate(predictors):
                    for k, predictor in enumerate(predictors_sub):
                        tree_name = f"{self.alg_name}_gbm_agent_{i}_subtree_{j}_class_{k}"
                        tree_path = os.path.join(visualise_path, tree_name)

                        predictor_as_tree = convert_raw_tree(predictor.nodes)
                        self.visualiser.visualise(predictor_as_tree, tree_path)
            else:
                if self.learner_alg == RandomForestClassifier:
                    trees_to_it = tree.estimators_
                    tree_type = "rf"
                    suffix = "_subtree_"
                else:
                    trees_to_it = [tree]
                    tree_type = "tree"
                    suffix = None

                for j, tree_j in enumerate(trees_to_it):
                    suffix_j = "" if suffix is None else f"{suffix}{j}"
                    time_str = time.time()
                    tmp_file = os.path.join(visualise_path,
                        f"{self.alg_name}_{tree_type}_agent_{i}{suffix_j}_{time_str}.tmp")
                    png_file = tmp_file.replace(f"_{time_str}.tmp", ".png")
                    export_graphviz(tree_j, filled=True, class_names=class_names,
                                    out_file=tmp_file)
                    check_call(["dot", "-Tpng", "-Gdpi=800", tmp_file, "-o", png_file])
                    os.remove(tmp_file)
