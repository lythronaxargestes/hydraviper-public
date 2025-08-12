from copy import deepcopy
import functools as ft
from gymnasium import spaces
import numpy as np
import os
from sklearn.ensemble import HistGradientBoostingClassifier

from viper.algorithms.base import BaseStudent
from viper.visualise import TreeVisualiser
from viper.utils import tabulate_classes

class MAVIPERPolicy(BaseStudent):
    def __init__(self, learner_alg, n_agents, max_depth, min_samples, feat_threshold,
                 ma_threshold, n_trees, env, rng, visualise_path, indep=False, one_shot=False):
        self.learner_alg = learner_alg
        self.n_agents = n_agents
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.feat_threshold = feat_threshold
        self.ma_threshold = ma_threshold
        self.indep = indep
        self.one_shot = one_shot

        self.supp_args = {"random_state": rng.bit_generator.seed_seq.entropy}
        if self.learner_alg == HistGradientBoostingClassifier:
            self.supp_args["max_iter"] = n_trees

        self.env = env
        self.teams_map = env.teams_map
        self.rng = rng

        self.trees = [None for _ in range(n_agents)]
        self.dts = [None for _ in range(n_agents)]
        self.n_feat = None

        self.visualise_path = visualise_path
        self.visualiser = None if visualise_path is None else TreeVisualiser()

    @ft.cached_property
    def feature_set(self):
        if self.n_feat is None or not all(self.trees):
            raise ValueError("Call fit() first")

        feature_sets = [np.zeros(self.n_feat[i], dtype=bool) for i in range(self.n_agents)]

        for i in range(self.n_agents):
            for node in self.trees[i].nodes:
                feature = node.feature
                if feature is not None:
                    feature_sets[i][feature] = 1

        return feature_sets

    def clean(self):
        for tree in self.trees:
            if tree is not None:
                tree.remove_data()
        self.trees = [None for _ in range(self.n_agents)]

    def lazy_eval(self, tree_idx, obss, acts, idx, node_idx):
        curr_node_idx = None
        curr_node = None
        if self.trees[tree_idx] is not None:
            curr_node_idx = self.trees[tree_idx].traverse(obss, return_index=True,
                                                          stopping_index=node_idx)
            curr_node = self.trees[tree_idx].nodes[curr_node_idx]

        has_no_dt = (curr_node_idx is not None and curr_node is not None and
                     curr_node.subtree is None)

        dt = (tree_idx, curr_node_idx)
        if has_no_dt:
            act_pred = curr_node.value
            self.all_votes[idx] += (act_pred == acts).all(axis=-1)
        else:
            if dt not in self.lazy_obss:
                self.lazy_obss[dt] = list()
                self.lazy_acts[dt] = list()
                self.lazy_idx[dt] = list()

            self.lazy_obss[dt].append(obss)
            self.lazy_acts[dt].append(acts)
            self.lazy_idx[dt].append(idx)

    def fit(self, obss, acts, weights):
        del weights
        self.clean()

        all_obss = []
        all_acts = []
        all_classes = []
        self.n_feat = []
        self.n_acts = []
        self.n_classes = []
        for i in range(self.n_agents):
            obss_i = np.array(obss[i])
            is_scalar_obss = np.isscalar(obss_i[0]) or obss_i[0].size == 1
            obss_i = obss_i[..., None] if is_scalar_obss else obss_i
            obs_len, n_features = obss_i.shape
            all_obss.append(obss_i)
            self.n_feat.append(n_features)

            acts_i = np.array(acts[i])
            is_scalar_acts = np.isscalar(acts_i[0]) or acts_i[0].size == 1
            acts_i = acts_i[..., None] if is_scalar_acts else acts_i
            acts_len, n_acts = acts_i.shape
            self.n_acts.append(n_acts)
            if not is_scalar_acts:
                acts_i = acts_i.argmax(axis=1)
            all_acts.append(acts_i)

            if obs_len != acts_len:
                raise ValueError(f"Len of obs {obs_len} does not match " +
                                 f"len of acts {acts_len}")

            if is_scalar_acts:
                classes = np.arange(self.env.action_space[i].n
                                    if isinstance(self.env.action_space[i], spaces.Discrete) else
                                    self.env.action_space[i].shape[0])
            else:
                classes = np.eye(n_acts)
            all_classes.append(classes)
            n_classes = classes.shape[0]
            self.n_classes.append(n_classes)

        self.dts = []
        for i in range(self.n_agents):
            new_dt = self.learner_alg(max_depth=self.max_depth,
                                      min_samples_leaf=self.min_samples,
                                      **self.supp_args)
            new_dt.fit(obss[i], all_acts[i])
            self.dts.append(new_dt)

        depth_iterator = [self.max_depth] if self.one_shot else list(range(0, self.max_depth + 1))
        for depth in depth_iterator:
            agent_order = self.env.agent_order
            if agent_order is None:
                agent_order = np.arange(self.env.nagents).tolist()
                self.rng.shuffle(agent_order)

            for i in agent_order:
                print("Building", i, ">", depth)
                tree = MAVIPERTree(i, self.learner_alg, all_obss[i].shape[1], self.n_acts[i],
                                   all_classes[i], self.n_classes[i], depth, self.max_depth,
                                   self.min_samples, self.feat_threshold,
                                   self.supp_args, self.indep)
                tree.fit_init(all_obss[i], all_acts[i])

                sample_idx = np.arange(all_obss[i].shape[0])
                refit_root = True
                if self.trees[i] is not None:
                    root_idx = 0
                    tree.nodes = self.trees[i].nodes
                    old_root = tree.nodes[root_idx]
                    refit_root = (old_root.left is None or old_root.right is None)
                else:
                    n_samples_per_class, _ = tabulate_classes(all_acts[i], self.n_classes[i])
                    root_idx = tree.add_or_update_node(parent=None, counts=n_samples_per_class,
                                                       sample_idx=sample_idx)
                    tree.nodes[root_idx].fit_subtree(all_obss[i], all_acts[i])
                    tree.nodes[root_idx].updated = False

                self.build_tree(i, tree, all_obss, all_acts,
                                node_idx=root_idx, sample_idx=sample_idx, refit_root=refit_root)
                self.trees[i] = tree

    def build_tree(self, tree_idx, tree, obss, acts, node_idx, sample_idx, refit_root=False):
        if node_idx >= len(tree.nodes):
            return
        node = tree.nodes[node_idx]
        if node is None or node.salted:
            return

        parent = tree.nodes[node.parent] if node.parent is not None else None
        no_siblings = (parent is not None and not parent.salted and
                       (parent.left is None or parent.right is None))
        if refit_root or no_siblings:
            self.all_votes = np.zeros(len(obss[tree_idx]))
            self.lazy_obss = {}
            self.lazy_acts = {}
            self.lazy_idx = {}

            for k in sample_idx:
                for i in self.teams_map[tree_idx]:
                    self.lazy_eval(i, obss[i][k], acts[i][k], idx=k, node_idx=node_idx)

            for indexer, predict_obss in self.lazy_obss.items():
                (lazy_tree_idx, dt_idx) = indexer
                if dt_idx is None:
                    dt = self.dts[lazy_tree_idx]
                else:
                    dt = self.trees[lazy_tree_idx].nodes[dt_idx].subtree

                predict_acts = dt.predict(np.stack(predict_obss, axis=0)).squeeze()
                target_acts = np.stack(self.lazy_acts[indexer], axis=0).squeeze()

                correct = (predict_acts == target_acts)
                self.all_votes[self.lazy_idx[indexer]] += correct

            sample_idx_to_remove = []
            for k_idx, k in enumerate(sample_idx):
                vote = self.all_votes[k]

                consensus = ((vote > (len(self.teams_map[tree_idx]) * self.ma_threshold))
                             or self.indep)
                if not consensus:
                    sample_idx_to_remove.append(k_idx)
            sample_idx = np.delete(sample_idx, sample_idx_to_remove)

            if len(sample_idx) > 0:
                node.sample_idx = sample_idx

            if node.depth < self.max_depth and not self.indep:
                node.fit_subtree(obss[tree_idx], acts[tree_idx])

        depth = node.depth + 1
        if depth > min(self.max_depth, tree.max_depth):
            return

        if node.feature is not None:
            feature, threshold = node.feature, node.threshold
        else:
            if len(sample_idx) == 0:
                sample_idx = np.arange(obss[tree_idx].shape[0])
            feature, threshold = tree.split(sample_idx)

        if feature is not None:
            if node.feature is None:
                tree.set_split(node_idx, feature, threshold)
            idx_left = obss[tree_idx][:, feature] < threshold
            idx_left_set = set(np.flatnonzero(idx_left))

            existing_idx_left = (node.sample_idx if node.left is None
                                 else tree.nodes[node.left].sample_idx)
            idx_left_sample = list(set(existing_idx_left).intersection(idx_left_set))
            existing_idx_right = (node.sample_idx if node.right is None
                                  else tree.nodes[node.right].sample_idx)
            idx_right_sample = list(set(existing_idx_right).difference(idx_left_set))

            acts_left = acts[tree_idx][idx_left_sample]
            acts_right = acts[tree_idx][idx_right_sample]
            if 0 in [len(acts_left), len(acts_right)]:
                node.salted = True
                return

            n_samples_left, _ = tabulate_classes(acts_left, self.n_classes[tree_idx])
            mode_action_left = np.argmax(n_samples_left)
            n_samples_right, _ = tabulate_classes(acts_right, self.n_classes[tree_idx])
            mode_action_right = np.argmax(n_samples_right)

            same_mode = (mode_action_left == mode_action_right)
            if same_mode:
                node.salted = True
                return

            left_idx = tree.add_or_update_node(node_idx, n_samples_left, idx_left_sample,
                                               node_idx=node.left)
            right_idx = tree.add_or_update_node(node_idx, n_samples_right, idx_right_sample,
                                                node_idx=node.right)

            if left_idx is None or right_idx is None:
                if left_idx is not None:
                    del tree.nodes[left_idx]
                if right_idx is not None:
                    del tree.nodes[right_idx]
                node.salted = True
            else:
                self.build_tree(tree_idx, tree, obss, acts, node_idx=left_idx,
                                sample_idx=idx_left_sample)
                self.build_tree(tree_idx, tree, obss, acts, node_idx=right_idx,
                                sample_idx=idx_right_sample)

                tree.update_parent(node_idx, left_idx, is_left=True)
                tree.update_parent(node_idx, right_idx, is_left=False)
        else:
            node.salted = True

    def predict(self, obss, index=None):
        acts = []
        agents = [index] if index is not None else range(self.n_agents)
        for idx, i in enumerate(agents):
            act = []
            obss_i = np.atleast_2d(obss[idx])
            for k in range(obss_i.shape[0]):
                curr_node = self.trees[i].traverse(obss_i[k])
                act.append(curr_node.value)
            acts.append(act)

        acts = [[act if self.n_acts[i] == 1 else np.eye(self.n_acts[i])[act]
                for act in acts[idx]] for idx, i in enumerate(agents)]
        return np.array(acts)

    def predict_proba(self, obss, index=None):
        act_probs = []
        agents = [index] if index is not None else range(self.n_agents)
        for idx, i in enumerate(agents):
            act = []
            obss_i = np.atleast_2d(obss[idx])
            for k in range(obss_i.shape[0]):
                curr_node = self.trees[i].traverse(obss_i[k])
                counts = curr_node.counts
                act.append(counts / np.sum(counts))
            act_probs.append(act)

        act_probs = [np.array(act_prob) for act_prob in act_probs]
        return act_probs

    @classmethod
    def init(cls, config, env):
        visualise_path = config.dir_plots if config.enable_plots else None
        instance = cls(config.learner_alg_cls, len(env.agents), config.dt_max_depth,
                       config.dt_min_samples, config.dt_feat_threshold, config.ma_threshold,
                       config.dt_n_trees, env, config.rng, visualise_path,
                       config.ma_indep, config.ma_oneshot)
        return instance

    def visualise(self, path=None, idx=None):
        if self.visualiser is None:
            return

        if idx is None:
            idx = range(len(self.trees))

        visualise_path = self.visualise_path if path is None else path
        for i in idx:
            tree = self.trees[i]
            tree_name = f"maviper_tree_agent_{i}"
            tree_path = os.path.join(visualise_path, tree_name)

            self.visualiser.visualise(tree, tree_path)

class MAVIPERTree:
    def __init__(self, tree_idx, learner_alg, n_features, n_acts, classes, n_classes,
                 max_depth, global_max_depth, min_samples, feat_threshold,
                 supp_args=None, indep=False):
        self.tree_idx = tree_idx
        self.learner_alg = learner_alg
        self.supp_args = {} if supp_args is None else supp_args
        self.indep = indep

        self.n_features = n_features
        self.n_acts = n_acts
        self.classes_ = classes
        self.n_classes = n_classes
        self.max_depth = max_depth
        self.global_max_depth = global_max_depth
        self.min_samples = min_samples
        self.feat_threshold = feat_threshold

        self.nodes = []
        self.depth = 0

    def __deepcopy__(self, memo):
        cls = self.__class__
        instance = cls.__new__(cls)
        memo[id(self)] = instance

        instance.__dict__.update(self.__dict__)
        instance.nodes = deepcopy(self.nodes, memo)
        instance.frontier = []
        return instance

    @property
    def root(self):
        return self.nodes[0]

    def fit_init(self, obss, acts):
        self.const_features = []

        for i in range(self.n_features):
            obss_i = obss[:, i]

            f_i_range = np.max(obss_i) - np.min(obss_i)
            if f_i_range < self.feat_threshold:
                self.const_features.append(i)

        self.obss = obss
        self.acts = acts

    def split(self, sample_idx):
        n_samples = len(sample_idx)
        if n_samples < self.min_samples * 2:
            return None, None

        obss_sample = np.atleast_2d(self.obss[sample_idx])
        acts_sample = np.atleast_1d(self.acts[sample_idx])

        n_samples_per_class, is_scalar_acts = tabulate_classes(acts_sample, self.n_classes)
        best_gini = self.gini(n_samples_per_class) * n_samples
        best_feature, best_threshold = None, None

        for feat_idx in range(self.n_features):
            if feat_idx in self.const_features:
                continue

            sort_idx = np.argsort(obss_sample[:, feat_idx])
            obss_subset = obss_sample[sort_idx, feat_idx]
            acts_subset = acts_sample[sort_idx]

            status_left = np.zeros(self.n_classes)
            status_right = n_samples_per_class.copy()

            for i in range(1, n_samples):
                c = acts_subset[i - 1]
                if is_scalar_acts:
                    status_left[c] += 1
                    status_right[c] -= 1
                else:
                    status_left += c
                    status_right -= c

                gini_left = self.gini(status_left)
                gini_right = self.gini(status_right)

                curr_gini = i * gini_left + (n_samples - i) * gini_right
                if (curr_gini < best_gini and obss_subset[i] != obss_subset[i - 1]):
                    best_gini = curr_gini
                    best_feature = feat_idx
                    best_threshold = (obss_subset[i] + obss_subset[i - 1]) / 2

        return best_feature, best_threshold

    def gini(self, status):
        score = 1.0 - sum((c / np.maximum(sum(status), 1e-4)) ** 2 for c in status)
        return score

    def set_split(self, leaf, feature, threshold):
        self.nodes[leaf].feature = feature
        self.nodes[leaf].threshold = threshold

    def add_or_update_node(self, parent, counts, sample_idx, node_idx=None):
        n_samples = len(sample_idx)
        if n_samples < self.min_samples:
            return None

        depth = 0 if parent is None else self.nodes[parent].depth + 1
        if depth > self.max_depth:
            return None
        elif depth > self.depth:
            self.depth = depth

        subtree_depth = max(1, self.global_max_depth - depth)

        if node_idx is None:
            node = MAVIPERNode(learner_alg=self.learner_alg, depth=depth, parent=parent,
                               min_samples=self.min_samples, sample_idx=sample_idx,
                               n_samples=n_samples, counts=counts,
                               supp_args=self.supp_args, subtree_depth=subtree_depth)

            node_idx = len(self.nodes)
            self.nodes.append(node)
        else:
            self.nodes[node_idx].update(depth, parent, sample_idx, n_samples, counts, subtree_depth)

        return node_idx

    def update_parent(self, parent_idx, node_idx, is_left=False):
        if parent_idx is not None:
            parent_node = self.nodes[parent_idx]
            if is_left:
                parent_node.left = node_idx
            else:
                parent_node.right = node_idx

    def traverse(self, obs, return_index=False, stopping_index=None):
        obs = obs.squeeze()
        curr_node = self.nodes[0]
        curr_node_idx = 0

        while (curr_node is not None and not curr_node.salted and
               stopping_index not in [curr_node.left, curr_node.right] and
               None not in [curr_node.left, curr_node.right]):
            if obs[curr_node.feature] < curr_node.threshold:
                curr_node_idx = curr_node.left
            else:
                curr_node_idx = curr_node.right

            curr_node = self.nodes[curr_node_idx]

        return curr_node_idx if return_index else curr_node

    def remove_data(self):
        queue = [0]
        while len(queue) > 0:
            node_idx = queue.pop(0)
            if node_idx is None:
                continue
            node = self.nodes[node_idx]
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
            node.remove_data()
        self.nodes = []

class MAVIPERNode:
    def __init__(self, learner_alg, depth, parent, min_samples, sample_idx, n_samples, counts,
                 supp_args=None, subtree_depth=0):
        self.learner_alg = learner_alg
        self.supp_args = {} if supp_args is None else supp_args

        self.sample_idx = sample_idx.copy()
        self.n_samples = n_samples
        self.counts = counts

        self.depth = depth
        self.parent = parent
        self.min_samples = min_samples
        self.salted = n_samples < min_samples
        self.updated = False

        self.feature = None
        self.threshold = 0
        self.left = None
        self.right = None

        self.subtree_depth = subtree_depth
        self.subtree = None

    @ft.cached_property
    def value(self):
        return np.argmax(self.counts)

    def update(self, depth, parent, sample_idx, n_samples, counts, subtree_depth):
        self.depth = depth
        self.parent = parent
        self.sample_idx = sample_idx
        self.n_samples = n_samples
        self.counts = counts
        self.subtree_depth = subtree_depth

    def fit_subtree(self, obss, acts, sample_idx=None):
        if self.updated:
            return

        self.updated = True
        sample_idx = self.sample_idx if sample_idx is None else sample_idx
        self.subtree = self.learner_alg(max_depth=self.subtree_depth,
                                        min_samples_leaf=self.min_samples, **self.supp_args)
        self.subtree = self.subtree.fit(obss[sample_idx], acts[sample_idx])

    def remove_data(self):
        self.subtree = None
