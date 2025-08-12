import numpy as np
import os
import random
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import torch

from algorithms.maddpg import MADDPG
from algorithms.mplight import MPLight
from viper.algorithms.hydraviper import HYDRAVIPERPolicy
from viper.algorithms.iviper import IVIPERPolicy
from viper.algorithms.maviper import MAVIPERPolicy
from viper.groupers.marginal_grouper import MarginalGrouper, PartitionClustering
from viper.groupers.partition_grouper import PartitionGrouper
from viper.groupers.random_grouper import RandomGrouper
from viper.groupers.string_grouper import StringGrouper
from viper.utils import detach

STUDENT_CLASSES = {
    "hydraviper": HYDRAVIPERPolicy,
    "iviper": IVIPERPolicy,
    "maviper": MAVIPERPolicy,
}

LEARNER_CLASSES = {
    "dtc": DecisionTreeClassifier,
    "rf": RandomForestClassifier,
    "gbm": HistGradientBoostingClassifier
}

EXPERT_CLASSES = {
    "maddpg": MADDPG,
    "mplight": MPLight
}

GROUPER_CLASSES = {
    "env": None,
    "str": StringGrouper,
    "random": RandomGrouper,
    "marginal": MarginalGrouper,
    "partition": PartitionGrouper
}

GROUPER_CLUSTERING_CLASSES = {
    "kmeans": KMeans,
    "agglomerative": AgglomerativeClustering,
    "partition": PartitionClustering
}

class Config:
    def __init__(self, args):
        self.student_alg_cls = STUDENT_CLASSES[args.student_alg.lower()]
        self.exp_name = args.exp_name if args.exp_name is not None else ""
        sep = os.sep if args.exp_name is not None else ""

        # Expert parameters
        self.expert_alg_cls = EXPERT_CLASSES[args.expert_alg.lower()]
        self.dir_experts = os.path.join(args.dir_experts, args.env_name, args.expert_alg)
        self.device = "cuda" if args.enable_gpu else "cpu"

        # Environment parameters
        self.env_name = args.env_name
        self.ep_steps = args.ep_steps
        self.eval_ep_steps = args.eval_ep_steps
        self.state_transformer = lambda x: [detach(y) for y in x]
        if args.seed == -1:
            args.seed = np.random.default_rng().integers(1, 1000000)
        elif args.seed <= 0:
            raise ValueError("Must use positive seed value")
        self.seed = args.seed
        self.set_seed(self.seed)

        # DT parameters
        self.learner_alg_cls = LEARNER_CLASSES[args.dt_learner_alg.lower()]
        self.dt_max_depth = args.dt_max_depth
        self.dt_min_samples = args.dt_min_samples
        self.dt_feat_threshold = args.dt_feat_threshold
        self.dt_impurity_depth = args.dt_impurity_depth
        self.dt_n_trees = args.dt_n_trees

        # DAGGER parameters
        self.dagger_iters = args.dagger_iters
        self.dagger_samples = args.dagger_samples
        self.n_rollouts_train = args.n_rollouts_train
        self.n_rollouts_test = args.n_rollouts_test
        self.n_rollouts_expert = args.n_rollouts_expert
        if args.n_rollouts_expert is None:
            self.n_rollouts_expert = self.n_rollouts_train

        self.training_mode = args.training_mode
        self.training_order = args.training_order
        self.dagger_reweight = args.dagger_reweight
        self.iviper_parallelise = args.iviper_parallelise
        self.use_q_store = args.use_q_store

        # MAVIPER parameters
        self.ma_act_samples = args.ma_act_samples
        self.ma_indep = args.ma_indep
        self.ma_oneshot = args.ma_oneshot
        self.ma_threshold = args.ma_threshold

        # Agent grouping parameters
        self.grouper_cls = GROUPER_CLASSES[args.group_mode]
        self.group_str = args.group_str
        self.group_cluster_alg = GROUPER_CLUSTERING_CLASSES[args.group_cluster_alg]
        self.group_cluster_num = args.group_cluster_num

        # Adaptive training rollout parameters
        self.enable_is = args.enable_is
        if self.enable_is:
            reweight_iters = args.is_iters
            reweight_budget = args.is_budget
            if len(reweight_iters) != len(reweight_budget):
                raise ValueError(f"Reweight iteration schedule ({len(reweight_iters)}) did not " +
                                 f"match reweight budget schedule ({len(reweight_budget)})")

            self.is_mode = args.is_mode
            self.is_iters = reweight_iters
            self.is_budget = reweight_budget
            self.is_adapt_budget = (np.inf if args.is_adapt_budget is None
                                    else args.is_adapt_budget)
        else:
            self.is_mode = None
            self.is_iters = [np.inf]
            self.is_budget = [self.n_rollouts_train]
            self.is_adapt_budget = np.inf

        # UCB validation rollout parameters
        self.selection_mode = args.selection_mode
        self.selection_ucb_budget = args.selection_ucb_budget
        self.selection_ucb_c = args.selection_ucb_c

        # Output parameters
        self.silent = args.silent
        self.success_eps = args.success_eps

        self.enable_saves = args.enable_saves
        if self.enable_saves or args.load_save_run is not None:
            self.dir_saves = os.path.join(args.dir_saves, args.env_name, args.expert_alg,
                                          f"{args.student_alg}{sep}{self.exp_name}")
            os.makedirs(self.dir_saves, exist_ok=True)

            if self.enable_saves:
                run_directories = [f.name for f in os.scandir(self.dir_saves)
                                   if f.is_dir() and f.name.startswith("run")]
                run_suffixes = [int(name.split("run")[1]) for name in run_directories]
                self.run = max(run_suffixes) + 1
            else:
                self.run = args.load_save_run

            if args.load_save_run is not None:
                self.load_save = os.path.join(self.dir_saves, f"run{args.load_save_run}")
            else:
                self.load_save = None

            if not self.enable_saves:
                self.dir_saves = None
        else:
            self.dir_saves = None
            self.load_save = None

        self.enable_plots = args.enable_plots
        self.enable_render = args.enable_render
        if self.enable_plots or self.enable_render:
            self.dir_plots = os.path.join(args.dir_plots, args.env_name, args.expert_alg,
                                          f"{args.student_alg}{sep}{self.exp_name}")
            os.makedirs(self.dir_plots, exist_ok=True)
        else:
            self.dir_plots = None
        if self.enable_render:
            self.render_fps = args.render_fps
        else:
            self.render_fps = None

        self.enable_comet = args.enable_comet
        if self.enable_comet:
            self.comet_api_key = args.comet_api_key
            self.comet_proj_name = args.comet_proj_name
            self.comet_workspace = args.comet_workspace
        else:
            self.comet_api_key = None
            self.comet_proj_name = None
            self.comet_workspace = None

        self.enable_head_to_head = args.enable_head_to_head

    def set_seed(self, seed, replace_rng=True):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        random.seed(int(seed))
        if replace_rng:
            self.rng = np.random.default_rng(seed=seed)
