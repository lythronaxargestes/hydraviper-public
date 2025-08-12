from line_profiler import profile

import paths
import sys
sys.path.extend([getattr(paths, x) for x in dir(paths) if not x.startswith("__")])

import argparse
import json
import numpy as np
import os
import time

from logger import CometSummaryWriter
from config import (Config, STUDENT_CLASSES, LEARNER_CLASSES, EXPERT_CLASSES,
                    GROUPER_CLASSES, GROUPER_CLUSTERING_CLASSES)
from env import get_env
from viper.eval import (head_to_head_eval, identify_best_policy, test_policy)
from viper.train import train_dagger, train_imitation
from viper.utils import render_rews, SelectionMode
from viper.wrappers import H2HAgentWrapper

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("student_alg", type=str, default="maviper",
                        choices=STUDENT_CLASSES.keys())

    # Expert parameters
    parser.add_argument("expert_alg", type=str, default="maddpg",
                        choices=EXPERT_CLASSES.keys())
    parser.add_argument("-ed", dest="dir_experts", type=str, default="experts/")
    parser.add_argument("-yg", dest="enable_gpu", action="store_true")

    # Environment parameters
    parser.add_argument("env_name", type=str, default="tsc_grid4x4",
                        choices=["mpe_simple_adversary", "mpe_simple_spread",
                                 "tsc_cologne3", "tsc_ingolstadt7"])
    parser.add_argument("-ets", dest="ep_steps", type=int, default=360)
    parser.add_argument("-ees", dest="eval_ep_steps", type=int, default=360)
    parser.add_argument("-s", dest="seed", type=int, default=-1)

    # DT parameters
    parser.add_argument("-tl", dest="dt_learner_alg", type=str, default="dtc",
                        choices=LEARNER_CLASSES.keys())
    parser.add_argument("-td", dest="dt_max_depth", type=int, default=4)
    parser.add_argument("-ts", dest="dt_min_samples", type=int, default=1)
    parser.add_argument("-tf", dest="dt_feat_threshold", type=float, default=1e-2)
    parser.add_argument("-tid", dest="dt_impurity_depth", type=int, default=0)
    parser.add_argument("-tn", dest="dt_n_trees", type=int, default=3)

    # DAGGER parameters
    parser.add_argument("-di", dest="dagger_iters", type=int, default=100)
    parser.add_argument("-ds", dest="dagger_samples", type=int, default=300000)
    parser.add_argument("-rt", dest="n_rollouts_train", type=int, default=50)
    parser.add_argument("-re", dest="n_rollouts_test", type=int, default=50)
    parser.add_argument("-rx", dest="n_rollouts_expert", type=int, default=None)

    parser.add_argument("-tm", dest="training_mode", type=str, default="parallel",
                        choices=["parallel", "imitation"])
    parser.add_argument("-to", dest="training_order", type=str, nargs="+")
    parser.add_argument("-dr", dest="dagger_reweight", action="store_true")
    parser.add_argument("-ip", dest="iviper_parallelise", action="store_true")
    parser.add_argument("-qs", dest="use_q_store", action="store_true")

    # MAVIPER parameters
    parser.add_argument("-ma", dest="ma_act_samples", type=int, default=None)
    parser.add_argument("-mi", dest="ma_indep", action="store_true")
    parser.add_argument("-mo", dest="ma_oneshot", action="store_true")
    parser.add_argument("-mt", dest="ma_threshold", type=float, default=0.6)

    # Agent grouping parameters
    parser.add_argument("-gm", dest="group_mode", type=str, default="env",
                        choices=GROUPER_CLASSES.keys())
    parser.add_argument("-gs", dest="group_str", type=str)
    parser.add_argument("-gca", dest="group_cluster_alg", type=str, default="kmeans",
                        choices=GROUPER_CLUSTERING_CLASSES.keys())
    parser.add_argument("-gcn", dest="group_cluster_num", type=int, default=None)

    # Adaptive training rollout parameters
    parser.add_argument("-is", dest="enable_is", action="store_true")
    parser.add_argument("-ism", dest="is_mode", type=str, default=None,
                        choices=["step"])
    parser.add_argument("-isi", dest="is_iters", type=int,
                        nargs="+", default=[np.inf])
    parser.add_argument("-isb", dest="is_budget", type=int,
                        nargs="+", default=[-1])
    parser.add_argument("-isa", dest="is_adapt_budget", type=int, default=None)

    # UCB validation rollout parameters
    parser.add_argument("-sm", dest="selection_mode", type=str, default="auto",
                        choices=[e.value for e in SelectionMode])
    parser.add_argument("-sub", dest="selection_ucb_budget", type=int, default=None)
    parser.add_argument("-suc", dest="selection_ucb_c", type=float, default=4)

    # Output parameters
    parser.add_argument("-n", dest="exp_name", type=str, default=None)
    parser.add_argument("-si", dest="silent", action="store_true")
    parser.add_argument("-se", dest="success_eps", type=float, default=0.1)

    parser.add_argument("-ys", dest="enable_saves", action="store_true")
    parser.add_argument("-sd", dest="dir_saves", type=str, default="saves/")
    parser.add_argument("-slr", dest="load_save_run", type=int, default=None)

    parser.add_argument("-yp", dest="enable_plots", action="store_true")
    parser.add_argument("-pd", dest="dir_plots", type=str, default="plots/")

    parser.add_argument("-yr", dest="enable_render", action="store_true")
    parser.add_argument("-rf", dest="render_fps", type=float, default=5)

    parser.add_argument("-yc", dest="enable_comet", action="store_true")
    parser.add_argument("-ck", dest="comet_api_key", type=str, default="[key]")
    parser.add_argument("-cw", dest="comet_workspace", type=str, default="[workspace]")
    parser.add_argument("-cp", dest="comet_proj_name", type=str, default="hydraviper")

    parser.add_argument("-yh", dest="enable_head_to_head", action="store_true")

    return parser.parse_args()

@profile
def main(args):
    config = Config(args)
    print(args)
    if config.dir_saves is not None:
        with open(os.path.join(config.dir_saves, "args.txt"), "w") as f:
            json.dump(args.__dict__, f, indent=2)
    logger = CometSummaryWriter(config.comet_api_key, config.comet_proj_name,
                                config.comet_workspace, config.exp_name)

    # Get environment
    env = get_env(config)

    # Get saved experts
    expert_name = config.expert_alg_cls.__name__
    experts = config.expert_alg_cls.load(config.dir_experts, env, device=config.device)
    experts.prep_rollouts_q(device=config.device)

    print(f"Testing {expert_name} experts")
    expert_wrapper = H2HAgentWrapper(len(env.agents), [None], experts, student_indices=[],
                                     other_indices=None)
    start_time = time.time()
    rew, succ = test_policy(env, expert_wrapper, config)
    expert_time = time.time() - start_time
    print(f"Expert testing time: {expert_time:.2f} s")
    logger.add_scalar_by_agent("expert_eval_rew", rew)
    print(f"Reward: {render_rews(rew)}")
    if config.env_name == "mpe_simple_adversary":
        logger.add_scalar("expert_eval_succ_adversary", succ[0])
        logger.add_scalar("expert_eval_succ_agent", succ[1])
        print(f"Success: (adversary) {succ[0]:.2f}% (agent) {succ[1]:.2f}%")
    elif config.env_name == "mpe_simple_spread":
        logger.add_scalar("expert_eval_succ", succ[0])
        print(f"Success: {succ[0]:.2f}%")

    # Train or get students
    student_name = config.student_alg_cls.__name__
    if config.load_save is not None:
        print(f"Loading {student_name} students from {config.load_save}")
        students = config.student_alg_cls.load(config.load_save)
    else:
        print(f"Training {student_name} students")
        students = config.student_alg_cls.init(config, env)
        start_time = time.time()

        if config.grouper_cls is None:
            teams_map = env.teams_map
        else:
            print("Generating agent groups")
            grouper = config.grouper_cls(experts, env, config)
            grouper.fit()
            print(grouper.named_groups)
            teams_map = grouper.teams_map

        if config.training_mode == "imitation":
            best_student = train_imitation(env, experts, students, config,
                                           silent=config.silent, logger=logger)

        else:
            students_set = train_dagger(env, experts, students, config,
                                        teams_map=teams_map,
                                        silent=config.silent, logger=logger)

            print(f"Identifying best {student_name} student")
            best_student = identify_best_policy(env, students_set, config, experts)

    train_time = time.time() - start_time
    print(f"Total training time: {train_time:.2f} s")
    logger.add_scalar("total_train_time", train_time, global_iter=None)

    if config.dir_saves is not None and config.load_save is None:
        best_student.save(config.dir_saves, f"student")
    if config.dir_plots is not None:
        best_student.visualise()

    print("Starting evaluation")
    if config.enable_head_to_head:
        head_to_head_eval(best_student, student_name, "DT",
                          experts, expert_name, "NN", env, config, logger)

    print(f"Evaluating all {student_name} students")
    start_time = time.time()
    env = get_env(config, render=config.enable_render)
    rew, succ = test_policy(env, best_student, config, render=config.enable_render)
    student_time = time.time() - start_time
    print(f"Student testing time: {student_time:.2f} s")
    print(f"Reward: {render_rews(rew)}")
    logger.add_scalar_by_agent("student_eval_rew", rew)
    if config.env_name == "mpe_simple_adversary":
        logger.add_scalar("student_eval_succ_adversary", succ[0])
        logger.add_scalar("student_eval_succ_agent", succ[1])
        print(f"Success: (adversary) {succ[0]:.2f}% (agent) {succ[1]:.2f}%")
    elif config.env_name == "mpe_simple_spread":
        logger.add_scalar("student_eval_succ", succ[0])
        print(f"Success: {succ[0]:.2f}%")

    env.close()

if __name__ == "__main__":
    args = parse_args()
    main(args)
