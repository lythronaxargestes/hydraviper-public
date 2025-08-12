import argparse
from gymnasium.spaces import Box
import numpy as np
import os
import shutil as su
from tempfile import TemporaryDirectory
import time
import torch
from tqdm import tqdm

from algorithms.maddpg import MADDPG
from algorithms.utils.maddpg.buffers import MADDPGBuffer
from config import EXPERT_CLASSES, Config
from env import get_env
from viper.eval import test_policy
from viper.utils import detach, get_success, render_rews

def parse_args():
    parser = argparse.ArgumentParser()

    # Expert parameters
    parser.add_argument("expert_alg", type=str, default="maddpg",
                        choices=EXPERT_CLASSES.keys())

    parser.add_argument("-en", dest="expert_name", type=str, default=None)
    parser.add_argument("-ed", dest="dir_experts", type=str, default="experts/")
    parser.add_argument("-lp", dest="load_pretrained", action="store_true")

    parser.add_argument("-lr", dest="lr", type=float, default=0.01)
    parser.add_argument("-g", dest="gamma", type=float, default=0.95)
    parser.add_argument("-t", dest="tau", type=float, default=0.01)
    parser.add_argument("-wr", dest="weight_reg", type=float, default=0.)
    parser.add_argument("-hs", dest="hidden_size", type=int, default=64)
    parser.add_argument("-xni", dest="explr_noise_init", type=float, default=1.)
    parser.add_argument("-xnf", dest="explr_noise_final", type=float, default=0.)

    # Environment parameters
    parser.add_argument("env_name", type=str, default="mpe_simple_adversary",
                        choices=["mpe_simple_adversary", "mpe_simple_spread",
                                 "tsc_cologne3", "tsc_ingolstadt7"])
    parser.add_argument("-ets", dest="ep_steps", type=int, default=25)
    parser.add_argument("-s", dest="seed", type=int, default=-1)

    # Training parameters
    parser.add_argument("-bs", dest="batch_size", type=int, default=1024)
    parser.add_argument("-bl", dest="buffer_len", type=int, default=int(1e6))
    parser.add_argument("-e", dest="ep_count", type=int, default=10000)
    parser.add_argument("-es", dest="ep_count_save", type=int, default=10)
    parser.add_argument("-ex", dest="ep_explr", type=int, default=75)
    parser.add_argument("-ue", dest="update_eps", type=int, default=1)
    parser.add_argument("-uet", dest="update_eps_target", type=int, default=10)

    # Evaluation parameters
    parser.add_argument("-re", dest="n_rollouts_test", type=int, default=10)
    parser.add_argument("-se", dest="success_eps", type=float, default=0.1)
    parser.add_argument("-sm", dest="selection_mode", type=str, default="success",
                        choices=["reward", "success"])

    return parser.parse_args()

class ExpertConfig(Config):
    def __init__(self, args):
        # Expert parameters
        self.expert_alg_cls = EXPERT_CLASSES[args.expert_alg.lower()]
        self.dir_experts = os.path.join(args.dir_experts, args.env_name, args.expert_alg)
        self.expert_name = args.expert_name
        self.load_pretrained = args.load_pretrained
        self.training_order = None

        self.lr = args.lr
        self.gamma = args.gamma
        self.tau = args.tau
        self.weight_reg = args.weight_reg
        self.hidden_size = args.hidden_size
        self.explr_noise_init = args.explr_noise_init
        self.explr_noise_final = args.explr_noise_final

        # Environment parameters
        self.env_name = args.env_name
        self.ep_steps = args.ep_steps
        self.state_transformer = lambda x: [detach(y) for y in x]
        if args.seed == -1:
            args.seed = np.random.default_rng().integers(1, 1000000)
        elif args.seed <= 0:
            raise ValueError("Must use positive seed value")
        self.seed = args.seed
        self.set_seed(self.seed)

        # Training parameters
        self.batch_size = args.batch_size
        self.buffer_len = args.buffer_len
        self.ep_count = args.ep_count
        self.ep_count_save = args.ep_count_save
        self.ep_explr = args.ep_explr
        self.update_eps = args.update_eps
        self.update_eps_target = args.update_eps_target

        # Evaluation parameters
        self.n_rollouts_test = args.n_rollouts_test
        self.success_eps = args.success_eps
        self.selection_mode = args.selection_mode
        self.enable_render = False

def agg_metrics(rews, infos, config):
    agg_rews = np.sum(np.mean(rews, axis=0))
    if config.env_name in ["mpe_simple_adversary", "mpe_simple_spread"]:
        cum_succ = get_success(infos, config.env_name, config.success_eps, raw=True)
        agg_succ = np.array([np.mean(succ) for succ in cum_succ]) * 100
    else:
        agg_succ = np.array([0, 0])

    if config.selection_mode == "reward":
        return agg_rews
    elif config.selection_mode == "success":
        return np.mean(agg_succ)
    else:
        raise ValueError(f"Unknown selection mode {config.selection_mode}")

def main(args):
    config = ExpertConfig(args)
    print(args)

    # Get environment
    env = get_env(config)

    if config.load_pretrained:
        # Get saved experts
        experts = config.expert_alg_cls.load(config.dir_experts, env)
    else:
        # Initialise experts
        experts = config.expert_alg_cls.init(config, env)

    start_time = time.time()
    rew, succ = test_policy(env, experts, config)
    expert_time = time.time() - start_time
    print(f"Old expert testing time: {expert_time:.2f} s")
    print(f"Reward: {render_rews(rew)}")
    if config.env_name == "mpe_simple_adversary":
        print(f"Success: (adversary) {succ[0]:.2f}% (agent) {succ[1]:.2f}%")
    elif config.env_name == "mpe_simple_spread":
        print(f"Success: {succ[0]:.2f}%")

    if isinstance(experts, MADDPG):
        buffer = MADDPGBuffer(config.buffer_len, len(env.agents),
                              [obsp.shape[0] for obsp in env.observation_space],
                              [acsp.shape[0] if isinstance(acsp, Box) else acsp.n
                               for acsp in env.action_space], config.seed)
    else:
        raise NotImplementedError

    best_ep = -1
    best_metric_agg = -np.inf
    best_eval_metric_agg = -np.inf
    best_fp = TemporaryDirectory().name
    if not os.path.exists(best_fp):
        os.makedirs(best_fp, exist_ok=True)

    for ep_i in tqdm(range(0, config.ep_count)):
        experts.prep_rollouts_q(device=config.device)

        explr_prop = max(0, config.ep_explr - ep_i) / config.ep_explr
        experts.scale_noise(config.explr_noise_final +
            (config.explr_noise_init - config.explr_noise_final) * explr_prop)
        experts.reset_noise()

        ep_rews = []
        ep_infos = []

        obss = env.reset()
        for _ in range(config.ep_steps):
            if len(obss) == len(env.agents):
                torch_obss = [torch.Tensor(obs).view(1, -1) for obs in obss]
            else:
                torch_obss = torch.Tensor(obss).view(1, -1)

            acts = experts.step(torch_obss, explore=True).squeeze()
            acts = [detach(act).flatten() for act in np.atleast_1d(acts)]

            next_obss, rews, dones, infos = env.step(acts)
            ep_rews.append(rews)
            ep_infos.append([infos])

            buffer.push(obss, acts, rews, next_obss, dones)
            obss = next_obss

            if (len(buffer) >= config.batch_size):
                experts.prep_training_q(device=config.device)
                experts.train(buffer, ep_i, config.batch_size, config.update_eps,
                              config.update_eps_target)
                experts.prep_rollouts_q(device=config.device)

        agg_metric = agg_metrics(ep_rews, ep_infos, config)

        if ep_i % config.ep_count_save == 0 or agg_metric > best_metric_agg:
            if agg_metric > best_metric_agg:
                best_metric_agg = agg_metric

            agg_rews, agg_succ = test_policy(env, experts, config)
            if config.selection_mode == "reward":
                eval_metric_agg = np.sum(agg_rews)
            elif config.selection_mode == "success":
                eval_metric_agg = np.mean(agg_succ)
            else:
                raise ValueError(f"Unknown selection mode {config.selection_mode}")

            if eval_metric_agg > best_eval_metric_agg:
                best_ep = ep_i
                experts.save(best_fp)
                best_eval_metric_agg = eval_metric_agg

    experts.load(best_fp)
    su.rmtree(best_fp)

    print(f"Best policy at episode {best_ep}, {config.selection_mode}: {best_eval_metric_agg}")

    start_time = time.time()
    rew, succ = test_policy(env, experts, config)
    expert_time = time.time() - start_time
    print(f"New expert testing time: {expert_time:.2f} s")
    print(f"Reward: {render_rews(rew)}")
    if config.env_name == "mpe_simple_adversary":
        print(f"Success: (adversary) {succ[0]:.2f}% (agent) {succ[1]:.2f}%")
    elif config.env_name == "mpe_simple_spread":
        print(f"Success: {succ[0]:.2f}%")

    dir_to_make = config.dir_experts
    if config.expert_name is not None:
        dir_to_make = os.path.join(dir_to_make, config.expert_name)
    else:
        dir_to_make = os.path.join(dir_to_make, str(time.time()))
    os.makedirs(dir_to_make, exist_ok=True)
    print("Saving policy to", dir_to_make)

    experts.save(dir_to_make)
    env.close()

if __name__ == "__main__":
    args = parse_args()
    main(args)
