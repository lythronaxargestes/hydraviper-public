from collections import namedtuple
import numpy as np

from algorithms.mplight import MPLight
from envs.mpe.environment import MultiAgentEnv
import envs.mpe.scenarios as scenarios
from envs.tsc.enums import ObsEnum, ObsSharing, RewEnum, RewOps
from envs.tsc.sumo_env import MultiAgentSumoEnv

def get_env(config, render=False):
    env_name = config.env_name

    is_adversary = lambda a: hasattr(a, "adversary") and a.adversary

    if env_name.startswith("tsc"):
        tsc_name = env_name.replace("tsc_", "")
        TSCConfig = namedtuple("TSCConfig", ["alg_cls", "roadnet", "dir_data", "enable_logs",
            "sim_render", "obs_feat", "obs_sharing", "rew_feat", "rew_lambda",
            "rew_eval_feat", "rew_eval_lambda", "rew_op", "rew_map", "rew_norm", "info_feat",
            "info_mode", "sim_dims", "time_start", "time_end", "time_prerun", "time_delta",
            "time_delta_act", "time_yellow", "time_red", "time_green_lower", "time_green_upper",
            "seed", "fixed_ts", "sumo_silent", "visualise_zoom", "visualise_x", "visualise_y",
            "failure_prob", "failure_start", "failure_time", "noise_mean", "noise_sd",
            "program_ids", "imitation_alg_cls", "imitation_load_save"])

        if config.expert_alg_cls == MPLight:
            obs_feat = [ObsEnum.PHASE, ObsEnum.PRESSURE]
        else:
            obs_feat = [ObsEnum.PRESSURE]

        dir_data = "envs/tsc"
        sim_render = "rgb_array" if render else None
        sim_dims = (1280, 720) if config.enable_render else None
        program_id = None

        env_config = TSCConfig(alg_cls=None, roadnet=tsc_name, dir_data=dir_data,
                               enable_logs=False, sim_render=sim_render, obs_feat=obs_feat,
                               obs_sharing=ObsSharing.SELF, rew_feat=[RewEnum.QUEUE],
                               rew_lambda=[1.], rew_eval_feat=[RewEnum.QUEUE], rew_eval_lambda=[1.],
                               rew_op=RewOps.SUM, rew_map=lambda x: x, rew_norm=False, info_feat=[],
                               info_mode=None, sim_dims=sim_dims, time_start=None, time_end=None,
                               time_prerun=900, time_delta=20, time_delta_act=20, time_yellow=3,
                               time_red=1, time_green_lower=20, time_green_upper=None,
                               seed=config.seed, fixed_ts=False, sumo_silent=True,
                               visualise_zoom=None, visualise_x=None, visualise_y=None,
                               failure_prob=0, failure_start=None, failure_time=None,
                               noise_mean=0, noise_sd=0, program_ids=program_id,
                               imitation_alg_cls=None, imitation_load_save=None)
        env = MultiAgentSumoEnv.init_from_config(env_config)
        teams = [list(np.arange(env.nagents))]

    elif env_name.startswith("mpe"):
        mpe_name = env_name.replace("mpe_", "")
        mpe_scenario = scenarios.load(f"{mpe_name}.py").Scenario()
        world = mpe_scenario.make_world()
        env = MultiAgentEnv(
            world,
            mpe_scenario.reset_world,
            mpe_scenario.reward,
            mpe_scenario.observation,
            mpe_scenario.benchmark_data,
            discrete_action=True
        )
        env.seed(config.seed)
        env.nagents = len(env.world.agents)
        teams = [[i for i, a in enumerate(env.world.agents) if is_adversary(a)],
                 [i for i, a in enumerate(env.world.agents) if not is_adversary(a)]]
        teams = [l for l in teams if len(l) > 0]

    else:
        raise ValueError("Unknown env class")

    env.teams = teams
    env.teams_map = {}
    for team in teams:
        for agent in team:
            env.teams_map[agent] = team
    env.is_tsc = env_name.startswith("tsc")

    training_order_len = 0 if config.training_order is None else len(config.training_order)
    if training_order_len > 0:
        if training_order_len != env.nagents:
            raise ValueError(f"Expected {env.nagents} agents in training order, " +
                             f"got {training_order_len}")

        env.agent_order = []
        agent_names = [agent.name for agent in env.agents]
        agent_range = set(np.arange(env.nagents))
        for agent_str in config.training_order:
            if agent_str in agent_names:
                agent_idx = agent_names.index(agent_str)
                env.agent_order.append(agent_idx)
            elif (float(agent_str) == int(agent_str)) and (int(agent_str) in agent_range):
                env.agent_order.append(int(agent_str))
            else:
                raise ValueError(f"Unknown agent ID or index {agent_str} in training order")
    else:
        env.agent_order = None

    return env
