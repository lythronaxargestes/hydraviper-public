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

from multiprocessing import Manager, Process
import numpy as np
import torch

from env import get_env
from viper.algorithms.base import BaseStudent
from viper.utils import detach, dict_to_list, eps, RolloutMode
from viper.wrappers import H2HAgentWrapper, TransformerPolicy

def get_rollout(env, policy, render, config):
    new_seed = config.rng.integers(100000)
    config.set_seed(new_seed, replace_rng=False)
    try:
        env.seed(new_seed)
    except AttributeError:
        pass

    success = False
    while not success:
        try:
            obss = env.reset()
            success = True
        except:
            continue
    if env.is_tsc:
        obss = dict_to_list(obss)
        last_acts = [0 for _ in env.agents]
        last_rews = {agent.name: 0 for agent in env.agents}

    dones = {"__all__": False}
    rollout = []

    if isinstance(policy, TransformerPolicy):
        policy_to_check = policy.policy
    else:
        policy_to_check = policy

    render_frames = []
    for _ in range(config.ep_steps):
        # Render
        if render:
            render = env.render(mode="rgb_array", close=False)
            render_frames.append(np.array(render[0]))

        # Action
        if isinstance(policy_to_check, BaseStudent):
            acts = np.atleast_1d(policy.predict(obss).squeeze())
        else:
            if len(obss) == len(env.agents):
                torch_obss = [torch.Tensor(obs).view(1, -1) for obs in obss]
            else:
                torch_obss = torch.Tensor(obss).view(1, -1)

            acts = policy.predict(torch_obss).squeeze()
            acts = [detach(act).flatten() for act in np.atleast_1d(acts)]
            if acts[0].size == 1:
                acts = [act[0] for act in acts]

        # Step
        success = False
        while not success:
            try:
                if env.is_tsc:
                    env_acts = {agent.name: acts[i] for i, agent in enumerate(env.agents)}
                    next_obss, env_acts, rews_dict, dones, infos = env.step(env_acts)
                    acts = dict_to_list(env_acts)
                    acts = [acts[i] if acts[i] else last_acts[i] for i in range(len(env.agents))]
                    last_acts = acts
                    last_rews.update(rews_dict)

                    next_obss = dict_to_list(next_obss)
                    rews = dict_to_list(last_rews)
                    dones = dict_to_list(dones)
                    infos = dict_to_list(infos)
                    if infos is None:
                        infos = [None for _ in rews]
                else:
                    next_obss, rews, dones, infos = env.step(acts)
                success = True
            except:
                continue

        # Rollout (s, a, r)
        rollout.append((obss, acts, rews, infos))

        # Update (and remove LazyFrames)
        obss = next_obss

        if all(dones):
            break

    if render:
        return rollout, render_frames
    else:
        return rollout

def _get_agent_rollout(rollout_dict, env, student_wrapper_i, render, config, n_rollouts,
                       indices_i, regen_env=False):
    if regen_env:
        env = get_env(config)

    rollouts_i = []
    for _ in range(n_rollouts):
        rollout = get_rollout(env, student_wrapper_i, render, config)
        rollouts_i.append(rollout)
    for i in indices_i:
        rollout_dict[i] = rollouts_i

def get_rollouts(env, policy, n_rollouts, render, config,
                 rollout_mode=RolloutMode.JOINT, experts=None):
    if experts is not None and rollout_mode != RolloutMode.JOINT:
        rollout_length = 0

        n_agents = len(env.agents)
        indices = []
        student_wrappers = []
        for i in range(n_agents):
            if rollout_mode == RolloutMode.INDEP:
                indices_i = [i]
            elif rollout_mode == RolloutMode.TEAM:
                indices_i = env.teams_map[i]
            student_wrapper_i = H2HAgentWrapper(n_agents, policy, experts,
                                                student_indices=indices_i, other_indices=None)
            indices.append(indices_i)
            student_wrappers.append(student_wrapper_i)

        rolled_out = np.zeros(n_agents, dtype=bool)
        if config.iviper_parallelise:
            manager = Manager()
            rollouts = manager.dict()

            jobs = []
            for i in range(n_agents):
                if rolled_out[i]:
                    continue

                p = Process(target=_get_agent_rollout, args=(rollouts, env, student_wrappers[i],
                                                             render, config, n_rollouts,
                                                             indices[i], True))
                jobs.append(p)
                p.start()
                rolled_out[indices[i]] = True

            for p in jobs:
                p.join()
        else:
            rollouts = {}
            for i in range(n_agents):
                if rolled_out[i]:
                    continue

                _get_agent_rollout(rollouts, env, student_wrappers[i],
                                   render, config, n_rollouts, indices[i], regen_env=False)
                rolled_out[indices[i]] = True

        for i in range(n_agents):
            if rollout_length == 0:
                rollout_length = min(len(r) for r in rollouts[i])
                merged_rollouts = rollouts[i]
            else:
                rollout_length = min(rollout_length, min(len(r) for r in rollouts[i]))
                merged_rollouts = [r[:rollout_length] for r in merged_rollouts]
                rollouts[i] = [r[:rollout_length] for r in rollouts[i]]

                for i_sub in indices[i]:
                    rolled_out[i_sub] = True
                    for j in range(len(merged_rollouts)):
                        for s in range(rollout_length):
                            # obs
                            merged_rollouts[j][s][0][i_sub] = rollouts[i][j][s][0][i_sub]
                            # act
                            merged_rollouts[j][s][1][i_sub] = rollouts[i][j][s][1][i_sub]
                            # rew
                            merged_rollouts[j][s][2][i_sub] = rollouts[i][j][s][2][i_sub]
                            # info
                            sub_infos = rollouts[i][j][s][3]
                            if isinstance(sub_infos, dict):
                                for k in sub_infos.keys():
                                    merged_rollouts[j][s][3][k][i_sub] = sub_infos[k][i_sub]
                            else:
                                for idx in range(len(sub_infos)):
                                    merged_rollouts[j][s][3][idx] = sub_infos[idx]

        rollouts = merged_rollouts
    else:
        rollouts = []
        for _ in range(n_rollouts):
            rollout = get_rollout(env, policy, render, config)
            rollouts.append(rollout)

        rollout_length = min(len(r) for r in rollouts)
        rollouts = [r[:rollout_length] for r in rollouts]

    rollouts = [step for rollout in rollouts for step in rollout]
    return rollouts

def sample(rng, obss, acts, weights, max_pts, is_reweight):
    n_agents = weights.shape[0]
    obss_range = np.arange(len(obss))

    if is_reweight:
        # According to p(s)
        obss_all = []
        acts_all = []
        weights_all = []

        if not isinstance(obss[0], list):
            obss = [[o] for o in obss]
        if not isinstance(acts[0], np.ndarray):
            acts = [[a] for a in acts]

        for i in range(n_agents):
            idx = rng.choice(obss_range, size=max_pts, p=weights[i])

            if np.array(acts[0]).size == 1:
                acts = np.array(acts)[..., None]

            obss_all.append([np.array(obss[j][i], dtype=float) for j in idx])
            acts_all.append([np.array(acts[j][i], dtype=int) for j in idx])
            weights_all.append(weights[i, idx])

        return obss_all, acts_all, weights_all
    else:
        idx = obss_range[(weights > eps(obss_range[-1] + 1)).all(axis=0)]
        if len(idx) == 0:
            idx = obss_range

        obss_all = [[obss[j][i] for j in idx] for i in range(n_agents)]
        acts_all = [[acts[j][i] for j in idx] for i in range(n_agents)]
        weights_all = weights[:, idx]

        return obss_all, acts_all, weights_all
