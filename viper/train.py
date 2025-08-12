from copy import deepcopy
from gymnasium import spaces
from line_profiler import profile
import numpy as np
import time
import torch

from algorithms.maddpg import MADDPG
from algorithms.mplight import MPLight
from algorithms.utils.maddpg.misc import gumbel_softmax
from algorithms.utils.mplight.frap import DiscreteActionValue
from viper.algorithms.base import BaseStudent
from viper.algorithms.hydraviper import HYDRAVIPERPolicy
from viper.algorithms.iviper import IVIPERPolicy
from viper.algorithms.maviper import MAVIPERPolicy
from viper.eval import eval_accuracy
from viper.q_store import QValueStore
from viper.rl import get_rollouts, sample, RolloutMode
from viper.utils import (detach, eps, get_success, normalise, transpose_by_agent, render_rews,
                         sample_joint_acts)
from viper.wrappers import TransformerPolicy

@profile
def predict_weight(store, student, obss, acts, rng, teams_map=None, ma_act_samples=None):
    n_obss = len(obss)

    if type(store.teacher) in [MADDPG, MPLight]:
        k_arr = np.arange(n_obss)
        act_counts = [act_space.n if isinstance(act_space, spaces.Discrete) else
                      act_space.shape[0] for act_space in store.action_space]

        weights = np.ones((store.n_agents, n_obss))
        if teams_map is None:
            teams_map = {i: [list(np.arange(store.n_agents))] for i in range(store.n_agents)}

        if type(student) == IVIPERPolicy:
            for i in range(store.n_agents):
                expert_q_vals_i = store[i, k_arr, acts]

                dummy_team_i = list(np.arange(store.n_agents))
                dummy_team_i.remove(i)
                worst_acts_team = sample_joint_acts(acts, i, dummy_team_i, act_counts,
                                                    rng, n_act_samples=None, enum_self=True)

                worst_q_vals_i = np.full_like(expert_q_vals_i, np.inf)
                for worst_acts in worst_acts_team:
                    next_worst_q_vals_i = store[i, k_arr, worst_acts]
                    next_worst_q_vals_i = np.reshape(next_worst_q_vals_i, (n_obss))
                    worst_q_vals_i = np.minimum(worst_q_vals_i, next_worst_q_vals_i)

                weights[i, :] = np.maximum(expert_q_vals_i - worst_q_vals_i, eps(n_obss))

        elif type(student) == HYDRAVIPERPolicy:
            marked = np.zeros(store.n_agents)

            for _, team in teams_map.items():
                opponents_team = list(set(range(store.n_agents)).difference(team))
                worst_acts_team = sample_joint_acts(acts, None, opponents_team,
                                                    act_counts, rng, n_act_samples=ma_act_samples,
                                                    enum_self=False)[0]

                expert_q_vals_team = np.zeros(n_obss)
                for i in team:
                    if not marked[i]:
                        expert_q_vals_team += store[i, k_arr, acts]
                expert_q_vals_team /= len(team)

                worst_q_vals_team = np.zeros(n_obss)
                n_reps = int(len(worst_acts_team) // n_obss)
                worst_acts_team = np.reshape(worst_acts_team, (n_obss, n_reps, -1))
                for k, worst_act in enumerate(worst_acts_team):
                    worst_q_vals_k = np.zeros(n_reps)
                    for i in team:
                        if not marked[i]:
                            rep_k_arr = np.full(n_reps, k)
                            worst_q_vals_k += store[i, rep_k_arr, worst_act]
                        worst_q_vals_team[k] = np.min(worst_q_vals_k) / len(team)

                team_weights = np.maximum(expert_q_vals_team - worst_q_vals_team, eps(n_obss))
                for i in team:
                    if not marked[i]:
                        marked[i] = 1
                        weights[i, :] = team_weights.copy()

        elif type(student) == MAVIPERPolicy:
            for i in range(store.n_agents):
                team_i = teams_map[i]
                expert_acts = sample_joint_acts(acts, i, team_i, act_counts,
                                                rng, n_act_samples=ma_act_samples, enum_self=False)

                n_reps = int(len(expert_acts[0]) // n_obss)
                rep_k_arr = np.repeat(k_arr, n_reps)
                expert_q_vals_i = store[i, rep_k_arr, expert_acts[0]]

                opponents_i = list(set(range(store.n_agents)).difference(team_i))
                worst_acts_team = sample_joint_acts(acts, -1, opponents_i, act_counts,
                                                    rng, n_act_samples=ma_act_samples,
                                                    enum_self=False)[0]

                worst_q_vals_i = np.zeros(len(worst_acts_team))
                n_reps_per_obs = int(len(worst_acts_team) // n_obss)
                ma_n_samples = np.inf if ma_act_samples is None else ma_act_samples
                n_opponent_acts = min(int(np.prod([act_counts[i] for i in opponents_i])),
                                      ma_n_samples)
                rep_k_arr = np.repeat(np.arange(len(worst_acts_team)) // n_reps_per_obs,
                                      n_opponent_acts)

                worst_acts_cat = []
                for worst_acts_t in worst_acts_team:
                    worst_acts_all = sample_joint_acts([worst_acts_t], i, team_i, act_counts,
                                                       rng, n_act_samples=ma_act_samples,
                                                       enum_self=False)
                    worst_acts_cat.extend(worst_acts_all[0])

                expert_q_vals_i = np.reshape(expert_q_vals_i, (n_obss, -1))
                expert_q_vals_i = np.mean(expert_q_vals_i, axis=1)

                worst_q_vals_i = store[i, rep_k_arr, worst_acts_cat]
                worst_q_vals_i = np.reshape(worst_q_vals_i, (n_obss, -1, n_opponent_acts))
                worst_q_vals_i = np.mean(worst_q_vals_i, axis=2)
                worst_q_vals_i = np.min(worst_q_vals_i, axis=1)

                q_val_diff = expert_q_vals_i - worst_q_vals_i
                weights[i, :] = np.maximum(q_val_diff, eps(n_obss))

        return weights

    else:
        raise ValueError("Unknown teacher class")

def collate_pol_prob(obss, acts, policy, n_rollouts, device="cuda"):
    n_obss = len(obss)
    n_agents = policy.n_agents
    steps_per_rollout = int(n_obss / n_rollouts)
    weights = np.ones((n_agents, n_obss))

    obss_by_agent = transpose_by_agent(obss)
    acts_by_agent = transpose_by_agent(acts)

    for i in range(n_agents):
        obss_i = np.array(obss_by_agent[i], dtype=float)
        sample_idx = np.arange(len(obss_i))
        sample_idx = sample_idx.reshape(-1, steps_per_rollout)[:, 1:].flatten()

        acts_i = np.atleast_1d(np.array(acts_by_agent[i]).squeeze())
        if np.ndim(acts_i) > 1 and acts_i.shape[-1] > 1:
            acts_i = np.argmax(acts_i, axis=-1)
        acts_i = acts_i[sample_idx - 1]

        if isinstance(policy, BaseStudent):
            obss_cat = [obss_i for _ in range(n_agents)]
            pol_prob = np.array(policy.predict_proba(obss_cat, index=i)).squeeze()
        else:
            obss_torch = torch.from_numpy(obss_i).float()
            pol_prob = policy.agents[i].policy(obss_torch)
            if isinstance(pol_prob, DiscreteActionValue):
                pol_prob = pol_prob.q_values
            pol_prob = detach(gumbel_softmax(pol_prob, hard=False, device=device)).squeeze()

        pol_prob_act = np.clip(pol_prob[sample_idx - 1, acts_i], eps(n_obss), 1 / eps(n_obss))
        weights[i, sample_idx] = pol_prob_act

    return weights

def reweight(reweight_mode, weights, obss, old_pol_acts, old_pol_prob, new_pol, n_old_rollouts):
    if reweight_mode is None:
        return weights

    weights = weights.copy()

    n_obss = len(obss)
    n_agents = new_pol.n_agents
    steps_per_rollout = int(n_obss / n_old_rollouts)

    obss_by_agent = transpose_by_agent(obss)
    acts_by_agent = transpose_by_agent(old_pol_acts)

    for idx in range(n_agents):
        pol_prob = old_pol_prob[idx]
        act_ratio = np.ones_like(pol_prob)

        obss_i = np.array(obss_by_agent[idx], dtype=float)
        sample_idx = np.arange(len(obss_i))
        sample_idx = sample_idx.reshape(-1, steps_per_rollout)[:, 1:].flatten()

        acts_i = np.atleast_1d(np.array(acts_by_agent[idx]).squeeze())
        if np.ndim(acts_i) > 1 and acts_i.shape[-1] > 1:
            acts_i = np.argmax(acts_i, axis=-1)
        acts_i = acts_i[sample_idx - 1]

        obss_cat = [obss_i for _ in range(n_agents)]
        new_prob = np.array(new_pol.predict_proba(obss_cat, index=idx)).squeeze()
        new_prob /= np.maximum(eps(n_obss), np.sum(new_prob, axis=-1)[:, None])
        new_prob_act = np.clip(new_prob[sample_idx - 1, acts_i], eps(n_obss), 1 / eps(n_obss))

        act_ratio[sample_idx] = new_prob_act / pol_prob[sample_idx]
        act_ratio = np.clip(act_ratio, 1e-2, 1e2)

        for rollout_k in range(n_old_rollouts):
            start_idx = rollout_k * steps_per_rollout
            end_idx = (rollout_k + 1) * steps_per_rollout

            weight_idx = np.arange(start_idx, end_idx)
            weights[idx][weight_idx] *= act_ratio[start_idx:end_idx]

    return weights

@profile
def train_dagger(env, teacher, student, config,
                 teams_map=None, silent=False, logger=None):
    # Step 0: Setup
    state_transformer = config.state_transformer
    students = []
    if teams_map is None:
        teams_map = env.teams_map

    # Step 1: Generate some supervised traces into the buffer
    if not silent:
        print("DAGGER - Step 1")
    trace = get_rollouts(env, teacher, config.n_rollouts_expert, render=False, config=config)
    obss = [state_transformer(obs) for obs, _, _, _ in trace]
    acts = [act for _, act, _, _ in trace]

    # [sample, agent]
    obss = [[np.array(ob).squeeze() for ob in obs] for obs in obss]
    acts = [np.array(act).squeeze() for act in acts]
    store = QValueStore(teacher, teacher.n_agents, obss, acts, env.action_space, config.use_q_store)
    weights = predict_weight(store, student, obss, acts, config.rng,
                             teams_map, config.ma_act_samples)
    if config.enable_is:
        student_acts_all = acts.copy()
        weights_is = weights
        pol_prob = collate_pol_prob(obss, acts, teacher, config.n_rollouts_expert, config.device)
        n_rollouts_done = config.n_rollouts_expert

    # Step 2: Dagger outer loop
    reweight_iters = config.is_iters
    reweight_rollouts = config.is_budget
    reweight_pointer = 0
    reweight_adaptive_budget = config.is_adapt_budget
    dropped_num = 0

    for i in range(config.dagger_iters):
        n_obss = len(obss)
        if not silent:
            print(f"DAGGER - Step 2 Iteration {i + 1}")
            print(f"Samples: {n_obss}")

        do_is_rollout = ((reweight_pointer < len(reweight_iters)) and
                         (reweight_iters[reweight_pointer] > 0) and config.enable_is)
        reweight_iters[reweight_pointer] -= 1
        if do_is_rollout and (i < config.dagger_iters - 1):
            rollouts_to_run = reweight_rollouts[reweight_pointer]

            if rollouts_to_run == -1:
                if i == 0:
                    rollouts_to_run = config.n_rollouts_train
                else:
                    rollouts_to_run = int(np.ceil(dropped_num / config.ep_steps))
                rollouts_to_run = max(min(rollouts_to_run, reweight_adaptive_budget), 0)
                reweight_adaptive_budget -= rollouts_to_run
        else:
            rollouts_to_run = config.n_rollouts_train

        if reweight_iters[reweight_pointer] <= 0:
            reweight_pointer += 1

        # Step 2a: Train from a random subset of aggregated data
        n_samples = min(n_obss, config.dagger_samples)
        weights_sample = weights_is if config.enable_is else weights
        weights_sample = np.array([normalise(w) for w in weights_sample])

        if not silent:
            print("Dropped samples:")
            dropped_num = []
            for agent_i, weights_i in enumerate(weights_sample):
                dropped_n = np.sum(weights_i <= eps(n_obss))
                dropped_num.append(dropped_n)
                dropped_frac = dropped_n / n_obss
                print(agent_i, f"{dropped_frac * 100:.2f}% ({dropped_n} / {n_obss})")
            dropped_num = min(dropped_num)

        train_set = sample(config.rng, obss, acts, weights_sample,
                           n_samples, config.dagger_reweight)
        obss_train, acts_train, weights_train = train_set
        if config.dagger_reweight:
            weights_train = [np.ones(n_samples) for _ in weights_train]
        weights_train = np.array([normalise(w) for w in weights_train])

        # Step 2a.1: Fit student to data
        obss_train = [np.array(obs) for obs in obss_train]
        acts_train = [np.array(act) for act in acts_train]
        start_time = time.time()
        student.fit(obss_train, acts_train, weights=weights_train)

        # Step 2a.2: Predict on entire observation set
        obss_eval = transpose_by_agent(obss)
        acts_eval = transpose_by_agent(acts)
        acts_pred = student.predict(obss_eval)

        if not silent:
            eval_accuracy(acts_eval, acts_pred, i, logger)

        if config.enable_is:
            weights_is = reweight(config.is_mode, weights, obss, student_acts_all, pol_prob,
                                  student, n_rollouts_done)

        # Step 2b: Generate trace using student
        if rollouts_to_run > 0:
            if type(student) == IVIPERPolicy:
                rollout_mode = RolloutMode.INDEP
            else:
                rollout_mode = RolloutMode.JOINT
            wrapped_student = TransformerPolicy(student, state_transformer)
            student_trace = get_rollouts(env, wrapped_student, rollouts_to_run,
                                         render=False, config=config,
                                         rollout_mode=rollout_mode, experts=teacher)

            if i < config.dagger_iters - 1:
                student_obss = [state_transformer(obs) for obs, _, _, _ in student_trace]
                student_obss = [[np.array(ob).squeeze() for ob in obs] for obs in student_obss]
                student_acts = [act for _, act, _, _ in student_trace]
                student_acts = [np.array(act).squeeze() for act in student_acts]

                # Step 2c: Query the oracle for supervision
                # at the interface level, order matters, since teacher.predict may run updates
                student_obss_by_agent = transpose_by_agent(student_obss)
                teacher_acts = [detach(teacher.predict(np.array(ob, dtype=float), index=agent_i))
                                for agent_i, ob in enumerate(student_obss_by_agent)]
                teacher_acts = transpose_by_agent(teacher_acts)
                teacher_acts = [np.array(act).squeeze() for act in teacher_acts]

                # Step 2d: Add the augmented state-action pairs back to aggregate
                obss.extend(student_obss)
                acts.extend(teacher_acts)
                store.update(obss, acts)

                new_weights = predict_weight(store, student, student_obss, teacher_acts,
                                             config.rng, teams_map, config.ma_act_samples)
                weights = np.hstack((weights, new_weights))

                if config.enable_is:
                    student_acts_all.extend(student_acts)
                    weights_is = np.hstack((weights_is, new_weights))

                    new_pol_prob = collate_pol_prob(student_obss, student_acts, student,
                                                    rollouts_to_run)
                    pol_prob = np.hstack((pol_prob, new_pol_prob))
                    n_rollouts_done += rollouts_to_run

            # Step 2e: Estimate the reward
            if not silent:
                # Rollout, step, agent
                raw_rews = np.array([rew for _, _, rew, _ in student_trace])
                raw_rews = raw_rews.reshape((rollouts_to_run, -1, store.n_agents))
                if config.env_name.startswith("mpe"):
                    raw_rews = np.sum(raw_rews, axis=1)
                else:
                    raw_rews = np.mean(raw_rews, axis=1)
                cur_rew = np.mean(raw_rews, axis=0)
                print(f"Reward: {render_rews(cur_rew)}")
                logger.add_scalar_by_agent("student_train_rew", cur_rew, global_iter=i)

                if config.env_name in ["mpe_simple_adversary", "mpe_simple_spread"]:
                    infos_cat = np.array([info for _, _, _, info in student_trace])
                    infos_cat = infos_cat.reshape((rollouts_to_run, config.ep_steps))
                    agg_suc = get_success(infos_cat, config.env_name, config.success_eps)
                    if config.env_name == "mpe_simple_adversary":
                        logger.add_scalar("student_train_succ_adversary", agg_suc[0], global_iter=i)
                        logger.add_scalar("student_train_succ_agent", agg_suc[1], global_iter=i)
                        print(f"Success: (adversary) {agg_suc[0]:.2f}% (agent) {agg_suc[1]:.2f}%")
                    elif config.env_name == "mpe_simple_spread":
                        logger.add_scalar("student_train_succ", agg_suc[0], global_iter=i)
                        print(f"Success: {agg_suc[0]:.2f}%")

        if not silent:
            train_time = time.time() - start_time
            print(f"Training time: {train_time:.2f} s")
            logger.add_scalar("train_time", train_time, global_iter=i)

            print("Feature set:")
            for agent_i, feature_set in enumerate(student.feature_set):
                print(agent_i, feature_set)

        if type(student) == MAVIPERPolicy:
            student.env = None
        student_iter = deepcopy(student)
        students.append(student_iter)
        if type(student) == MAVIPERPolicy:
            student.env = env

        if config.dir_saves is not None:
            students[-1].save(config.dir_saves, f"student_{i}")

    return students

def train_imitation(env, teacher, student, config, silent=False, logger=None):
    # Step 0: Setup
    state_transformer = config.state_transformer
    start_time = time.time()

    # Step 1: Generate some supervised traces into the buffer
    n_rollouts = config.n_rollouts_expert + (config.dagger_iters * config.n_rollouts_train)
    trace = get_rollouts(env, teacher, n_rollouts, render=False, config=config)
    obss = [state_transformer(obs) for obs, _, _, _ in trace]
    acts = [act for _, act, _, _ in trace]

    # Step 2: Dagger outer loop
    # Step 2a.1: Fit student to data
    weights = np.ones((teacher.n_agents, len(obss)))
    train_set = sample(config.rng, obss, acts, weights, np.inf, is_reweight=False)
    obss_train, acts_train, _ = train_set
    obss_train = [np.array(obs) for obs in obss_train]
    acts_train = [np.array(act) for act in acts_train]

    student.fit(obss_train, acts_train, weights=weights)

    if not silent:
        # Step 2a.2: Predict on entire observation set
        obss_eval = transpose_by_agent(obss)
        acts_eval = transpose_by_agent(acts)
        acts_pred = student.predict(obss_eval)

        eval_accuracy(acts_eval, acts_pred, iter=0, logger=logger)

        train_time = time.time() - start_time
        print(f"Training time: {train_time:.2f} s")
        logger.add_scalar("train_time", train_time, global_iter=0)

        print("Feature set:")
        for agent_i, feature_set in enumerate(student.feature_set):
            print(agent_i, feature_set)

    return student
