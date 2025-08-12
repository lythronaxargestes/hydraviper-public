import cv2
import imageio as ii
import itertools as it
import numpy as np
import os
import time

from viper.algorithms.iviper import IVIPERPolicy
from viper.rl import get_rollouts, RolloutMode
from viper.utils import get_success, render_rews, SelectionMode
from viper.wrappers import H2HAgentWrapper, HybridStudentWrapper, TransformerPolicy

def test_policy(env, policy, config, experts=None, render=False, n_rollouts=None,
                rollout_mode=RolloutMode.JOINT):
    wrapped_student = TransformerPolicy(policy, config.state_transformer)

    cum_rew = []
    cum_render = []
    infos_cat = []
    if n_rollouts is None:
        n_rollouts = config.n_rollouts_test
    for _ in range(n_rollouts):
        if render and env.is_tsc:
            env.render_mode = "rgb_array"
        student_trace = get_rollouts(env, wrapped_student, n_rollouts=1, render=render,
                                     config=config, rollout_mode=rollout_mode, experts=experts)

        if render:
            student_trace, render_frames = student_trace
            cum_render.append(render_frames)
            if env.is_tsc:
                env.render_mode = None

        if config.env_name.startswith("mpe"):
            rews_all = np.array(list(rew for _, _, rew, _ in student_trace))
            rews_sum = np.sum(rews_all, axis=0)
            cum_rew.append(rews_sum)
        else:
            cum_rew.extend((rew for _, _, rew, _ in student_trace))

        infos_cat.append([info for _, _, _, info in student_trace])

    agg_rew = np.mean(cum_rew, axis=0)
    if config.env_name in ["mpe_simple_adversary", "mpe_simple_spread"]:
        cum_succ = get_success(infos_cat, config.env_name, config.success_eps, raw=True)
        agg_succ = np.array([np.mean(succ) for succ in cum_succ]) * 100
    else:
        cum_succ = None
        agg_succ = np.array([0, 0])

    if render:
        save_render(cum_render, cum_rew, cum_succ, config)

    return agg_rew, agg_succ

def test_policy_set(env, policies, config, experts=None, n_rollouts=None,
                    rollout_mode=RolloutMode.JOINT):
    rews_all = []
    succs_all = []

    for policy_set in policies:
        rews, succs = test_policy(env, policy_set, config, experts, render=False,
                                  n_rollouts=n_rollouts, rollout_mode=rollout_mode)
        rews_all.append(rews)
        succs_all.append(succs)

    return rews_all, succs_all

def save_render(render_frames, rews, succs, config):
    if succs is not None:
        succs = np.atleast_2d(succs)
    render_frames_all = []
    for i, rollout_frames in enumerate(render_frames):
        rew_text = f"Reward: {rews[i]}"
        if succs is not None:
            succ_text = f"Successes: {succs[..., i]}"

        for frame in rollout_frames:
            cv2.putText(frame, rew_text, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))
            if succs is not None:
                cv2.putText(frame, succ_text, (5, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))
            render_frames_all.append(frame)

    datetime = time.time()
    path = os.path.join(config.dir_plots, f"{datetime}.gif")
    print("Saving rollouts to", path)
    ii.mimsave(path, render_frames_all, fps=config.render_fps)

def identify_best_policy(env, policies, config, experts):
    if config.selection_mode == SelectionMode.AUTO:
        if config.student_alg_cls == IVIPERPolicy:
            selection_mode = SelectionMode.INDEP
        else:
            selection_mode = SelectionMode.JOINT
    else:
        selection_mode = config.selection_mode

    if selection_mode == SelectionMode.UCB:
        return _identify_best_policy_ucb(env, policies, config, experts)
    else:
        if selection_mode == SelectionMode.INDEP:
            rollout_mode = RolloutMode.INDEP
        else:
            rollout_mode = RolloutMode.TEAM
        rews, _ = test_policy_set(env, policies, config, experts, rollout_mode=rollout_mode)

        rews_tot = [np.sum(rew) for rew in rews]
        policy_infos = list(zip(range(len(policies)), policies, rews_tot, rews))

        if selection_mode in [SelectionMode.INDEP, SelectionMode.JOINT]:
            joint = (selection_mode == SelectionMode.JOINT)
            return _identify_best_policy_rew(env, policy_infos, joint=joint)
        elif selection_mode == SelectionMode.ENUM:
            return _identify_best_policy_enum(env, policy_infos, config, experts)
        else:
            raise ValueError(f"Unknown policy selection mode {selection_mode}")

def _identify_best_policy_rew(env, policies, joint=False):
    # Assume input is (idx, [students], rew sum, [rews])
    n_agents = len(env.agents)
    best_iterates = np.zeros(n_agents, dtype=int)

    for team in env.teams:
        for i in team:
            if joint:
                indexer = [list(team)]
                rew_func = lambda entry: np.sum(entry[3][indexer])
            else:
                indexer = [i]
                rew_func = lambda entry: entry[3][i]

            # Sort policies by current estimated reward of agent i or its team
            policies_by_i_rew = sorted(policies, key=rew_func, reverse=True)
            best_iterates[indexer] = policies_by_i_rew[0][0]

            if joint:
                break

    print("Best student iterates are", best_iterates + 1)
    best_policies = HybridStudentWrapper(n_agents, policies, best_iterates)
    return best_policies

def _identify_best_policy_enum(env, policies, config, experts):
    # Assume input is (idx, [students], rew sum, [rews])
    n_agents = len(env.agents)
    best_iterates = np.zeros(n_agents, dtype=int)

    for team in env.teams:
        iter_range = np.arange(len(policies))
        iter_prod = it.product(iter_range, repeat=len(team))
        policies_plus_experts = policies + [(None, experts)]

        full_indices = np.full(n_agents, len(policies))
        best_reward = -np.inf
        for prod in iter_prod:
            for idx, i in enumerate(team):
                full_indices[i] = prod[idx]

            hybrid_student = HybridStudentWrapper(n_agents, policies_plus_experts, full_indices)
            new_rew, _ = test_policy(env, hybrid_student, config, experts,
                                     rollout_mode=RolloutMode.TEAM)
            new_team_rew = np.sum(new_rew[list(team)])

            if new_team_rew > best_reward:
                best_reward = new_team_rew
                for i in team:
                    best_iterates[i] = full_indices[i]

    print("Best student iterates are", best_iterates + 1)
    best_policies = HybridStudentWrapper(n_agents, policies, best_iterates)
    return best_policies

def _identify_best_policy_ucb(env, policies, config, experts):
    ucb_func = lambda v, _, p, p_tot: v + config.selection_ucb_c * np.sqrt(np.log(p_tot) / p)

    n_policies = len(policies)
    n_teams = len(env.teams)
    n_agents = len(env.agents)
    if config.selection_ucb_budget is None:
        ucb_budget = int(n_policies * config.n_rollouts_test)
    else:
        ucb_budget = max(config.selection_ucb_budget, n_policies)
    values = np.zeros((n_teams, n_policies))
    sqr_values = np.zeros((n_teams, n_policies))
    pulls = np.zeros((n_teams, n_policies))
    pulls_tot = np.zeros(n_teams)
    best_iterates = np.zeros(n_agents, dtype=int)

    for t in range(n_teams):
        team_indexer = list(env.teams[t])

        arm_counter = 0
        while pulls_tot[t] < ucb_budget:
            argmin_pulls = np.argmin(pulls[t])
            min_pulls = pulls[t, argmin_pulls]
            if min_pulls < np.ceil(2 * np.log(ucb_budget)):
                first_arm = argmin_pulls
            else:
                ucb = ucb_func(values[t], sqr_values[t], pulls[t], pulls_tot[t])
                arms = np.argsort(ucb)
                if arms[-1] == first_arm:
                    arm_counter += 1
                    if arm_counter >= config.n_rollouts_test:
                        break
                else:
                    arm_counter = 0
                first_arm, second_arm = arms[-1], arms[-2]

                first_arm_lb = 2 * values[t, first_arm] - ucb[first_arm]
                second_arm_ub = ucb[second_arm]
                if first_arm_lb > second_arm_ub:
                    break

            agg_rew, _ = test_policy(env, policies[first_arm], config, experts, n_rollouts=1,
                                     rollout_mode=RolloutMode.TEAM)
            pulls[t, first_arm] += 1
            pulls_tot[t] += 1

            team_rew = np.sum(agg_rew[team_indexer])
            values[t, first_arm] *= (pulls[t, first_arm] - 1) / pulls[t, first_arm]
            values[t, first_arm] += team_rew / pulls[t, first_arm]
            sqr_values[t, first_arm] += (team_rew ** 2)

        if pulls_tot[t] < ucb_budget:
            print(f"Stopping early after {int(pulls_tot[t])} rollouts for team {t}")

        ucb = ucb_func(values[t], sqr_values[t], pulls[t], pulls_tot[t])
        best_iterates[team_indexer] = np.argmax(ucb)

    print("Best student iterates are", best_iterates + 1)
    policy_infos = list(zip(range(n_policies), policies))
    best_policies = HybridStudentWrapper(n_agents, policy_infos, best_iterates)
    return best_policies

def get_h2h_descriptor(n_agents, student_indices, other_indices, self_name, other_name):
    setup = []

    if student_indices is None:
        student_indices = [i for i in range(n_agents) if i not in other_indices]
    elif other_indices is None:
        other_indices = [i for i in range(n_agents) if i not in student_indices]

    for i in range(n_agents):
        if i in student_indices:
            setup.append(self_name)
        else:
            setup.append(other_name)

    return "_".join(setup)

def head_to_head_eval(students, student_str, student_short,
                      others, other_str, other_short, env, config, logger=None):
    print(f"Evaluating individual {student_str} students against {other_str}")

    n_agents = len(env.agents)
    for i in range(n_agents):
        print(f"Evaluating {student_str} agent {i} against {other_str}")
        student_descriptor = get_h2h_descriptor(n_agents, [i], None,
                                                self_name=student_short, other_name=other_short)

        student_wrapper = H2HAgentWrapper(n_agents, students, others,
                                          student_indices=[i], other_indices=None)
        rew, succ = test_policy(env, student_wrapper, config)
        print(f"[{student_descriptor}] Reward: {render_rews(rew)}")
        logger.add_scalar_by_agent(f"{student_descriptor}_eval_rew", rew)
        if config.env_name == "mpe_simple_adversary":
            logger.add_scalar(f"{student_descriptor}_eval_succ_adversary", succ[0])
            logger.add_scalar(f"{student_descriptor}_eval_succ_agent", succ[1])
            print(f"[{student_descriptor}] Success: (adversary) {succ[0]:.2f}% " +
                  f"(agent) {succ[1]:.2f}%")
        elif config.env_name == "mpe_simple_spread":
            logger.add_scalar(f"{student_descriptor}_eval_succ", succ[0])
            print(f"[{student_descriptor}] Success: {succ[0]:.2f}%")

        print(f"Evaluating {other_str} agent {i} against {student_str}")
        other_descriptor = get_h2h_descriptor(n_agents, None, [i],
                                              self_name=student_short, other_name=other_short)

        other_wrapper = H2HAgentWrapper(n_agents, students, others,
                                        student_indices=None, other_indices=[i])
        rew, succ = test_policy(env, other_wrapper, config)
        print(f"[{other_descriptor}] Reward: {render_rews(rew)}")
        logger.add_scalar_by_agent(f"{other_descriptor}_eval_rew", rew)

        if config.env_name == "mpe_simple_adversary":
            logger.add_scalar(f"{other_descriptor}_eval_succ_adversary", succ[0])
            logger.add_scalar(f"{other_descriptor}_eval_succ_agent", succ[1])
            print(f"[{other_descriptor}] Success: (adversary) " +
                  f"{succ[0]:.2f}% (agent) {succ[1]:.2f}%")
        elif config.env_name == "mpe_simple_spread":
            logger.add_scalar(f"{other_descriptor}_eval_succ", succ[0])
            print(f"[{other_descriptor}] Success: {succ[0]:.2f}%")

    print(f"Evaluating {student_str} teams against {other_str}")

    for t, team in enumerate(env.teams):
        print(f"Evaluating {student_str} agents {list(team)} against {other_str}")
        team_descriptor = get_h2h_descriptor(len(env.teams), [t], None,
                                             self_name=student_short, other_name=other_short)

        student_wrapper = H2HAgentWrapper(n_agents, students, others,
                                          student_indices=team, other_indices=None)
        rew, succ = test_policy(env, student_wrapper, config)
        print(f"[Team {team_descriptor}] Reward: {render_rews(rew)}")
        logger.add_scalar_by_agent(f"team_{team_descriptor}_eval_rew", rew)

        if config.env_name == "mpe_simple_adversary":
            logger.add_scalar(f"team_{team_descriptor}_eval_succ_adversary", succ[0])
            logger.add_scalar(f"team_{team_descriptor}_eval_succ_agent", succ[1])
            print(f"[Team {team_descriptor}] Success: (adversary) {succ[0]:.2f}% " +
                  f"(agent) {succ[1]:.2f}%")
        elif config.env_name == "mpe_simple_spread":
            logger.add_scalar(f"team_{team_descriptor}_eval_succ", succ[0])
            print(f"[Team {team_descriptor}] Success: {succ[0]:.2f}%")

def eval_accuracy(acts_eval, acts_pred, iter, logger=None):
    acc_count = 0
    tot_count = 0
    accs_by_agent = []

    acts_eval = [np.atleast_2d(np.array(act).T).T for act in acts_eval]
    acts_pred = [np.atleast_2d(np.array(act).T).T for act in acts_pred]

    for agent_i, acts_i in enumerate(acts_eval):
        acc_i = np.sum(np.all(acts_i == acts_pred[agent_i], axis=1))
        acc_count += acc_i
        tot_count += acts_i.shape[0]
        accs_by_agent.append(acc_i / acts_i.shape[0])

    ind_acts_acc = acc_count / tot_count
    print(f"Individual accuracy: {ind_acts_acc * 100:.2f}%")
    logger.add_scalar("student_train_ind_acc", ind_acts_acc, global_iter=iter)
    logger.add_scalar_by_agent("student_train_ind_acc", accs_by_agent, global_iter=iter)
    print("By agent:", ", ".join([f"{acc * 100:.2f}%" for acc in accs_by_agent]))

    joint_acts = np.hstack(acts_eval)
    joint_acts_pred = np.hstack(acts_pred)
    joint_acts_acc = np.sum(np.all(joint_acts == joint_acts_pred, axis=1))
    joint_acts_acc /= len(joint_acts)
    print(f"Joint accuracy: {joint_acts_acc * 100:.2f}%")
    logger.add_scalar("student_train_joint_acc", joint_acts_acc, global_iter=iter)
