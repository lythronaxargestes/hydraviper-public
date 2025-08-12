from collections.abc import Iterable
from enum import Enum
from itertools import zip_longest
import numpy as np
from torch import Tensor
from torch.autograd import Variable

class RolloutMode(str, Enum):
    INDEP = "indep"
    TEAM = "team"
    JOINT = "joint"

class SelectionMode(str, Enum):
    AUTO = "auto"
    INDEP = "indep"
    JOINT = "joint"
    ENUM = "enum"
    UCB = "ucb"

def cast(x):
    return Variable(Tensor(x), requires_grad=False)

def detach(x):
    if isinstance(x, Tensor):
        return x.detach().cpu().numpy()
    else:
        return np.array(x)

def dict_to_list(obj):
    if obj is None:
        return obj

    temp_list = ([np.array(o) for o in obj.values()] if isinstance(obj, dict) else
                 [np.array(o) for o in obj])

    if temp_list[0].size == 1:
        temp_list = np.array(temp_list)

    return temp_list

def eps(n_obss):
    return 1e-2 / n_obss

def get_success(infos, env_name, eps=0.1, raw=False):
    if env_name == "mpe_simple_adversary":
        agent0_successes, agent1_successes, agent0_s, agent1_s = [], [], [], []
        both_close, neither_close = [], []
        adversary_both_targets, adversary_wrong_target = [], []

        for ep in infos:
            agent0_ep_successes, agent1_ep_successes = [], []
            adversary_wrong = []
            bc, nc = [], []

            for it in ep:
                adv_distance_to_t0, adv_distance_to_t1, adv_distance_to_target = it["n"][0]
                if adv_distance_to_target < eps:
                    agent0_ep_successes.append(True)
                else:
                    agent0_ep_successes.append(False)

                if adv_distance_to_target != adv_distance_to_t0:
                    other_target = adv_distance_to_t0
                else:
                    other_target = adv_distance_to_t1
                if other_target < eps:
                    adversary_wrong.append(True)
                else:
                    adversary_wrong.append(False)

                agent1_target0, agent1_target1, _ = it["n"][1]
                agent2_target0, agent2_target1, _ = it["n"][2]
                if ((agent1_target0 < eps and agent2_target1 < eps)
                    or (agent1_target1 < eps and agent2_target0 < eps)):
                    agent1_ep_successes.append(True)
                else:
                    agent1_ep_successes.append(False)

                # if both go to same target
                if ((agent1_target0 < eps and agent2_target0 < eps)
                    or (agent1_target1 < eps and agent2_target1 < eps)):
                    bc.append(True)
                else:
                    bc.append(False)
                if ((agent1_target0 >= eps and agent1_target1 >= eps)
                    or (agent2_target0 >= eps and agent2_target1 >= eps)):
                    nc.append(True)
                else:
                    nc.append(False)

            adversary_wrong_target.append(np.sum(adversary_wrong) > 0)
            adversary_both_targets.append((np.sum(adversary_wrong) > 0)
                                           and np.sum(agent0_ep_successes) > 0)
            agent0_successes.append(agent0_ep_successes)
            agent0_s.append(np.sum(agent0_ep_successes) > 0)
            agent1_successes.append(agent1_ep_successes)
            agent1_s.append(np.sum(agent1_ep_successes) > 0)

            both_close.append(np.sum(bc) > 0)
            neither_close.append(np.sum(nc) > 0)

        if raw:
            return np.array([agent0_s, agent1_s])
        else:
            adversary_success = np.mean(agent0_s)
            agent_success = np.mean(agent1_s)
            return np.array([adversary_success, agent_success]) * 100

    elif env_name == "mpe_simple_spread":
        n_agents = len(infos[0][0]["n"])
        landmarks_all = np.zeros(n_agents)
        landmarks_ep = []

        for ep in infos:
            landmarks = np.zeros(n_agents)

            for it in ep:
                for a_i, agent_info in enumerate(it["n"]):
                    landmarks[a_i] += (agent_info[3] > 0)

            landmarks_ep.append(landmarks)

            for a_i in range(n_agents):
                landmarks_all[a_i] += landmarks[a_i]

        if raw:
            return np.array(landmarks_ep, dtype=bool).T
        else:
            agent_success = np.mean(landmarks_all) / (len(ep) * len(infos))
            return np.array([agent_success]) * 100

    else:
        # Success not implemented or defined for others
        return None

def normalise(a):
    len_a = len(a)
    if np.min(a) < 0:
        a -= (np.min(a) - eps(len_a))
    a = np.maximum(a, eps(len_a))
    a /= max(np.sum(a), eps(len_a))
    return a

def transpose_by_agent(arr):
    def _get_lengths(arr):
        return [len(subsub) if isinstance(subsub, Iterable) else 1 for subsub in arr]
    arr_first_lens = _get_lengths(arr[0])
    arr_second_lens = _get_lengths(arr[1])
    if np.array_equal(arr_first_lens, arr_second_lens):
        postprocessor = lambda arr: np.array(arr)
    else:
        postprocessor = lambda arr: arr
    arr_out = [list(postprocessor(sub) for sub in zip_longest(*arr))]
    return arr_out[0]

def render_rews(rews):
    print_rews = ", ".join(["{:.3f}".format(r) for r in rews])
    return f"{np.sum(rews):.3f} (by agent: [{print_rews}])"

def sample_joint_acts(acts, idx, team, act_counts, rng, n_act_samples=None, enum_self=False):
    # Only supports integer or onehot acts
    n_agents = len(act_counts)
    acts = [np.atleast_1d(act) for act in acts]
    act_dims = [1 if np.isscalar(acts[0][i]) else acts[0][i].size for i in range(n_agents)]
    act_eye_mats = [np.arange(act_counts[i]) if act_dim == 1 else np.eye(act_counts[i])
                    for i, act_dim in enumerate(act_dims)]

    opponents = [i for i in range(n_agents) if i != idx and i not in team]
    opponent_acts = []
    if len(opponents) > 0:
        opponent_act_prod = np.prod([act_counts[i] for i in opponents])
        if n_act_samples is not None and opponent_act_prod > n_act_samples:
            opponent_act_idx = rng.integers(0, opponent_act_prod, n_act_samples)
        else:
            opponent_act_idx = np.arange(opponent_act_prod)

        for opponent_act_i in opponent_act_idx:
            opponent_act = []

            idx_for_div = opponent_act_i
            for i in reversed(opponents):
                act_i = int(idx_for_div % act_counts[i])
                idx_for_div //= act_counts[i]

                if act_dims[i] == 1:
                    opponent_act.insert(0, act_i)
                else:
                    opponent_act.insert(0, act_eye_mats[i][act_i])

            opponent_acts.append(opponent_act)

    cloned_acts = [[] for _ in range(act_counts[idx])] if enum_self else [[]]
    for act in acts:
        base_acts = []
        if enum_self:
            for j in range(act_counts[idx]):
                base_act = act.copy()
                if act_dims[idx] == 1:
                    base_act[idx] = j
                else:
                    base_act[idx] = act_eye_mats[idx][j]
                base_acts.append(base_act)
        else:
            base_acts.append(act)

        if len(opponent_acts) > 0:
            for a, base_act in enumerate(base_acts):
                final_acts = []

                for opponent_act in opponent_acts:
                    final_act = base_act.copy()
                    for o_idx, i in enumerate(opponents):
                        final_act[i] = opponent_act[o_idx]
                    final_acts.append(final_act)

                cloned_acts[a].extend(final_acts)
        else:
            for a, base_act in enumerate(base_acts):
                cloned_acts[a].append(base_act)

    return cloned_acts

def tabulate_classes(acts, num_classes):
    acts = np.atleast_1d(acts)

    is_scalar_acts = np.isscalar(acts[0]) or acts[0].size == 1
    if is_scalar_acts:
        acts = (np.atleast_2d(acts.squeeze()).T == np.arange(num_classes))

    num_samples_per_class = np.sum(acts, axis=0)
    return num_samples_per_class, is_scalar_acts
