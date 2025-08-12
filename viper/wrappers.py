import numpy as np
import torch

from viper.algorithms.base import BaseStudent
from viper.algorithms.hydraviper import HYDRAVIPERPolicy
from viper.utils import detach

class H2HAgentWrapper:
    def __init__(self, n_agents, students, others, student_indices=None, other_indices=None):
        self.n_agents = n_agents

        self.students = students
        self.experts = others

        if student_indices is None:
            student_indices = [i for i in range(n_agents) if i not in other_indices]
        elif other_indices is None:
            other_indices = [i for i in range(n_agents) if i not in student_indices]

        student_set = set(student_indices)
        other_set = set(other_indices)

        if (student_set | other_set) != set(range(n_agents)):
            print(f"Student indices: {student_indices}")
            print(f"Other indices: {other_indices}")
            raise ValueError(f"Student indices + other indices must equal range({n_agents})")

        if student_indices is not None or other_indices is not None:
            self.student_indices = list(student_indices) if student_indices is not None else []
            self.other_indices = list(other_indices) if other_indices is not None else []

    def predict(self, torch_obs, index=None):
        if isinstance(torch_obs, np.ndarray):
            torch_obs = torch.from_numpy(torch_obs)
        elif isinstance(torch_obs, list) and isinstance(torch_obs[0], np.ndarray):
            torch_obs = [torch.from_numpy(ob) for ob in torch_obs]

        if len(torch_obs) == self.n_agents:
            list_obs = [detach(ob).squeeze() for ob in torch_obs]
            obs_idx = index
        else:
            list_obs = detach(torch_obs).squeeze()
            if np.ndim(list_obs) < 3:
                list_obs = [list_obs]
            obs_idx = 0

        if index is not None:
            if index in self.student_indices:
                return self.students.predict([list_obs[obs_idx]], index=index).squeeze()
            else:
                return self.experts.predict(torch_obs, index=index)
        else:
            if len(self.student_indices) > 0:
                student_acts = self.students.predict(list_obs).squeeze()
            if len(self.other_indices) > 0:
                expert_acts = self.experts.predict(torch_obs).squeeze()

            merged_acts = []
            for i in range(self.n_agents):
                if i in self.student_indices:
                    merged_acts.append(student_acts[i].squeeze())
                elif i in self.other_indices:
                    merged_acts.append(expert_acts[i].squeeze())

            return np.array(merged_acts)

class HybridStudentWrapper(BaseStudent):
    def __init__(self, n_agents, student_sets, student_indices):
        self.n_agents = n_agents
        self.student_sets = [s[1] for s in student_sets]
        self.student_indices = student_indices

        if len(student_indices) != n_agents:
            raise ValueError("Must provide one student index per agent")

    def insert_update(self, student_set, student_indices):
        self.student_sets.append(student_set)
        self.student_indices = student_indices

    @property
    def feature_set(self):
        feature_sets = []
        feature_cache = {}

        for i in range(self.n_agents):
            idx = int(self.student_indices[i])
            if idx is None:
                raise ValueError(f"Student for agent {i} is not fitted")

            if idx not in feature_cache.keys():
                feature_cache[idx] = self.student_sets[idx].feature_set

            feature_sets.append(feature_cache[idx][i])

        return feature_sets

    def predict(self, torch_obs, index=None):
        if isinstance(torch_obs, np.ndarray):
            torch_obs = torch.from_numpy(torch_obs)
        elif isinstance(torch_obs, list) and isinstance(torch_obs[0], np.ndarray):
            torch_obs = [torch.from_numpy(ob) for ob in torch_obs]

        if len(torch_obs) == self.n_agents:
            list_obs = [detach(ob).squeeze() for ob in torch_obs]
        else:
            list_obs = detach(torch_obs).squeeze()
            if np.ndim(list_obs) < 3:
                list_obs = [list_obs]

        merged_acts = []
        agents = [index] if index is not None else range(self.n_agents)
        for agent_idx, i in enumerate(agents):
            set_idx = int(self.student_indices[i])
            if set_idx is None:
                merged_acts.append(None)
                continue

            student = self.student_sets[set_idx]
            if not isinstance(student, BaseStudent):
                act = student.predict(list_obs, index=i)
            else:
                act = student.predict([list_obs[agent_idx]], index=i)
            merged_acts.append(act.squeeze())

        return np.array(merged_acts)

    def visualise(self, path=None, idx=None):
        del idx

        for i in range(self.n_agents):
            student_for_i = self.student_sets[int(self.student_indices[i])]
            student_for_i.visualise(path, idx=[i])

class TransformerPolicy:
    def __init__(self, policy, state_transformer):
        self.policy = policy
        self.state_transformer = state_transformer

    def predict(self, obss):
        return self.policy.predict([np.array(self.state_transformer(obs)) for obs in obss])
