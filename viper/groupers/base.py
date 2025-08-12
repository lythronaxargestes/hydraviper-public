from dataclasses import dataclass, field
from typing import Any

class BaseGrouper:
    def __init__(self, experts, env, config):
        self.groups = None
        self.experts = experts
        self.env = env
        self.n_agents = len(experts)
        self.agent_names = [agent.name for agent in env.agents]
        self.config = config

    def _agent_idx(self, agent_name):
        if isinstance(agent_name, str):
            return self.agent_names.index(agent_name)
        elif isinstance(agent_name, int):
            return agent_name
        else:
            raise ValueError

    @property
    def named_groups(self):
        named_groups = []
        for group in self.groups:
            named_groups.append([self.agent_names[a] for a in group])
        return named_groups

    @property
    def teams_map(self):
        if self.groups is None:
            raise ValueError("Call fit() first")

        teams_map = {}
        for group in self.groups:
            for agent in group:
                teams_map[agent] = group
        return teams_map

    def fit(self):
        raise NotImplementedError

@dataclass(order=True)
class PrioritisedItem:
    neg_size: int
    nodelist: Any=field(compare=False)
