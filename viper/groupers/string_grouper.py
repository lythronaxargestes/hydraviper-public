import ast
from collections.abc import Iterable

from viper.groupers.base import BaseGrouper

class StringGrouper(BaseGrouper):
    def __init__(self, experts, env, config):
        super().__init__(experts, env, config)
        self.group_str = config.group_str

    def fit(self):
        group_str = ast.literal_eval(self.group_str)
        if isinstance(group_str, Iterable):
            self.groups = []
            for subgroup_str in group_str:
                if isinstance(subgroup_str, Iterable):
                    subgroup = [self._agent_idx(agent) for agent in subgroup_str]
                    self.groups.append(subgroup)
                else:
                    self.groups.append([subgroup])
        else:
            self.groups = [[self._agent_idx(group_str)]]
