import numpy as np
import os
import torch

from algorithms.utils.mplight.frap import FRAP
from algorithms.utils.mplight.util import batch_states

class MPLight():
    def __init__(self, agent_ids, phase_pairs, valid_acts, device):
        self.n_agents = len(agent_ids)
        self.phase_pairs = phase_pairs
        self.valid_acts = valid_acts
        self.device = device

        n_phase_pairs = len(phase_pairs)

        frap_comp_mask = np.zeros((n_phase_pairs, n_phase_pairs - 1), dtype=int)
        for i in range(n_phase_pairs):
            cnt = 0
            for j in range(n_phase_pairs):
                if i == j:
                    continue
                pair_a = phase_pairs[i]
                pair_b = phase_pairs[j]
                if len(list(set(pair_a + pair_b))) == 3:
                    frap_comp_mask[i][cnt] = 1
                cnt += 1
        frap_comp_mask = torch.from_numpy(np.asarray(frap_comp_mask)).to(device)

        self.frap_config = {"demand_shape": 1}
        self.policy = FRAP(self.frap_config, n_phase_pairs, phase_pairs, frap_comp_mask, device)

    def __getitem__(self, _):
        return self

    def __len__(self):
        return self.n_agents

    @property
    def agents(self):
        return [self for _ in range(self.n_agents)]

    def step(self, obss, index=None, **_):
        batch_xs = batch_states(obss, self.device, lambda x: x)
        batch_av = self.policy(torch.atleast_2d(batch_xs.squeeze()))
        if self.valid_acts is None:
            action = batch_av.greedy_actions.detach().cpu().numpy()
        else:
            batch_qvals = batch_av.params[0].detach().cpu().numpy()
            action = []
            for i in range(len(obss)):
                act_index = i if index is None else index
                batch_item = batch_qvals[i]
                max_val, max_idx = None, None
                for idx in self.valid_acts[act_index]:
                    batch_item_qval = batch_item[idx]
                    if max_val is None:
                        max_val = batch_item_qval
                        max_idx = idx
                    elif batch_item_qval > max_val:
                        max_val = batch_item_qval
                        max_idx = idx
                action.append(self.valid_acts[act_index][max_idx])
            action = np.asarray(action)

        action_enc = torch.atleast_1d(torch.from_numpy(action).squeeze())
        return action_enc

    def predict(self, obss, index=None):
        return self.step(obss, index=index)

    def predict_q_vals(self, obss, acts, index, enum=True):
        if index is not None:
            acts = [act[index] for act in acts]

        batch_xs = torch.Tensor(obss[index]).to(self.device)
        batch_av = self.policy(torch.atleast_2d(batch_xs.squeeze()))

        num_actions = len(self.phase_pairs)
        q_values = batch_av.q_values.view(-1, num_actions).cpu().detach().numpy()

        if enum:
            return q_values
        else:
            return q_values[np.arange(q_values.shape[0]), acts]

    def prep_rollouts_q(self, **_):
        self.policy = self.policy.eval()

    @classmethod
    def load(cls, filepath, env, device="cuda"):
        instance = cls(env.agents, env.phase_pairs, env.valid_acts, device)

        filepath = filepath.replace("model.pt", "")
        model_state_dict = torch.load(os.path.join(filepath, "model.pt"), map_location=device,
                                      weights_only=True)
        instance.policy.load_state_dict(model_state_dict)
        instance.policy = instance.policy.to(device)

        return instance

    @classmethod
    def init(cls, _, env, device="cuda"):
        instance = cls(env.agents, env.phase_pairs, env.valid_acts, device)
        return instance
