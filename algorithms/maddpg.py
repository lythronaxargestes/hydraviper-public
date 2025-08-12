from gymnasium.spaces import Box
import numpy as np
import os
import torch

from algorithms.utils.maddpg.agents import DDPGAgent
from algorithms.utils.maddpg.misc import gumbel_softmax, onehot_from_logits, soft_update
from viper.utils import detach

MSELoss = torch.nn.MSELoss()

class MADDPG:
    def __init__(self, agent_init_params, alg_types,
                 gamma=0.95, tau=0.01, lr=0.01, reg=0., hidden_dim=64,
                 discrete_action=False, device="cuda"):
        self.n_agents = len(alg_types)
        self.alg_types = alg_types
        self.agents = [DDPGAgent(lr=lr, discrete_action=discrete_action,
                                 reg=reg, hidden_dim=hidden_dim, **params)
                       for params in agent_init_params]
        self.agent_init_params = agent_init_params
        self.gamma = gamma
        self.tau = tau
        self.lr = lr
        self.reg = reg
        self.discrete_action = discrete_action
        self.pol_dev = device
        self.critic_dev = device
        self.trgt_pol_dev = device
        self.trgt_critic_dev = device
        self.niter = 0

    def __getitem__(self, i):
        return self.agents[i]

    def __len__(self):
        return self.n_agents

    @property
    def policies(self):
        return [a.policy for a in self.agents]

    @property
    def target_policies(self):
        return [a.target_policy for a in self.agents]

    def scale_noise(self, scale):
        for a in self.agents:
            a.scale_noise(scale)

    def reset_noise(self):
        for a in self.agents:
            a.reset_noise()

    def step(self, obss, index=None, explore=False):
        if isinstance(obss, np.ndarray):
            obss = torch.from_numpy(obss).float()
        elif isinstance(obss, list) and isinstance(obss[0], np.ndarray):
            obss = [torch.from_numpy(obs).float() for obs in obss]
            if index is not None:
                obss = obss[index]
        if index is not None:
            return self.agents[index].step(torch.atleast_2d(obss), explore=explore)
        else:
            return np.array([detach(a.step(torch.atleast_2d(obs), explore=explore))
                             for a, obs in zip(self.agents, obss)])

    def predict(self, obss, index=None):
        return self.step(obss, index=index, explore=False)

    def predict_q_vals(self, obss, acts, index, enum=True):
        num_actions_all = [a["num_out_pol"] for a in self.agent_init_params]
        num_actions = num_actions_all[index]

        cat_acts = []
        if isinstance(acts, np.ndarray) and acts.shape[-1] == np.sum(num_actions_all):
            num_actions_cs = np.insert(np.cumsum(num_actions_all), 0, 0)
            for i in range(len(num_actions_cs) - 1):
                cat_act = acts[..., num_actions_cs[i]:num_actions_cs[i+1]]
                cat_acts.append(cat_act)
        else:
            cat_acts = acts
        cat_acts = np.array(cat_acts)

        q_vals = []
        eye_mat = np.eye(num_actions)
        for cur_action in range(num_actions):
            if enum:
                cat_acts[index, ...] = eye_mat[cur_action]
            inputs = np.hstack((*obss, *cat_acts)).astype(float)

            torch_inputs = torch.from_numpy(inputs).float()
            torch_q_vals = self.agents[index].critic.eval()(torch_inputs)
            q_vals.append(torch_q_vals)

            if not enum:
                break

        if enum:
            return torch.hstack(q_vals).detach().numpy()
        else:
            return torch.cat(q_vals).detach().numpy()

    def prep_training_q(self, device="cuda"):
        for a in self.agents:
            a.policy.train()
            a.critic.train()
            a.target_policy.train()
            a.target_critic.train()
        self._prep(device)

    def prep_rollouts_q(self, device="cuda"):
        for a in self.agents:
            a.policy.eval()
            a.critic.eval()
            a.target_policy.eval()
            a.target_critic.eval()
        self._prep(device)

    def _prep(self, device="cuda"):
        if device == "cuda":
            fn = lambda x: x.cuda()
        else:
            fn = lambda x: x.cpu()
        if not self.pol_dev == device:
            for a in self.agents:
                a.policy = fn(a.policy)
            self.pol_dev = device
        if not self.critic_dev == device:
            for a in self.agents:
                a.critic = fn(a.critic)
            self.critic_dev = device
        if not self.trgt_pol_dev == device:
            for a in self.agents:
                a.target_policy = fn(a.target_policy)
            self.trgt_pol_dev = device
        if not self.trgt_critic_dev == device:
            for a in self.agents:
                a.target_critic = fn(a.target_critic)
            self.trgt_critic_dev = device

    def train(self, buffer, ep, batch_size, update_eps, update_eps_target):
        sample = buffer.sample(batch_size)
        if ep % update_eps == 0:
            for a_i in range(self.n_agents):
                self.update(sample, a_i)
        if ep % update_eps_target == 0:
            self.update_all_targets()

    def update(self, sample, agent_i):
        obs, acs, rews, next_obs, dones = sample
        rews = torch.from_numpy(np.array(rews))
        curr_agent = self.agents[agent_i]

        curr_agent.critic_optimizer.zero_grad()
        if self.discrete_action:
            all_trgt_acs = [onehot_from_logits(pi(nobs)) for pi, nobs in
                            zip(self.target_policies, next_obs)]
        else:
            all_trgt_acs = [pi(nobs) for pi, nobs in zip(self.target_policies,
                                                            next_obs)]
        trgt_vf_in = torch.cat((*next_obs, *all_trgt_acs), dim=1)
        target_value = (rews[agent_i].view(-1, 1) + self.gamma *
                        curr_agent.target_critic(trgt_vf_in) *
                        (1 - dones[agent_i].view(-1, 1)))

        vf_in = torch.cat((*obs, *acs), dim=1)
        actual_value = curr_agent.critic(vf_in)
        vf_loss = MSELoss(actual_value, target_value.detach())
        vf_loss.backward()
        torch.nn.utils.clip_grad_norm_(curr_agent.critic.parameters(), 0.5)
        curr_agent.critic_optimizer.step()

        curr_agent.policy_optimizer.zero_grad()

        if self.discrete_action:
            curr_pol_out = curr_agent.policy(obs[agent_i])
            curr_pol_vf_in = gumbel_softmax(curr_pol_out, hard=True)
        else:
            curr_pol_out = curr_agent.policy(obs[agent_i])
            curr_pol_vf_in = curr_pol_out

        all_pol_acs = []
        for i, pi, ob in zip(range(self.n_agents), self.policies, obs):
            if i == agent_i:
                all_pol_acs.append(curr_pol_vf_in)
            elif self.discrete_action:
                all_pol_acs.append(onehot_from_logits(pi(ob)))
            else:
                all_pol_acs.append(pi(ob))
        vf_in = torch.cat((*obs, *all_pol_acs), dim=1)

        pol_loss = -curr_agent.critic(vf_in).mean()
        pol_loss += (curr_pol_out**2).mean() * 1e-3
        pol_loss.backward()

        torch.nn.utils.clip_grad_norm_(curr_agent.policy.parameters(), 0.5)
        curr_agent.policy_optimizer.step()

    def update_all_targets(self):
        for a in self.agents:
            soft_update(a.target_critic, a.critic, self.tau)
            soft_update(a.target_policy, a.policy, self.tau)
        self.niter += 1

    def save(self, filepath, device="cuda"):
        filepath = os.path.join(filepath, "model.pt")
        self.prep_training_q(device=device)
        save_dict = {"init_dict": self.init_dict,
                     "agent_params": [a.get_params() for a in self.agents]}
        torch.save(save_dict, filepath)

    @classmethod
    def load(cls, filepath, env, device="cuda", **__):
        del env
        filepath = os.path.join(filepath, "model.pt")
        save_dict = torch.load(filepath, map_location=device)
        instance = cls(**save_dict["init_dict"])
        instance.init_dict = save_dict["init_dict"]
        for a, params in zip(instance.agents, save_dict["agent_params"]):
            a.load_params(params)
        return instance

    @classmethod
    def init(cls, config, env):
        agent_init_params = []
        alg_types = ["MADDPG" for _ in env.agents]
        for acsp, obsp, algtype in zip(env.action_space, env.observation_space,
                                       alg_types):
            num_in_pol = obsp.shape[0]
            if isinstance(acsp, Box):
                discrete_action = False
                get_shape = lambda x: x.shape[0]
            else:
                discrete_action = True
                get_shape = lambda x: x.n
            num_out_pol = get_shape(acsp)
            if algtype == "MADDPG":
                num_in_critic = 0
                for oobsp in env.observation_space:
                    num_in_critic += oobsp.shape[0]
                for oacsp in env.action_space:
                    num_in_critic += get_shape(oacsp)
            else:
                num_in_critic = obsp.shape[0] + get_shape(acsp)
            agent_init_params.append({"num_in_pol": num_in_pol,
                                      "num_out_pol": num_out_pol,
                                      "num_in_critic": num_in_critic})
        init_dict = {"gamma": config.gamma, "tau": config.tau, "lr": config.lr,
                     "reg": config.weight_reg, "hidden_dim": config.hidden_size,
                     "alg_types": alg_types,
                     "agent_init_params": agent_init_params,
                     "discrete_action": discrete_action,
                     "device": config.device}
        instance = cls(**init_dict)
        instance.init_dict = init_dict
        return instance
