import random
import torch
from torch import nn, Tensor
from torch.autograd import Variable
from torch.optim import Adam

from algorithms.utils.maddpg.networks import MLPNetwork
from algorithms.utils.maddpg.misc import hard_update, gumbel_softmax, onehot_from_logits
from algorithms.utils.maddpg.noise import OUNoise

class DDPGAgent:
    def __init__(self, num_in_pol, num_out_pol, num_in_critic, hidden_dim=64,
                 lr=0.01, reg=0., scale=0.3, discrete_action=True):
        self.policy = MLPNetwork(num_in_pol, num_out_pol,
                                 hidden_dim=hidden_dim,
                                 constrain_out=True,
                                 discrete_action=discrete_action)
        self.critic = MLPNetwork(num_in_critic, 1,
                                 hidden_dim=hidden_dim,
                                 constrain_out=False)
        self.target_policy = MLPNetwork(num_in_pol, num_out_pol,
                                        hidden_dim=hidden_dim,
                                        constrain_out=True,
                                        discrete_action=discrete_action)
        self.target_critic = MLPNetwork(num_in_critic, 1,
                                        hidden_dim=hidden_dim,
                                        constrain_out=False)
        hard_update(self.target_policy, self.policy)
        hard_update(self.target_critic, self.critic)
        self.policy_optimizer = Adam(self.policy.parameters(), lr=lr, weight_decay=reg)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=lr, weight_decay=reg)
        if not discrete_action:
            self.exploration = OUNoise(num_out_pol)
            self.exploration.scale = scale
        else:
            self.exploration = scale
        self.discrete_action = discrete_action

    def reset_noise(self):
        if not self.discrete_action:
            self.exploration.reset()

    def scale_noise(self, scale):
        if self.discrete_action:
            self.exploration = scale
        else:
            self.exploration.scale = scale

    def step(self, obs, explore=False, eval=False):
        if eval:
            action = self.policy.eval()(obs)
        else:
            action = self.policy(obs)
        if self.discrete_action:
            if explore:
                if random.uniform(0, 1) < self.exploration:
                    action = torch.nn.functional.one_hot(
                        torch.randint(0, action.shape[1], size=(action.shape[0],),
                        device=action.device),
                        num_classes=action.shape[1]).float()
                else:
                    action = gumbel_softmax(action, hard=True, device=action.device)
            else:
                action = onehot_from_logits(action)
        else:
            if explore:
                action += Variable(Tensor(self.exploration.noise()),
                                   requires_grad=False)
            action = action.clamp(-1, 1)
        return action

    def get_params(self):
        return {"policy": self.policy.state_dict(),
                "critic": self.critic.state_dict(),
                "target_policy": self.target_policy.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "policy_optimizer": self.policy_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict()}

    def load_params(self, params):
        self.policy.load_state_dict(params["policy"])
        self.critic.load_state_dict(params["critic"])
        self.target_policy.load_state_dict(params["target_policy"])
        self.target_critic.load_state_dict(params["target_critic"])
        self.policy_optimizer.load_state_dict(params["policy_optimizer"])
        self.critic_optimizer.load_state_dict(params["critic_optimizer"])
