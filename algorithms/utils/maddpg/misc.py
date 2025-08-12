import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np

def soft_update(target, source, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

def hard_update(target, source):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)

def onehot_from_logits(logits, eps=0.0):
    argmax_acs = (logits == logits.max(1, keepdim=True)[0]).float()
    if eps == 0.0:
        return argmax_acs
    rand_acs = Variable(torch.eye(logits.shape[1],device=logits.device)[
        [np.random.default_rng().choice(range(logits.shape[1]), size=logits.shape[0])]],
        requires_grad=False)
    return torch.stack([argmax_acs[i] if r > eps else rand_acs[i] for i, r in
                        enumerate(torch.rand(logits.shape[0]))])

def sample_gumbel(shape, eps=1e-20, tens_type=torch.FloatTensor, device="cuda"):
    U = Variable(tens_type(*shape).uniform_(), requires_grad=False).to(device)
    return -torch.log(-torch.log(U + eps) + eps)

def gumbel_softmax_sample(logits, temperature, device="cuda"):
    y = logits + sample_gumbel(logits.shape, tens_type=type(logits.data), device=device)
    return F.softmax(y / temperature, dim=1)

def gumbel_softmax(logits, temperature=1.0, hard=False, device="cuda"):
    y = gumbel_softmax_sample(logits, temperature, device=device)
    if hard:
        y_hard = onehot_from_logits(y)
        y = (y_hard - y).detach() + y
    return y
