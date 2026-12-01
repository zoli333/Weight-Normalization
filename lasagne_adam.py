import torch


class LasagneAdam(torch.optim.Optimizer):
    """
    Adam exactly as in the official Lasagne/TF code (nn.adam_updates):
        v_hat = m1 / (1 - beta1^t)        mg_hat = m2 / (1 - beta2^t)
        p    -= lr * v_hat / sqrt(mg_hat + 1e-8)          <- eps INSIDE the sqrt
    (torch.optim.Adam uses  sqrt(mg_hat) + eps  with eps = 1e-8, i.e. an effective eps of ~1e-8
     instead of ~1e-4 for small second moments.)
    lr and betas can be changed per epoch through param_groups, like in train.py.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["t"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["t"] += 1
                t = st["t"]
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                m_hat = st["m"] / (1 - b1 ** t)
                v_hat = st["v"] / (1 - b2 ** t)
                p.addcdiv_(m_hat, (v_hat + group["eps"]).sqrt(), value=-group["lr"])