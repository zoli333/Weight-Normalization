import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm as official_wn
from wn_nin import WNConv2d, MeanOnlyBN2d, Block, NINNet

torch.manual_seed(0)

# 1) forward + backward identical to the official PyTorch weight_norm (dim=0)
ours = WNConv2d(5, 7, 3, padding=1, bias=True)
ref = official_wn(nn.Conv2d(5, 7, 3, padding=1), name="weight", dim=0)
with torch.no_grad():
    ref.parametrizations.weight.original0.copy_(torch.rand(7, 1, 1, 1) + 0.5)   # g
    ref.parametrizations.weight.original1.copy_(torch.randn(7, 5, 3, 3))       # v
    ref.bias.copy_(torch.randn(7))
    ours.g.copy_(ref.parametrizations.weight.original0.view(-1))
    ours.v.copy_(ref.parametrizations.weight.original1)
    ours.bias.copy_(ref.bias)
x = torch.randn(4, 5, 8, 8)
yo, yr = ours(x), ref(x)
print("1) forward  max|diff| :", (yo - yr).abs().max().item())
yo.pow(2).sum().backward(); yr.pow(2).sum().backward()
print("   grad g   rel.diff  :", ((ours.g.grad - ref.parametrizations.weight.original0.grad.view(-1)).abs().max() / ours.g.grad.abs().max()).item())
print("   grad v   rel.diff  :", ((ours.v.grad - ref.parametrizations.weight.original1.grad).abs().max() / ours.v.grad.abs().max()).item())

# 2) autograd gradient == closed-form eq. (3) of the paper
layer = WNConv2d(3, 4, 3, padding=1, bias=False)
layer.g.data = torch.rand(4) + 0.5
x = torch.randn(2, 3, 6, 6)
w = layer.weight(); w.retain_grad()
F.conv2d(x, w, None, padding=1).pow(2).sum().backward()
gw = w.grad.flatten(1); v = layer.v.flatten(1); g = layer.g.view(-1, 1)
vn = v.norm(dim=1, keepdim=True)
grad_g = (gw * v).sum(1, keepdim=True) / vn                      # eq. (3), first part
grad_v = g / vn * gw - g * grad_g / vn ** 2 * v                  # eq. (3), second part
print("2) eq.(3) grad g    :", (grad_g.view(-1) - layer.g.grad).abs().max().item())
print("   eq.(3) grad v    :", (grad_v - layer.v.grad.flatten(1)).abs().max().item())
print("   ||w|| == g       :", torch.allclose(layer.weight().flatten(1).norm(dim=1), layer.g, atol=1e-6))

# 3) data-dependent init: after init every pre-activation has mean 0 / var 1 on the init batch
#    (noise + dropout off so the same batch can be pushed through again; train mode = batch statistics)
for mode in ["wn", "wn_mobn", "none", "none_fixg"]:
    torch.manual_seed(1)
    net = NINNet(mode, noise_sigma=0.0, p_drop=0.0)
    xb = torch.randn(500, 3, 32, 32)
    net.data_dependent_init(xb)
    acts = []
    hooks = [m.norm.register_forward_hook(lambda mod, i, o: acts.append(o.detach()))
             for m in net.layers if isinstance(m, Block)]
    net.train(); net(xb)
    mean_err = max(a.mean((0, 2, 3)).abs().max().item() for a in acts)
    var_err = max((a.var((0, 2, 3), unbiased=False) - 1).abs().max().item() for a in acts)
    print(f"3) [{mode:7s}] layers {len(acts)}  max|mean|: {mean_err:.2e}   max|var-1|: {var_err:.2e}")
    for h in hooks: h.remove()

# 4) shapes, parameter counts, a few train steps
for mode in ["none", "none_fixg", "wn", "wn_mobn", "bn"]:
    net = NINNet(mode)
    out = net(torch.randn(8, 3, 32, 32))
    n = sum(p.numel() for p in net.parameters())
    print(f"4) [{mode:7s}] out {tuple(out.shape)}  params {n:,}")

# 5) mean-only BN: train/eval consistency of the running mean
bn = MeanOnlyBN2d(3)
for _ in range(200):
    bn(torch.randn(64, 3, 4, 4) + torch.tensor([1., 2., 3.]).view(1, 3, 1, 1))
print("5) running mean ->", bn.running_mean.tolist(), "(expect ~[1,2,3]);  requires_grad:", bn.running_mean.requires_grad)
