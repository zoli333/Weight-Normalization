"""
Weight Normalization (Salimans & Kingma, 2016, arXiv:1602.07868) -- PyTorch.

Reference points used while writing this:
  * paper: eq. (2) reparametrisation, sec. 3 data-dependent init (eq. 5-6),
    sec. 4 mean-only batch norm (eq. 7), appendix A architecture (Table 1)
  * official Lasagne code (TimSalimans/weight_norm, lasagne/nn.py + train.py)
  * OpenAI Keras / TensorFlow versions (openai/weightnorm), PyTorch's torch.nn.utils.weight_norm

ZCA whitening is intentionally NOT included.

Normalization modes ("mode" argument):
  'none'      normal parameterisation (w trained directly, init: w = v/||v||/sigma)
  'none_fixg' normal parameterisation as in the official Lasagne code (InitLayer):
              w = g * v with g a FIXED per-filter multiplier set by the data-dependent init,
              and v (~N(0, 0.05), not normalised) is what Adam trains
  'wn'      weight normalization
  'wn_mobn' weight normalization + mean-only batch norm   (paper's best: 7.31 % error)
  'bn'      full batch norm

w_init (NINNet argument): 'normal' = N(0, 0.05) (default; what the official wn / mean-only BN / BN layers use),
  'glorot' = Lasagne's default GlorotUniform, which the official 'no_norm' baseline keeps -> use with 'none_fixg'.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
#  Weight-normalised convolution                                              #
# --------------------------------------------------------------------------- #
class WNConv2d(nn.Module):
    """
    Conv2d with  w_o = g_o * v_o / ||v_o||   (eq. 2), one (g, v) pair per output filter.
    A 1x1 kernel gives exactly a "network-in-network" layer (and, applied to a
    (N, C, 1, 1) tensor, a fully connected layer).

    weight_norm=False  ->  plain conv, the filter tensor `v` is used (and trained) as w.
    """

    def __init__(self, in_ch, out_ch, kernel_size, padding=0, bias=True, weight_norm=True, fixed_g=False,
                 w_init="normal"):
        super().__init__()
        self.padding = padding
        self.weight_norm = weight_norm
        self.fixed_g = fixed_g
        # sec. 3: v ~ N(0, 0.05)   (official wn / mean-only BN / BN layers re-sample W like this)
        shape = (out_ch, in_ch, kernel_size, kernel_size)
        if w_init == "glorot":
            # Lasagne's default W init (GlorotUniform), which the official 'no_norm' InitLayer keeps:
            # U(-a, a),  a = sqrt(6 / ((in + out) * k * k))  ==  torch xavier_uniform_ for a conv weight
            v = torch.empty(shape)
            nn.init.xavier_uniform_(v)
        else:
            v = torch.randn(shape) * 0.05
        self.v = nn.Parameter(v)
        if weight_norm:
            # Lasagne reference: g = 1 before data-dependent init
            self.g = nn.Parameter(torch.ones(out_ch))
        elif fixed_g:
            self.register_buffer("g", torch.ones(out_ch))    # Lasagne InitLayer: g trainable=False
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None

    def weight(self):
        if not self.weight_norm:
            return self.v * self.g.view(-1, 1, 1, 1) if self.fixed_g else self.v
        norm = self.v.flatten(1).norm(dim=1)                 # ||v|| per output filter
        return self.v * (self.g / norm).view(-1, 1, 1, 1)

    def forward(self, x):
        return F.conv2d(x, self.weight(), self.bias, padding=self.padding)

    @torch.no_grad()
    def data_init(self, x):
        """
        Sec. 3, eq. (5)-(6).  With g=1, b=0 the pre-activation is t = v.x/||v||.
        Set g = 1/sigma[t], b = -mu[t]/sigma[t] using one minibatch, so the
        pre-activations are zero-mean / unit-variance on that batch.
        (If the layer has no bias because mean-only BN follows, only g is set --
        like in the reference code.)  Returns the normalised pre-activation,
        which is the input for the next layer's init.
        """
        if self.fixed_g:                                     # g = 1  ->  w = v (no division by ||v||)
            v_unit = self.v
        else:
            v_unit = self.v / self.v.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        t = F.conv2d(x, v_unit, None, padding=self.padding)
        mu = t.mean(dim=(0, 2, 3))
        var = t.var(dim=(0, 2, 3), unbiased=False)
        scale = (var + 1e-10).rsqrt()                        # 1 / sigma[t]  (eps like Keras/TF code)
        if self.weight_norm or self.fixed_g:
            self.g.copy_(scale)                              # fixed_g: v stays, only the multiplier is set
        else:                                                # same starting point, but trained as w
            self.v.copy_(v_unit * scale.view(-1, 1, 1, 1))
        if self.bias is not None:
            self.bias.copy_(-mu * scale)
        return (t - mu.view(1, -1, 1, 1)) * scale.view(1, -1, 1, 1)


# --------------------------------------------------------------------------- #
#  Mean-only batch normalisation  (sec. 4, eq. 7)                             #
# --------------------------------------------------------------------------- #
class MeanOnlyBN2d(nn.Module):
    """t~ = t - mu[t] + b.  Running mean (momentum 0.9, as in the reference code) is used at test time.
    The centering of the backpropagated gradient (eq. 8) is done by autograd."""

    def __init__(self, num_features, momentum=0.1):
        super().__init__()
        self.momentum = momentum
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))

    def forward(self, t):
        if self.training:
            mu = t.mean(dim=(0, 2, 3))
            with torch.no_grad():                            # no autograd history in the buffer
                self.running_mean.lerp_(mu, self.momentum)   # 0.9*old + 0.1*new
        else:
            mu = self.running_mean
        return t - mu.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


# --------------------------------------------------------------------------- #
#  conv -> (norm) -> leaky ReLU block                                         #
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding, mode, act=True, w_init="normal"):
        super().__init__()
        assert mode in ("none", "none_fixg", "wn", "wn_mobn", "bn")
        self.mode = mode
        mobn, bn = mode == "wn_mobn", mode == "bn"
        # the bias lives in the norm layer (mean-only BN / BN) when there is one
        self.conv = WNConv2d(in_ch, out_ch, kernel_size, padding,
                             bias=not (mobn or bn), weight_norm=mode in ("wn", "wn_mobn"),
                             fixed_g=mode == "none_fixg", w_init=w_init)
        if mobn:
            self.norm = MeanOnlyBN2d(out_ch)
        elif bn:
            self.norm = nn.BatchNorm2d(out_ch, eps=1e-6, momentum=0.1)   # Lasagne code: sqrt(1e-6 + var)
        else:
            self.norm = nn.Identity()
        self.act = nn.LeakyReLU(0.1) if act else nn.Identity()           # lrelu a=0.1 as in the reference

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

    @torch.no_grad()
    def data_init(self, x):
        if self.mode == "bn":                                # BN normalises by itself, nothing to init
            return self(x)
        # mean-only BN: its bias stays 0, only g is set (the bias of `conv` is None here)
        return self.act(self.norm(self.conv.data_init(x)))


class GaussianNoise(nn.Module):
    """Additive N(0, sigma^2) noise, training only (same as Lasagne's GaussianNoiseLayer)."""

    def __init__(self, sigma=0.15):
        super().__init__()
        self.sigma = sigma

    def forward(self, x):
        return x + self.sigma * torch.randn_like(x) if self.training else x

class GlobalAvgPool2d(nn.Module):
    """Global average pooling, (N, C, H, W) -> (N, C, 1, 1)  (the last 1x1 conv needs 4D input).

    Same result as nn.AdaptiveAvgPool2d(1), but its backward pass is deterministic on CUDA
    (AdaptiveAvgPool2d's backward is not), which makes torch.use_deterministic_algorithms(True) usable.
    """
    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=True)

# --------------------------------------------------------------------------- #
#  The CIFAR-10 network of Table 1 (appendix A)                               #
# --------------------------------------------------------------------------- #
class NINNet(nn.Module):
    def __init__(self, mode="wn_mobn", noise_sigma=0.15, p_drop=0.5, num_classes=10, w_init="normal"):
        super().__init__()
        B = lambda i, o, k, p, act=True: Block(i, o, k, p, mode, act, w_init)
        self.layers = nn.Sequential(
            GaussianNoise(noise_sigma),
            B(3, 96, 3, 1), B(96, 96, 3, 1), B(96, 96, 3, 1),
            nn.MaxPool2d(2, 2), nn.Dropout(p_drop),
            B(96, 192, 3, 1), B(192, 192, 3, 1), B(192, 192, 3, 1),
            nn.MaxPool2d(2, 2), nn.Dropout(p_drop),
            B(192, 192, 3, 0),                       # 8x8 -> 6x6
            B(192, 192, 1, 0), B(192, 192, 1, 0),    # the two NIN (1x1) layers
            GlobalAvgPool2d(),                 # global average pool
            B(192, num_classes, 1, 0, act=False),    # "softmax output" layer (logits), 1x1 conv == dense
            nn.Flatten(),
        )

    def forward(self, x):
        return self.layers(x)

    @torch.no_grad()
    def data_dependent_init(self, x):
        """Sec. 3: one forward pass over a single minibatch (the paper's code uses 500 images).
        Done in train mode, i.e. noise and dropout are active during this pass, like in
        the reference code (get_output(..., init=True) without deterministic=True)."""
        was_training = self.training
        self.train()
        for m in self.layers:
            x = m.data_init(x) if isinstance(m, Block) else m(x)
        self.train(was_training)