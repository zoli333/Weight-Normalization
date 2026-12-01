"""
ZCA whitening exactly as the official nn.ZCA (TimSalimans/weight_norm, lasagne/nn.py):
    mean m, sigma = (X-m)^T (X-m) / N,  sigma = U S U^T,   W = U diag(1/sqrt(S + reg)) U^T,   x_white = (x - m) W
fitted on the training set only (reg = 1e-5), then applied to train and test.
Everything is accumulated in float64 (the smallest eigenvalues are of the order of the 1e-5 regulariser,
float32 covariance would be too inaccurate).
"""
import torch


class ZCA:
    def __init__(self, reg=1e-5, chunk=5000):
        self.reg, self.chunk = reg, chunk

    @torch.no_grad()
    def fit(self, x):
        n, d = x.shape[0], x[0].numel()
        mean = torch.zeros(d, dtype=torch.float64, device=x.device)
        for i in range(0, n, self.chunk):
            mean += x[i:i + self.chunk].reshape(-1, d).double().sum(0)
        mean /= n
        cov = torch.zeros(d, d, dtype=torch.float64, device=x.device)
        for i in range(0, n, self.chunk):
            xc = x[i:i + self.chunk].reshape(-1, d).double() - mean
            cov += xc.T @ xc
        cov /= n
        S, U = torch.linalg.eigh(cov)                        # cov is symmetric PSD
        S = S.clamp_min(0)
        self.W = (U / torch.sqrt(S + self.reg)) @ U.T        # U diag(1/sqrt(S+reg)) U^T
        self.mean = mean
        return self

    def save(self, path):
        torch.save({"mean": self.mean.cpu(), "W": self.W.cpu(), "reg": self.reg}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu")
        z = cls(reg=d["reg"])
        z.mean, z.W = d["mean"], d["W"]
        return z

    @torch.no_grad()
    def apply(self, x):
        d = x[0].numel()
        self.mean, self.W = self.mean.to(x.device), self.W.to(x.device)   # a mentett mátrix CPU-ról érkezik
        out = torch.empty_like(x)
        for i in range(0, x.shape[0], self.chunk):
            xc = x[i:i + self.chunk].reshape(-1, d).double() - self.mean
            out[i:i + self.chunk] = (xc @ self.W).reshape(-1, *x.shape[1:]).to(x.dtype)
        return out