
"""
CIFAR-10 training with the protocol of Salimans & Kingma (sec. 5.1) / the official Lasagne train.py:
  * Adam, minibatch 100, 200 epochs
  * epochs 0-99 : lr = base_lr, beta1 = 0.9
  * epochs 100+ : beta1 = 0.5, lr decays linearly towards 0   (lr = base_lr * min(2 - epoch/100, 1))
  * data-dependent init from the first 500 images of the shuffled training set
  * inputs scaled to [-1, 1], no data augmentation, ZCA whitening only with --zca (official: reg 1e-5, fit on train)

-- without zca
    python train.py --mode wn_mobn --lr 0.003
    python train.py --mode wn      --lr 0.003
    python train.py --mode bn      --lr 0.003
    python train.py --mode none    --lr 0.0003      # paper: 0.0003 works best for the normal parametrisation
    python train.py --mode wn_mobn --lr 0.003 --zca            # + ZCA whitening like the official script
    python train.py --mode wn_mobn --lr 0.003 --sigma 0.3      # different input-noise std
    python train.py --mode wn_mobn --lr 0.003 --adam lasagne   # Adam with eps inside the sqrt (official)

-- with zca
    python train.py --mode wn_mobn --lr 0.003 --zca
    python train.py --mode wn_mobn --lr 0.003 --sigma 0.3
    python train.py --mode none_fixg --lr 0.0003 --zca
    python train.py --mode wn        --lr 0.003  --zca
    python train.py --mode bn        --lr 0.003  --zca
    python train.py --mode wn_mobn   --lr 0.003  --zca
"""

import argparse, csv, os, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from wn_nin import NINNet
import random
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

def load(args):
    if args.fake:
        g = torch.Generator().manual_seed(0)
        return (torch.randn(2000, 3, 32, 32, generator=g), torch.randint(0, 10, (2000,), generator=g),
                torch.randn(500, 3, 32, 32, generator=g), torch.randint(0, 10, (500,), generator=g))
    import torchvision
    tr = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True)
    te = torchvision.datasets.CIFAR10(args.data_dir, train=False, download=True)
    f = lambda d: ((torch.from_numpy(d.data).permute(0, 3, 1, 2).float() / 255. - 0.5) / 0.5)   # -> [-1, 1]
    return f(tr), torch.tensor(tr.targets), f(te), torch.tensor(te.targets)


@torch.no_grad()
def test_accuracy(model, loader, dev):
    model.eval()                       # no noise / dropout, running means for (mean-only) BN
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
        correct += (model(xb).argmax(1) == yb).sum().item()
        total += len(xb)
    return correct / total


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="wn_mobn", choices=["none", "none_fixg", "wn", "wn_mobn", "bn"])
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--init-batch", type=int, default=500)
    p.add_argument('--eval-every', type=int, default=5, help='evaluate every N epochs (plus epoch 1 and the last)')
    p.add_argument("--w-init", default="normal", choices=["normal", "glorot"],
                   help="initial filter distribution; the official no_norm baseline keeps Lasagne's GlorotUniform")
    p.add_argument("--no-init", action="store_true", help="skip the data-dependent initialisation")
    p.add_argument("--sigma", type=float, default=0.15, help="std of the additive Gaussian input noise (paper: 0.15)")
    p.add_argument("--zca", action="store_true", help="ZCA-whiten the inputs (fit on the training set, reg 1e-5)")
    p.add_argument("--zca-cache", default=None, help="where to save/load the fitted ZCA matrix")
    p.add_argument("--adam", default="torch", choices=["torch", "lasagne"],
                   help="'lasagne': Adam exactly as the official code (eps inside the sqrt)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fake", action="store_true", help="random data, only for a smoke test")
    p.add_argument("--data-dir", default="./data")
    return p.parse_args()

def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trainx, trainy, testx, testy = load(args)

    if args.zca:
        from zca import ZCA
        cache = args.zca_cache or os.path.join(args.data_dir, f"zca_{'fake' if args.fake else 'cifar10'}.pt")
        t_z = time.time()
        if os.path.exists(cache):
            whitener = ZCA.load(cache)
            assert whitener.reg == 1e-5, "a mentett ZCA más regularizációval készült"
            print("ZCA loaded from", cache, flush=True)
        else:
            whitener = ZCA(reg=1e-5).fit(trainx.to(dev))
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            whitener.save(cache)
            print("ZCA fitted and saved to", cache, flush=True)
        trainx, testx = whitener.apply(trainx.to(dev)).cpu(), whitener.apply(testx.to(dev)).cpu()
        print(f"ZCA done in {time.time() - t_z:.0f}s | pixel std after whitening: train {trainx.std().item():.3f}, "
              f"test {testx.std().item():.3f}", flush=True)

    # 2. Dataset és DataLoader creation
    train_ds = TensorDataset(trainx, trainy)
    test_ds = TensorDataset(testx, testy)

    g_train = torch.Generator().manual_seed(args.seed)
    g_init = torch.Generator().manual_seed(args.seed + 12345)

    init_loader = DataLoader(train_ds, batch_size=args.init_batch, shuffle=True, generator=g_init)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g_train,
                              num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=500, shuffle=False, num_workers=2, pin_memory=True,
                              persistent_workers=True)

    model = NINNet(args.mode, noise_sigma=args.sigma, w_init=args.w_init).to(dev)
    if args.adam == "lasagne":
        from lasagne_adam import LasagneAdam
        opt = LasagneAdam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    os.makedirs("runs", exist_ok=True)
    tag = (f"runs/{args.mode}_lr{str(args.lr).replace('.', 'p')}{'_noinit' if args.no_init else ''}"
           f"{'_ladam' if args.adam == 'lasagne' else ''}{'_zca' if args.zca else ''}{'_glorot' if args.w_init == 'glorot' else ''}"
           f"{'' if args.sigma == 0.15 else '_sig' + str(args.sigma).replace('.', 'p')}_s{args.seed}.csv")
    print("results ->", tag, flush=True)
    out = open(tag, "w", newline="")
    w = csv.writer(out)
    w.writerow(["epoch", "time_s", "train_loss", "train_acc", "test_acc"])
    t0 = time.time()
    nb = len(train_loader)

    # Handle Data-dependent initialisation
    if not args.no_init:
        # Take 500 shuffled image for initalisation
        init_xb, _ = next(iter(init_loader))
        model.data_dependent_init(init_xb.to(dev))

    for epoch in range(args.epochs):
        lr = args.lr * min(2. - epoch / 100., 1.)
        for g in opt.param_groups:
            g["lr"] = lr
            g["betas"] = (0.9 if epoch < 100 else 0.5, 0.999)

        model.train()
        loss_sum, correct = 0., 0
        
        # 3. Iterálás a DataLoaderen keresztül
        for xb, yb in train_loader:
            # Csak az aktuális kis batchet küldjük a GPU-ra!
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            
            loss_sum += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()

        if epoch == 0 or (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            tr_acc = correct / (nb * args.batch_size)
            te_acc = test_accuracy(model, test_loader, dev) # Frissített error hívás loaderrel
            print(f"epoch {epoch:3d} | {time.time() - t0:6.0f}s | lr {lr:.5f} | loss {loss_sum / nb:.4f} "
                  f"| train acc {100 * tr_acc:5.2f}% | test acc {100 * te_acc:5.2f}%", flush=True)
            w.writerow([epoch, int(time.time() - t0), f"{loss_sum / nb:.4f}", f"{tr_acc:.4f}", f"{te_acc:.4f}"])
            out.flush()
        else:
            print(f"epoch {epoch:3d} | {time.time() - t0:6.0f}s | lr {lr:.5f} | loss {loss_sum / nb:.4f} ", flush=True)

if __name__ == '__main__':
    main()
