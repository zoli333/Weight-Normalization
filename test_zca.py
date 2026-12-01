import torch
from zca import ZCA
torch.manual_seed(0)
# korrelált "képek": simított zaj, 3x8x8 -> d=192, N elég nagy a kovarianciához
raw = torch.randn(20000, 3, 8, 8)
x = (raw + raw.roll(1, 2) + raw.roll(1, 3) + 0.5 * raw[:, [1, 2, 0]]) / 2 + 0.3
x = x.clamp(-3, 3) / 3
z = ZCA(reg=1e-5).fit(x)
xw = z.apply(x)
d = xw[0].numel(); f = xw.reshape(-1, d).double(); c = f.T @ f / f.shape[0]
print("shape", tuple(xw.shape), "| dtype", xw.dtype)
print("átlag |mean|max      :", f.mean(0).abs().max().item())
print("kovariancia - I max  :", (c - torch.eye(d, dtype=torch.float64)).abs().max().item())
print("pixel std előtte/után:", round(x.std().item(), 3), "/", round(xw.std().item(), 3))
# a teszt-halmazra ugyanaz a transzformáció (nem újra illesztve)
xt = z.apply(x[:100]); print("apply determinisztikus:", torch.allclose(xt, xw[:100]))

# mentés / betöltés: ugyanazt a transzformációt adja, és a mentett fájl mérete
import os, tempfile
p = os.path.join(tempfile.gettempdir(), "zca_test.pt"); z.save(p)
z2 = ZCA.load(p)
print("save/load azonos kimenet:", torch.equal(z2.apply(x[:200]), z.apply(x[:200])), "| reg:", z2.reg, "| fájl:", round(os.path.getsize(p) / 1e3), "kB (d=192)")
print("3072 dimenziónál a fájl ~", round((3072 * 3072 + 3072) * 8 / 1e6), "MB")