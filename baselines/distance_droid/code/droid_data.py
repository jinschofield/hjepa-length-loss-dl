"""Dec 13 (distance_droid): DROID level-1 latent caches as input representations of increasing dimension.

A cache is the l3_cache.py --level 1 format: {eps, T2, offsets, emb (N, 384) fp16, act}. One state per level-1 step (5 fps), so the
time unit here is ONE level-1 step (K = 1), not the 2-step macro-step of the AntMaze heads.

Representations (all built from the same cache; every fitted transform is fitted on the TRAINING split and applied unchanged to val):
  pca16, pca64 : the top-16 / top-64 principal-component coordinates of the 384-d latent (train PCA).
  full         : the 384-d latent as is.
  hist4        : [z_t, z_t-1, z_t-2, z_t-3] (1536-d), clamped at the episode start (repeats the first frame).
  nuis1536     : [standardised z_t (384), 1152 nuisance channels] rotated by a fixed random orthogonal 1536 x 1536 matrix.
                 Nuisance channel i = sqrt(2) sin(w_i t + phi_{e,i}), period 2 pi / w_i ~ U[2, 20] steps (fixed), phase phi per episode
                 (seeded; val phases drawn from a different seed). Unit variance, stationary, carries no time-to-goal signal beyond ~20 steps.
  l2           : level-2 window-1 latents h_t = level-2 encoder(z_t) of the authors' 2-level DROID model (separate cache, see build_l2.py).
FeatView makes data.z[idx] return the representation, so the samplers in train_heads.py work unchanged."""
import math, os
import numpy as np, torch

REPS = ("pca16", "pca64", "full", "hist4", "nuis1536", "l2")


class Transform:
    """Fitted on the train cache only (seeded 200k-state sample)."""

    def __init__(self, rep, z_train, seed=0):
        self.rep = rep; D = z_train.shape[1]
        idx = torch.randperm(z_train.shape[0], generator=torch.Generator().manual_seed(seed))[:200000]
        zs = z_train[idx.to(z_train.device)].float().cpu(); self.mu = zs.mean(0); self.sd = zs.std(0) + 1e-6
        if rep.startswith("pca"):
            k = int(rep[3:]); U, S, V = torch.linalg.svd(zs - self.mu, full_matrices=False); self.W = V[:k].T.contiguous()   # (D, k)
            self.var_share = float((S[:k] ** 2).sum() / (S ** 2).sum()); self.dout = k
        elif rep == "nuis1536":
            g = torch.Generator().manual_seed(1000 + seed); m = 1536 - D
            self.omega = 2 * math.pi / (2 + 18 * torch.rand(m, generator=g))
            self.Q = torch.linalg.qr(torch.randn(1536, 1536, generator=g))[0].contiguous(); self.m = m; self.dout = 1536
        elif rep == "hist4":
            self.dout = 4 * D
        else:
            self.dout = D

    def to(self, dev):
        for k in ("mu", "sd", "W", "omega", "Q"):
            if hasattr(self, k): setattr(self, k, getattr(self, k).to(dev))
        return self


class FeatView:
    """data.z[gidx] -> (B, dout) float32 features of the representation at global state indices gidx."""

    def __init__(self, data, tf, phase_seed):
        self.d, self.tf = data, tf
        if tf.rep == "nuis1536":
            self.phi = 2 * math.pi * torch.rand(data.n_all_eps, tf.m, generator=torch.Generator().manual_seed(phase_seed)).to(data.device)

    @property
    def shape(self):
        return (self.d.N, self.tf.dout)

    def __getitem__(self, g):
        d, tf = self.d, self.tf; z = d.zraw
        if tf.rep.startswith("pca"):
            return (z[g].float() - tf.mu) @ tf.W
        if tf.rep == "hist4":
            t = d.t_of[g]; return torch.cat([z[g - torch.clamp(t, max=j)].float() for j in range(4)], -1)
        if tf.rep == "nuis1536":
            x = (z[g].float() - tf.mu) / tf.sd; n = math.sqrt(2) * torch.sin(d.t_of[g].float()[:, None] * tf.omega + self.phi[d.e_of[g]])
            return torch.cat([x, n], -1) @ tf.Q
        return z[g].float()


class RepData:
    """Same interface as train_heads.Data (starts, future, at, rand_idx, T, off, K, w, N, n_eps, D) on a DROID level-1 cache."""

    def __init__(self, path, device, rep, tf=None, K=1, phase_seed=0, max_episodes=0, min_T=4):
        d = torch.load(path, map_location="cpu", weights_only=False)
        z = d["emb"] if "emb" in d else d["z"]; Tall = np.asarray(d["T2"] if "T2" in d else d["T"]); offs = np.asarray(d["offsets"])
        if max_episodes:
            Tall = Tall[:max_episodes]; z = z[: int(offs[max_episodes])]; offs = offs[: max_episodes + 1]
        self.device, self.K = device, K; self.zraw = z.to(device); self.N = int(self.zraw.shape[0]); self.n_all_eps = len(Tall)
        T = torch.as_tensor(Tall, dtype=torch.long); off = torch.as_tensor(offs[:-1], dtype=torch.long)
        self.e_of = torch.repeat_interleave(torch.arange(len(Tall)), T).to(device)
        self.t_of = (torch.arange(self.N) - torch.repeat_interleave(off, T)).to(device)
        ok = T >= max(K + 1, min_T); self.eps_ok = torch.nonzero(ok).flatten()
        self.T, self.off = T[ok].to(device), off[ok].to(device); self.w = (self.T - K).float(); self.n_eps = int(ok.sum())
        self.enc_hash = d.get("enc_hash", os.path.basename(path).split("_l1_")[0])
        self.tf = (tf or Transform(rep, self.zraw)).to(device); self.z = FeatView(self, self.tf, phase_seed); self.D = self.tf.dout

    def starts(self, B, gen):
        e = torch.multinomial(self.w, B, replacement=True, generator=gen)
        t = (torch.rand(B, device=self.device, generator=gen) * (self.T[e] - self.K).float()).long()
        return e, t

    def future(self, e, t, gamma, gen):
        u = torch.rand(t.shape, device=self.device, generator=gen).clamp(1e-12, 1 - 1e-7)
        n = torch.ceil(torch.log1p(-u) / math.log(gamma)).long().clamp(min=1)
        n = torch.minimum(n, (self.T[e] - 1 - t) // self.K)
        return t + self.K * n

    def at(self, e, t):
        return self.z[self.off[e] + t]

    def rand_idx(self, B, gen):
        return torch.randint(0, self.N, (B,), device=self.device, generator=gen)
