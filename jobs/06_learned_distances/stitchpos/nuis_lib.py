"""Dec 17 (T1): DISTCOST_LIB wrapper. The planner hands the hook clean level-2 latents; a head trained on [latent, nuisance] gets, for
EVERY state it sees (plan ends, start, goal), a fresh i.i.d. N(0, sd^2) nuisance draw from a generator seeded once per process
(NUIS_SEED). sd and the nuisance width come from the head's training cache (<cache>.nuis.json). Gradients to the latent part are untouched."""
import importlib.util as _u, json, os, torch, torch.nn as nn
_sp = _u.spec_from_file_location("_distheads_inner", "/scratch/js16012/baselines/distance/heads.py"); _m = _u.module_from_spec(_sp); _sp.loader.exec_module(_m)


class NuisWrap(nn.Module):
    def __init__(self, inner, extra, sd, seed):
        super().__init__(); self.inner, self.extra, self.sd, self.seed, self.gen = inner, extra, sd, seed, None

    def _aug(self, x):
        if self.gen is None or self.gen.device != x.device: self.gen = torch.Generator(device=x.device).manual_seed(self.seed)
        n = torch.randn(*x.shape[:-1], self.extra, device=x.device, generator=self.gen) * self.sd
        return torch.cat([x.float(), n], -1)

    def distance(self, s, g):
        return self.inner.distance(self._aug(s), self._aug(g))


def load_head(path, kind=None, device="cpu"):
    h, ck = _m.load_head(path, kind=kind, device=device); nz = json.load(open(ck["train_cache"] + ".nuis.json")); assert nz["kind"] == "gauss", "only the gauss nuisance is defined at planning time"
    seed = int(os.environ.get("NUIS_SEED", 1000)); print(f"nuisance wrapper: +{nz['extra']} gauss dims sd {nz['sd']:.4f} seed {seed} | head din {ck['din']}", flush=True)
    return NuisWrap(h, int(nz["extra"]), float(nz["sd"]), seed).eval(), ck
