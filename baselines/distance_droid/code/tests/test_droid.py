"""Dec 13 (distance_droid): CPU unit tests for the DROID representations, the T2G head and sampler, and the evaluation. Run in a CPU job."""
import os, subprocess, sys, tempfile, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
import heads as HD, train_heads as TH, droid_data as DD, train_droid as TD


def toy(d, name, T, seed, D=384):
    """Episode i: z = [t, centre_i (far apart per episode), small noise]; true time index in channel 0."""
    g = np.random.default_rng(seed); zs = []
    for i, L in enumerate(T):
        c = g.normal(size=D) * 5; z = np.tile(c, (L, 1)) + 0.05 * g.normal(size=(L, D)); z[:, 0] = np.arange(L) * 0.1; zs.append(z)
    z = torch.tensor(np.concatenate(zs), dtype=torch.float16); off = np.concatenate([[0], np.cumsum(T)])
    p = os.path.join(d, name); torch.save({"eps": np.arange(len(T)), "T2": np.array(T), "offsets": off, "emb": z, "act": torch.zeros(len(z), 7)}, p); return p


def test_reps(d):
    tr_p = toy(d, "tr.pt", [40, 9, 60, 25, 3] * 40, 0); va_p = toy(d, "va.pt", [50, 30, 70], 1)
    for rep in ("pca16", "pca64", "full", "hist4", "nuis1536"):
        tr = DD.RepData(tr_p, "cpu", rep); va = DD.RepData(va_p, "cpu", rep, tf=tr.tf, phase_seed=7)
        x = va.z[torch.arange(va.N)]; assert x.shape == (va.N, tr.D) and torch.isfinite(x).all(), (rep, x.shape)
        assert tr.D == {"pca16": 16, "pca64": 64, "full": 384, "hist4": 1536, "nuis1536": 1536}[rep]
        assert va.tf is tr.tf                                                                          # val uses the train-fitted transform
        assert tr.n_eps == 160, tr.n_eps                                                               # T=3 episodes dropped (min_T 4)
    tr = DD.RepData(tr_p, "cpu", "hist4"); z = tr.zraw.float()
    g = torch.tensor([0, 1, 5, 40, 41]); x = tr.z[g]                                                    # 40 = first state of episode 2
    assert torch.equal(x[3, :384], z[40]) and torch.equal(x[3, 384:768], z[40]) and torch.equal(x[3, 1152:], z[40])   # clamped at start
    assert torch.equal(x[2, 384:768], z[4]) and torch.equal(x[2, 1152:], z[2]) and torch.equal(x[1, 768:1152], z[0])
    n = DD.RepData(tr_p, "cpu", "nuis1536"); Q = n.tf.Q; assert torch.allclose(Q @ Q.T, torch.eye(1536), atol=1e-4)
    xs = n.z[torch.arange(n.N)] @ Q.T; nu = xs[:, 384:]; assert abs(float(nu.var()) - 1) < 0.1, float(nu.var())   # unit-variance nuisance
    p = DD.RepData(tr_p, "cpu", "pca16"); assert 0 < p.tf.var_share <= 1
    print("reps ok")


def test_t2g_sampler(d):
    tr = DD.RepData(toy(d, "tr2.pt", [40, 9, 600, 25, 4], 0), "cpu", "full"); gen = torch.Generator().manual_seed(0)
    b = TD.batch_t2g(tr, 50000, 23, gen); e, t, k, kf = b["e"], b["t"], b["k"], b["kf"]; K = torch.clamp(tr.T[e] - 1, max=23)
    assert bool((k >= 1).all() and (k <= K - 2).all() and (kf - k >= 1).all() and (kf <= K).all() and (t >= 0).all() and (t + kf <= tr.T[e] - 1).all())
    assert bool(((kf - k) >= 2).float().mean() > 0.6)                                                  # Delta >= 2 except where clipped at K
    assert int(kf.max()) == 23 and int(k[tr.T[e] == 600].max()) == 21
    assert torch.equal(b["s"], tr.at(e, t)) and torch.equal(b["g_far"], tr.at(e, t + kf))
    h = HD.build_head("t2g", tr.D, dict(width=16, out=8)); h.mu.copy_(tr.zraw.float().mean(0)); h.sd.copy_(tr.zraw.float().std(0) + 1e-6)
    loss, info = h.loss(**b); loss.backward(); assert torch.isfinite(loss) and abs(info["alpha"] - 1) < 1e-5
    s = torch.randn(5, tr.D); g = torch.randn(5, tr.D); assert torch.allclose(h.distance(s, g), h.distance(g, s)) and float(h.distance(s, s).max()) < 1e-4
    print("t2g sampler ok")


def test_evaluate(d):
    va = DD.RepData(toy(d, "va3.pt", [150, 60, 90, 200], 3), "cpu", "full")
    orac = lambda s, g: (g[:, 0] - s[:, 0]).abs() * 10                                                   # true |k|; equal for cross pairs is arbitrary
    r = TD.evaluate(orac, lambda x: x, va)
    for w in ("short", "medium", "long", "all"): assert r[f"anch_{w}"] > 0.999 and r[f"pair_{w}"] > 0.99, (w, r)   # pooled pairs: tied k with fp16-jittered d
    l2 = TD.evaluate(lambda s, g: (s - g).norm(dim=-1), lambda x: x, va)
    assert l2["cross_auc_long"] > 0.99, l2                                                             # episodes sit far apart
    const = TD.evaluate(lambda s, g: torch.ones(len(s)), lambda x: x[:, :2] * 0, va)
    assert np.isnan(const["anch_all"]) and const["d_rand_cv"] < 1e-6 and abs(const["cross_auc_long"] - 0.5) < 1e-6
    rnd = TD.evaluate(lambda s, g: torch.rand(len(s)), lambda x: x, va); assert abs(rnd["anch_all"]) < 0.1
    print("evaluate ok", {k: round(v, 3) for k, v in r.items() if k.startswith(("anch", "pair"))})


def test_smoke_cli(d):
    tr_p = toy(d, "tr4.pt", [40, 90, 60, 25] * 100, 0); va_p = toy(d, "va4.pt", [50, 30, 70, 120, 80, 40, 66, 90], 1)
    for kind in ("qrl", "crl", "t2g", "podreg", "podsig", "l2"):
        for rep in (["full", "hist4"] if kind in ("qrl", "podsig") else ["pca16"]):
            out = os.path.join(d, f"{rep}_{kind}")
            r = subprocess.run([sys.executable, os.path.join(CODE, "train_droid.py"), "--kind", kind, "--rep", rep, "--out", out, "--smoke", "--device", "cpu",
                                "--train_cache", tr_p, "--val_cache", va_p], capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
            m = json.load(open(out + ".json")); assert np.isfinite(m["val"]["anch_all"]) or kind == "l2", (kind, m["val"])
            print("cli ok", kind, rep, round(m["val"]["anch_all"], 3), round(m["val"]["cross_auc_long"], 3))


if __name__ == "__main__":
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        test_reps(d); test_t2g_sampler(d); test_evaluate(d); test_smoke_cli(d)
    print("ALL DROID TESTS PASSED")
