"""Dec 11 (grid kit). Checks that a trained object is the grid cell it claims to be: the kind of each level, and for frozen cells that
level 1 is byte-for-byte the lower level it was trained on.

usage: python verify_grid.py LOWER BOTTOM OBJECT:TOP [OBJECT:TOP ...]
  LOWER   path of the frozen lower level's object (frozen cells), or "none" (end-to-end cells: no hash check)
  BOTTOM  plain | resid | len      what level 1 must be
  TOP     fixed2 | fixed2_resid | uni | uni_resid | bottom      what level 2 must be ("bottom": OBJECT is a one-level lower level)

Level-1 kinds: plain = not factored and not segmented; resid = factored, mode resid, on the embedded action; len = segmented level 1
(variable-length env-action blocks: has seg_action_dim) and not factored. Level-2 kinds: fixed2 = segment lengths 2..2, uni = 1..3;
*_resid = factored with mode resid, else not factored. A twin (*_fd2) must also carry force_dur = 2. Prints one line per object and
exits 1 if any check fails."""
import hashlib, os, sys
sys.path.insert(0, os.environ.get("HJEPA_CODE", os.getcwd()))   # the pickled objects need h_jepa's modules; the jobs run from $R/h_jepa
import torch


def sd_hash(module):
    h = hashlib.sha256(); n = 0
    for k, t in sorted(module.state_dict().items()):
        t = t.detach().cpu().contiguous(); n += t.numel()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        if t.numel(): h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16], n


def lvl(m, L):
    return m.get_level(L) if hasattr(m, "get_level") else m.jepas[L - 1]


def kind1(j):
    fac = bool(getattr(j, "factored", False)); seg = hasattr(j, "seg_action_dim")
    if seg and not fac: return "len"
    if fac and not seg and getattr(j, "factored_mode", "full") == "resid" and bool(getattr(j, "factored_on_embed", False)): return "resid"
    if not fac and not seg: return "plain"
    return f"other(factored={fac},mode={getattr(j, 'factored_mode', None)},segmented={seg})"


def kind2(j):
    d = (getattr(j, "seg_d_min", None), getattr(j, "seg_d_max", None)); fac = bool(getattr(j, "factored", False))
    base = {(2, 2): "fixed2", (1, 3): "uni"}.get(d, f"d{d[0]}..{d[1]}")
    if fac: return base + "_resid" if getattr(j, "factored_mode", "full") == "resid" else base + f"_fac{getattr(j, 'factored_mode', 'full')}"
    return base


def main():
    lower, bottom, items = sys.argv[1], sys.argv[2], sys.argv[3:]
    ok_all = True; rh = None
    if lower != "none":
        ref = torch.load(lower, map_location="cpu", weights_only=False); j1 = lvl(ref, 1)
        rh, rn = sd_hash(j1); k = kind1(j1)
        print(f"LOWER {lower}: levels {getattr(ref, 'num_levels', '?')}, level-1 hash {rh} ({rn} numbers), kind {k} (want {bottom})", flush=True)
        if k != bottom: print("FAIL the lower level is not of the wanted kind", flush=True); ok_all = False
    for it in items:
        path, top = it.rsplit(":", 1)
        m = torch.load(path, map_location="cpu", weights_only=False); nl = int(getattr(m, "num_levels", 1)); j1 = lvl(m, 1); k1 = kind1(j1)
        msg = [f"level 1 {k1} (want {bottom})"]; ok = k1 == bottom
        if top == "bottom":
            ok &= nl == 1; msg.append(f"levels {nl} (want 1)")
            if bottom == "len": msg.append(f"blocks {getattr(j1, 'seg_d_min', '?')}..{getattr(j1, 'seg_d_max', '?')} env steps")
        else:
            j2 = lvl(m, 2); k2 = kind2(j2); ok &= nl == 2 and k2 == top; msg.append(f"level 2 {k2} (want {top})")
            if path.endswith("_fd2_object.ckpt"):
                fd = getattr(j2, "force_dur", None); ok &= fd == 2; msg.append(f"force_dur {fd} (want 2)")
            if rh is not None:
                h1, _ = sd_hash(j1); same = h1 == rh; ok &= same
                frozen = all(not p.requires_grad for p in j1.parameters())
                msg.append(f"level-1 hash {h1} ({'equal to' if same else 'DIFFERENT FROM'} the lower level), requires_grad {'none' if frozen else 'SOME'}")
        ok_all &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {path}: " + "; ".join(msg), flush=True)
    print("VERIFY " + ("PASS" if ok_all else "FAIL"), flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
