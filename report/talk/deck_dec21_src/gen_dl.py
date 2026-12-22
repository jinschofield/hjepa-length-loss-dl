"""Dec 19: the six-slide DL course talk in the look of the CV deck (cv_thu), from the three-slide deck of Dec 18 (../dl_cvstyle).
Six slides: title and set-up, problem, motivation, method, results and mechanism, comparison and takeaways.
Writes project/deck.json, project/deck.css, project/slides/<id>.html and, for the browser renders, build/preview.html (all slides)
and build/<id>.html (one slide each, local image paths).
Each build group carries data-build="k" (k = 0 base with the title, then one per click); groups k >= 1 are fragments with data-fragment-index = k.
Every number on a face is in report/summary.tex of the DL repo; its conditions are in script_notes.md.
One color per method on every chart: plain = OR, VTL (variable-length training with the length loss) = TE, QRL = BLU, VTL + residual predictor = NAVY,
privileged diagnostic or reference = GY. A hollow bar is the same model with a restriction.
Usage: python3 gen_dl.py"""
import json, math, re
from script import NOTES, CONDITIONS

ORDER = ['title', 'problem', 'motivation', 'method', 'vtlr', 'takeaways']

ROOT = '/scratch/js16012/hjepa_talks/dl_cvstyle6'
K, G, GR, WH = '#000000', '#444444', '#999999', '#FFFFFF'
OR, TE, BLU, GY, NAVY = '#C96A12', '#138A7E', '#2E6BD9', '#8A94A0', '#14213D'
ENV_ANT, ENV_FOUR = '#5E16CA', '#809C11'   # environment colors of Fig. 2b of the summary; they differ from every method color
BLOB = {'frames': ('/_blob/57e8dea7790e5565d9e4fb362d4f4117', 'file://' + ROOT + '/assets/antmaze_frames_strip.png'),
        'map_plain': ('/_blob/9ba5123e2cf37ab34486d8a10a25e270', 'file://' + ROOT + '/assets/map_plain.png'),       # replace the id after upload
        'map_lenloss': ('/_blob/8b25027cfc2d18e73cfe9a84c1e70df6', 'file://' + ROOT + '/assets/map_lenloss.png')}   # replace the id after upload
GRID = '#E3E6EA'
BLU2 = '#8FB3F0'   # plain + QRL as the only cost (third bar of panel A on slide 6, when its values exist)

CSS = """/* DL talk, six slides, in the look of the CV deck. Type scale 48 / 28 / 26 / 24 px. Series colors: plain #C96A12, VTL #138A7E,
   QRL (learned distance) #2E6BD9, privileged diagnostic or reference #8A94A0, VTL + residual #14213D. */
/* THE FONT SWITCH (one line). DL course guide: sans-serif. For the CV deck's serif, replace the value with: 'Times New Roman', Times, serif */
section { --deck-font: Arial, Helvetica, sans-serif; }
section { --mono-font: 'Courier New', monospace; }
section {
  padding: 92px 120px;
  background: #FFFFFF;
  color: #000000;
  font-family: var(--deck-font);
  display: flex;
  flex-direction: column;
  gap: 22px;
  position: relative;
}
h2 { font-size: 56px; font-weight: 700; line-height: 1.12; color: #000000; }
.ptl { font-size: 28px; line-height: 34px; color: #000000; }
.axl { font-size: 24px; line-height: 31px; color: #444444; }
.xl { font-size: 26px; line-height: 32px; text-align: center; color: #000000; }
.key { display: flex; gap: 10px; align-items: center; }
.klab { font-size: 24px; line-height: 29px; color: #444444; }
.eq { font-size: 28px; line-height: 36px; color: #000000; font-family: var(--mono-font); }
.sph { position: relative; }
.spl { position: absolute; font-size: 24px; line-height: 30px; color: #444444; }
.tb { font-size: 24px; line-height: 30px; color: #000000; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.tb td, .tb th { padding: 4px 16px; text-align: right; font-weight: 400; }
.tb .l { text-align: left; padding-left: 0px; }
.pts { font-size: 24px; line-height: 33px; color: #000000; padding-left: 32px; }
.big { font-size: 34px; line-height: 54px; color: #000000; padding-left: 36px; }
.footrow { position: absolute; left: 120px; top: 986px; width: 1680px; display: flex; justify-content: space-between; }
.foot { font-size: 24px; line-height: 30px; color: #444444; }
/* Builds: a fragment is hidden until its click. */
.fragment { opacity: 0; transition: opacity 250ms ease; }
.fragment.visible { opacity: 1; }
"""


def arrow(x1, y1, x2, y2, c=G, w=3, head=11, dash=''):
    a = math.atan2(y2 - y1, x2 - x1); ca, sa = math.cos(a), math.sin(a); xe, ye = x2 - head * ca, y2 - head * sa
    p1 = (xe + 0.55 * head * sa, ye - 0.55 * head * ca); p2 = (xe - 0.55 * head * sa, ye + 0.55 * head * ca)
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{xe:.1f}" y2="{ye:.1f}" stroke="{c}" stroke-width="{w}"{d}/>'
            f'<polygon points="{x2:.1f},{y2:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{c}"/>')


def rot(cx, cy, w, txt, c=G, fs=24, lines=1):
    """An axis label that reads bottom to top, centred at (cx, cy). It is an axis label (data-ax) and is rotated (data-rot)."""
    return (f'<p class="spl" data-ax="1" data-rot="1" style="left:{cx - w / 2:.0f}px; top:{cy - 15 * lines:.0f}px; width:{w:.0f}px; font-size:{fs}px; line-height:30px; '
            f'color:{c}; text-align:center; white-space:nowrap; transform:rotate(-90deg)">{txt}</p>')


def scaled(w, h, k, inner):
    """A drawing host enlarged by the factor k: a sized flow box around a host that is scaled from its top left corner."""
    return f'<div style="flex:none; width:{w * k:.0f}px; height:{h * k:.0f}px">' + inner.replace('<div class="sph" style="', f'<div class="sph" style="transform:scale({k}); transform-origin:0 0; ', 1) + '</div>'


def lab(x, y, w, txt, c=K, fw=400, al='center', fs=24, lh=30, extra='', ax=False):
    """ax=True marks an axis tick label (a number or a category under the axis); count_face_words.py leaves these out."""
    return (f'<p class="spl"' + (' data-ax="1"' if ax else '') + f' style="left:{x:.0f}px; top:{y:.0f}px; width:{w:.0f}px; font-size:{fs}px; line-height:{lh}px; '
            f'color:{c}; font-weight:{fw}; text-align:{al}{extra}">{txt}</p>')


def bld(k):
    return f' data-build="{k}"' + (f' class="fragment" data-fragment-index="{k}"' if k else '')


def layer(w, h, svg, labels, aria, k):
    """One build layer of a pinned drawing: an svg and its labels, each pinned to the host. The Slides type flattens pinned
    wrappers, so the fragment is put on every pinned child, not on a wrapper."""
    at = f' data-build="{k}"' + (f' data-fragment-index="{k}"' if k else ''); cl = ' fragment' if k else ''
    out = f'<svg class="lay{cl}"{at} width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-label="{aria}" style="position:absolute; left:0px; top:0px">{svg}</svg>'
    out += ''.join(labels).replace('<p class="spl"', f'<p class="spl{cl}"{at}').replace('<img ', f'<img class="pin{cl}"{at} ')
    return out.replace('class="lay"', '').replace('class="lay fragment"', 'class="fragment"').replace('class="pin"', '').replace('class="pin fragment"', 'class="fragment"')


def plain_layer(w, h, svg, labels, aria):
    """A drawing whose build is carried by the flow wrapper around its host (no build attribute on the pinned children)."""
    return layer(w, h, svg, labels, aria, None).replace(' data-build="None"', '')


def host(w, h, layers, style=''):
    return f'<div class="sph" style="flex:none; width:{w}px; height:{h}px{style}">' + ''.join(layers) + '</div>'


def key(c, hollow=False):
    circ = f'<circle cx="12" cy="12" r="8" fill="{WH}" stroke="{c}" stroke-width="3"/>' if hollow else f'<circle cx="12" cy="12" r="9" fill="{c}"/>'
    return f'<svg width="24" height="24" viewBox="0 0 24 24" data-alt="decorative" style="flex:none">{circ}</svg>'


def keys(items):
    return ''.join(f'<div class="key">{key(c)}<p class="klab">{t}</p></div>' for c, t in items)


def stripes(x, y, w, h, sp=20):
    """Path data for diagonal stripes inside the rectangle (x, y, w, h), clipped by hand (no clip path, no pattern)."""
    d = []; c = sp / 2
    while c < w + h:
        t1 = max(0, c - h); t2 = min(w, c)
        d.append(f'M{x + t1:.1f} {y + h - (c - t1):.1f} L{x + t2:.1f} {y + h - (c - t2):.1f}'); c += sp
    return ' '.join(d)


def vbars(W, H, groups, ymax, ticks, bw, gap, aria, ylab, xlab, sub=False, X0=98, xfs=26, vfs=26, nowrap=False):
    """Vertical bars on one baseline with light gridlines, a bold value above each bar, a rotated label on the vertical axis and a
    label under the horizontal axis. groups = [(label, [(value, color, text, sublabel or None), ...]), ...].
    A color ('hollow', c) draws an outlined bar. With sub=True each bar has its own label under the baseline.
    nowrap=True keeps each group label on one line (a label a little wider than its group may run past the right edge)."""
    Y0 = H - 4; ys = (H - 40) / ymax; GW = (W - X0) / len(groups); HH = H + (36 if sub else 0)
    s = ['<path d="' + ' '.join(f'M{X0} {Y0 - t * ys:.1f} H{W}' for t in ticks if t) + f'" fill="none" stroke="{GRID}" stroke-width="1.5"/>']
    s.append(f'<line x1="{X0}" y1="{Y0}" x2="{W}" y2="{Y0}" stroke="{K}" stroke-width="1.5"/>'); L = [rot(17 if X0 == 98 else 32, Y0 / 2 + 10, H, ylab, lines=1 if X0 == 98 else 2)]
    for t in ticks: L.append(lab(36, Y0 - t * ys - 15, X0 - 46, str(t), G, 400, 'right', ax=True))
    for i, (_, vals) in enumerate(groups):
        n = len(vals); tot = n * bw + (n - 1) * gap; x = X0 + GW / 2 + GW * i - tot / 2
        for v, col, txt, sl in vals:
            h = max(v * ys, 3)
            if isinstance(col, tuple) and col[0] == 'hatch':
                s.append(f'<rect x="{x:.1f}" y="{Y0 - h:.1f}" width="{bw}" height="{h:.1f}" fill="{col[1]}"/><path d="{stripes(x + 3, Y0 - h + 3, bw - 6, h - 6)}" fill="none" stroke="{col[2]}" stroke-width="6"/>')
            elif isinstance(col, tuple) and col[0] == 'outline': s.append(f'<rect x="{x + 3:.1f}" y="{Y0 - h + 3:.1f}" width="{bw - 6}" height="{h - 3:.1f}" fill="{col[1]}" stroke="{col[2]}" stroke-width="6"/>')
            elif isinstance(col, tuple): s.append(f'<rect x="{x + 2:.1f}" y="{Y0 - h + 2:.1f}" width="{bw - 4}" height="{h - 2:.1f}" fill="{WH}" stroke="{col[1]}" stroke-width="4"/>')
            else: s.append(f'<rect x="{x:.1f}" y="{Y0 - h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
            L.append(lab(x + bw / 2 - 55, Y0 - h - 33, 110, txt, K, 700, 'center', fs=vfs, lh=32))
            if sub and sl: L.append(lab(x - gap / 2, Y0 + 6, bw + gap, sl, K, 400, 'center', ax=True))
            x += bw + gap
    nw = '; white-space:nowrap' if nowrap else ''
    xl = (f'<div style="display:flex"><div style="width:{X0}px"></div>' + ''.join(f'<p class="xl" data-ax="1" style="width:{GW:.0f}px; font-size:{xfs}px{nw}">{g}</p>' for g, _ in groups) + '</div>')
    xl += f'<p class="axl" data-ax="1" style="padding-left:{X0}px; text-align:center">{xlab}</p>'
    return host(W, HH, [plain_layer(W, HH, ''.join(s), L, aria)]) + xl


def gbars(W, H, groups, ymax, ticks, bw, gap, aria, ylab, xlab, X0=98, xfs=26, gap_last=None, wl=None, nl=1):
    """As vbars with a name under every bar, but one drawing host per group and one for the axis, so that no host
    has more than 24 positioned labels. groups = [(label, [(value, color, text, name), ...]), ...].
    gap_last: the gap before the last bar of each group; wl: the width of the last bar's name, which may wrap to nl lines."""
    Y0 = H - 4; ys = (H - 40) / ymax; GW = (W - X0) / len(groups); HH = H + 6 + 30 * nl; gl = gap if gap_last is None else gap_last
    grid = lambda w: '<path d="' + ' '.join(f'M0 {Y0 - t * ys:.1f} H{w:.0f}' for t in ticks if t) + f'" fill="none" stroke="{GRID}" stroke-width="1.5"/>' \
        + f'<line x1="0" y1="{Y0}" x2="{w:.0f}" y2="{Y0}" stroke="{K}" stroke-width="1.5"/>'
    L = [rot(15, Y0 / 2 + 10, H, ylab)] + [lab(32, Y0 - t * ys - 15, X0 - 42, str(t), G, 400, 'right', ax=True) for t in ticks]
    out = [host(X0, HH, [plain_layer(X0, HH, '', L, 'Vertical axis: ' + ylab)])]
    for gi, (_, vals) in enumerate(groups):
        n = len(vals); x = GW / 2 - (n * bw + (n - 2) * gap + gl) / 2; s = [grid(GW)]; L = []
        for j, (v, col, txt, name) in enumerate(vals):
            last = j == n - 1
            h = max(v * ys, 3)
            s.append(f'<rect x="{x:.1f}" y="{Y0 - h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
            L.append(lab(x + bw / 2 - 40, Y0 - h - 33, 80, txt, K, 700, 'center', fs=26, lh=32))
            w = wl if (last and wl) else bw + gap
            L.append(lab(x + bw / 2 - w / 2, Y0 + 6, w, name, K, 400, 'center', ax=True))
            x += bw + (gl if j == n - 2 else gap)
        out.append(host(GW, HH, [plain_layer(GW, HH, ''.join(s), L, aria if gi == 0 else 'Bars of the group ' + groups[gi][0] + '; the values are in the description of the first group.')]))
    xl = (f'<div style="display:flex"><div style="width:{X0}px"></div>' + ''.join(f'<p class="xl" data-ax="1" style="width:{GW:.0f}px; font-size:{xfs}px">{g}</p>' for g, _ in groups) + '</div>')
    xl += f'<p class="axl" data-ax="1" style="padding-left:{X0}px; text-align:center">{xlab}</p>'
    return '<div style="display:flex">' + ''.join(out) + '</div>' + xl


def panel(W, title, body, k, legend=(), notes=(), gap=6):
    head = f'<p class="ptl" style="font-weight:700">{title}</p>'
    if legend: head = f'<div style="display:flex; align-items:center; gap:18px">{head}{keys(legend)}</div>'
    return (f'<div{bld(k) if k is not None else ""} style="flex:none; width:{W}px; display:flex; flex-direction:column; gap:{gap}px">{head}'
            + body + ''.join(f'<p class="axl">{n}</p>' for n in notes) + '</div>')


def fmap(S, which, ends, labels, aria, local):
    """A FourRoom map picture (assets/map_*.png, 0..220 px on both axes) with HTML labels. labels = [(x, y, w, text, color, weight)] in slide px."""
    img = BLOB[which][1 if local else 0]
    L = [f'<img src="{img}" alt="{aria}" style="position:absolute; left:0px; top:0px; width:{S}px; height:{S}px">'] + [lab(x, y, w, t, c, fw, 'left') for x, y, w, t, c, fw in labels]
    return host(S, S, [plain_layer(S, S, '', L, aria).replace(f'<svg  width="{S}"', f'<svg width="{S}"')])


FOOT = {'title': 'H-JEPA: Zhang et al., 2026', 'problem': 'H-JEPA: Zhang et al., 2026',
        'motivation': 'CRL: Eysenbach et al., 2022. QRL: Wang et al., 2023. HILP: Park et al., 2024. T2G: Yu and Ye, 2026',
        'method': 'HWM: Zhang et al., 2026', 'results': '', 'vtlr': '', 'takeaways': 'QRL: Wang et al., 2023'}


FIG4 = {}


def section(sid, title, body):
    foot = f'<div class="footrow" data-build="0"><p class="foot">{FOOT[sid] or "&nbsp;"}</p><p class="foot">{(ORDER.index(sid) + 1) if sid in ORDER else 0}</p></div>'
    h2 = '<h2 style="font-size:50px">' if sid == 'title' else '<h2>'
    return f'<section id="{sid}">\n{h2}{title}</h2>\n{body}\n{foot}\n<aside>{NOTES.get(sid, '')}\n\nSources / if asked: {CONDITIONS[sid]}</aside>\n</section>\n'


def build(local):
    img = BLOB['frames'][1 if local else 0]
    S = {}
    T = [0, 25, 50, 75, 100]; T3 = [0, 50, 100]

    # ======================= SLIDE 1: title and set-up =======================
    # 1a level 1, 1b level 2 (macro-actions, waypoints), 1c MPC at level 2
    cx = [50, 170, 290, 410, 530]
    s = [arrow(cx[i] + 22, 286, cx[i + 1] - 23, 286) for i in range(4)] + [arrow(x, 336, x, 309, G, 3, 9) for x in cx]
    s += [f'<circle cx="{x}" cy="286" r="20" fill="{K}"/>' for x in cx]
    L = [lab(cx[0] + 20, 242, 80, 'a<sub>1</sub>', G), lab(cx[0] - 20, 270, 40, 's', WH, 700), lab(330, 224, 180, 'lower level', K, 700, 'left'),
         f'<img src="{img}" alt="Five AntMaze training frames, one under each lower-level state" style="position:absolute; left:12px; top:336px; width:556px; height:76px">']
    lvl1 = layer(600, 412, ''.join(s), L, 'H-JEPA, lower level: five AntMaze frames, each encoded into a state s; the states are linked by real actions.', 0)
    s = [arrow(74, 84, 264, 84, G, 5, 14), arrow(314, 84, 504, 84, G, 5, 14)] + [arrow(x, 112, x, 262, GR, 3, 11, '8 7') for x in (50, 290, 530)]
    s += [f'<path d="M66 232 V222 H274 V232" fill="none" stroke="{G}" stroke-width="3"/>' + arrow(170, 222, 170, 94, G, 3, 10)]
    s += [f'<circle cx="{x}" cy="84" r="24" fill="{K}"/>' for x in (50, 290, 530)]
    L = [lab(0, 0, 180, 'upper level', K, 700, 'left'), lab(130, 38, 80, 'u<sub>1</sub>', K, 600), lab(180, 128, 110, 'action<br>encoder', G, 400, 'left'), lab(300, 168, 140, 'subgoal', G, 400, 'left'), lab(26, 68, 48, 'h', WH, 700)]
    lvl2 = layer(600, 412, ''.join(s), L, 'H-JEPA, upper level: every second state, linked by macro-actions u; an action encoder turns a segment of real actions into one macro-action; the upper level predicts at a coarser resolution, and each upper-level state is passed down as a subgoal for the lower level.', 1)
    diagram = scaled(600, 412, 1.4, host(600, 412, [lvl1, lvl2]))
    hx, hy, gx, gy = 40, 268, 520, 112
    cands = [[(68, 228), (92, 196), (120, 168)], [(78, 282), (118, 292), (156, 296)], [(64, 304), (84, 338), (112, 364)]]
    chosen = [(80, 257), (120, 250), (158, 240)]
    s = [f'<circle cx="{gx}" cy="{gy}" r="20" fill="none" stroke="{K}" stroke-width="5"/><circle cx="{gx}" cy="{gy}" r="7" fill="{K}"/>']
    for c in cands:
        s.append(f'<polyline points="{hx},{hy} ' + ' '.join(f'{x},{y}' for x, y in c) + f'" fill="none" stroke="{G}" stroke-width="4" stroke-linejoin="round"/>')
        s += [f'<circle cx="{x}" cy="{y}" r="7" fill="{G}"/>' for x, y in c]
    s.append(f'<polyline points="{hx},{hy} ' + ' '.join(f'{x},{y}' for x, y in chosen) + f'" fill="none" stroke="{OR}" stroke-width="5" stroke-linejoin="round"/>')
    s += [f'<circle cx="{x}" cy="{y}" r="8" fill="{OR}"/>' for x, y in chosen] + [f'<circle cx="{hx}" cy="{hy}" r="20" fill="{K}"/>']
    ex, ey = chosen[-1]; a = math.atan2(gy - ey, gx - ex)
    s.append(f'<line x1="{ex + 16 * math.cos(a):.1f}" y1="{ey + 16 * math.sin(a):.1f}" x2="{gx - 30 * math.cos(a):.1f}" y2="{gy - 30 * math.sin(a):.1f}" stroke="{GR}" stroke-width="3" stroke-dasharray="10 9"/>')
    L = [lab(0, 0, 560, 'Planning: model predictive control', K, 700, 'left'), lab(0, 216, 40, 'h', K, 700), lab(470, 56, 100, 'goal', K, 700),
         lab(210, 116, 220, 'latent distance', G, 400, 'left'), lab(176, 254, 330, 'the plan that is picked', OR, 700, 'left')]
    mpc = layer(560, 412, ''.join(s), L, 'Planning by model predictive control, drawn for the upper level. From the current state h, gradient descent compares action sequences by the latent distance from their predicted endpoints to the goal. The orange sequence is the one whose predicted endpoint is closest to the goal. The dashed line is that distance.', 2)
    S['title'] = section('title', 'Going the Distance: Remedying Near-Sightedness in World Models',
                         f'<p class="ptl" style="color:{G}">Jin Schofield &nbsp;&nbsp;|&nbsp;&nbsp; DS-GA 1008, doctoral track</p>\n'
                         '<div style="display:flex; gap:50px; margin-top:30px">' + diagram + scaled(560, 412, 1.4, host(560, 412, [mpc])) + '</div>'
                         f'<p class="ptl" data-build="0" style="color:{G}; margin-top:10px">h, s: states &nbsp;&nbsp;·&nbsp;&nbsp; u: macro-action &nbsp;&nbsp;·&nbsp;&nbsp; a: real action</p>')

    # ======================= SLIDE 2: problem =======================
    # 2a the curve of the planner's distance against the real distance, 2b the flat part of the curve, 2c one first plan on the map, 2d the way left
    FC = json.load(open(f'{ROOT}/flat_curve.json'))   # written by extract_flat_curve.py: files and normalisation of Fig. 2b of the summary
    CW, CH, PX0, PW, PY0, PT, YM = 640, 680, 98, 400, 580, 20, 1.3
    X = lambda v: PX0 + v * PW
    Y = lambda v: PY0 - v * (PY0 - PT) / YM
    s = [f'<line x1="{PX0}" y1="{Y(0.5):.1f}" x2="{X(1):.0f}" y2="{Y(0.5):.1f}" stroke="{GRID}" stroke-width="1.5"/>',
         f'<line x1="{PX0}" y1="{PY0}" x2="{X(1):.0f}" y2="{PY0}" stroke="{K}" stroke-width="1.5"/><line x1="{PX0}" y1="{PY0}" x2="{PX0}" y2="{PT}" stroke="{K}" stroke-width="1.5"/>',
         f'<line x1="{PX0}" y1="{Y(1):.1f}" x2="{X(1):.0f}" y2="{Y(1):.1f}" stroke="{GR}" stroke-width="2" stroke-dasharray="8 7"/>']
    L = [lab(36, Y(v) - 15, PX0 - 46, t, G, 400, 'right', ax=True) for v, t in ((0, '0'), (0.5, '0.5'), (1, '1'))]
    L += [lab(X(v) - 60, PY0 + 6, 120, t, G, 400, 'center', ax=True) for v, t in ((0, '0'), (0.5, 'half'), (1, 'whole'))]
    L.append(lab(0, PY0 + 44, CW, 'real distance to the goal (share of a task)', G, 400, 'center', ax=True))
    L.append(rot(17, (PY0 + PT) / 2, PY0 - PT, 'planner’s distance (1 = unrelated states)'))
    for e, c, name, dy in (('ant', ENV_ANT, 'AntMaze', 6), ('fourroom', ENV_FOUR, 'FourRoom', -38)):
        pts = list(zip(FC[e]['x'], FC[e]['y']))
        s.append('<polyline points="' + ' '.join(f'{X(a):.1f},{Y(b):.1f}' for a, b in pts) + f'" fill="none" stroke="{c}" stroke-width="5" stroke-linejoin="round"/>')
        L.append(lab(X(1) + 10, Y(pts[-1][1]) + dy, 130, name, c, 700, 'left'))
    curve = layer(CW, CH, ''.join(s), L, 'Line chart, plain H-JEPA. Across: the real distance to the goal as a share of a whole task. Up: the planner’s latent distance to the goal, where 1 is the distance between two unrelated states. In AntMaze and in FourRoom the curve rises to 1 within about a third of a task.', 0)
    band = layer(CW, CH, f'<rect x="{X(0.35):.0f}" y="{PT}" width="{X(1) - X(0.35):.0f}" height="{PY0 - PT}" fill="{GY}" fill-opacity="0.18"/>',
                 [lab(X(0.35), PT + 12, X(1) - X(0.35), 'plateau', K, 700, 'center', fs=34, lh=40)],
                 'A light band marks the plateau of the curve, from about a third of a task to a whole task: the planner cannot tell these distances apart.', 1)
    pa = ('<div style="flex:none; width:640px; display:flex; flex-direction:column; gap:10px">'
          '<p class="ptl" style="font-weight:700" data-build="0">The planner’s distance reaches a plateau</p>' + host(CW, CH, [curve, band]) + '</div>')
    MS = 540; mp = lambda v: v / 220 * MS
    pm = panel(MS, 'One first plan in FourRoom',
               fmap(MS, 'map_plain', None, [(mp(159) + 26, mp(30) - 34, 100, 'start', K, 700), (mp(69) + 30, mp(158) - 12, 100, 'goal', K, 700),
                                            (mp(65) - 116, mp(69) + 24, 130, 'plan end', OR, 700)],
                    'A map of FourRoom, with the positions of the training states as gray dots. The black line is the real route from the start to the goal. The orange line is the first plan of the plain model, read out as positions: it ends far from the goal.', local)
               + '<div style="display:flex; gap:30px; align-items:center; margin-top:8px">' + keys([(K, 'real route'), (OR, 'first plan')]) + '</div>', 2, gap=10)
    pb = panel(440, 'Distance left by the first plan',
               vbars(440, 540, [('AntMaze', [(83, OR, '83%', None)]), ('FourRoom', [(77, OR, '77%', None)])], 100, T, 100, 0,
                     'Share of the way to the goal left by the first plan of the plain model: AntMaze 83%, FourRoom 77%.',
                     'distance to the goal left (%), lower is better', 'environment'), 2, gap=10)
    S['problem'] = section('problem', 'Problem: The Distance to the Goal Reaches a Plateau',
                           '<div style="display:flex; gap:30px; align-items:flex-start; margin-top:14px">' + pa + pm + pb + '</div>')

    # ======================= SLIDE 3: motivation =======================
    # 3a the planning loop with a learned distance, 3b the planning loop with VTL, 3c the time for one search call
    def loop(k, c, head, second, note, aria):
        fan = ''.join(f'<polyline points="150,44 {x1},{y1} {x2},{y2}" fill="none" stroke="{G}" stroke-width="4" stroke-linejoin="round"/><circle cx="{x2}" cy="{y2}" r="6" fill="{G}"/>'
                      for x1, y1, x2, y2 in ((120, 66, 84, 80), (150, 72, 150, 96), (180, 66, 216, 80)))
        s = fan + f'<circle cx="150" cy="44" r="10" fill="{K}"/>' + arrow(150, 108, 150, 146, G, 4, 12)
        s += f'<rect x="20" y="150" width="260" height="84" rx="10" fill="{WH}" stroke="{K}" stroke-width="3"/>'
        L = [lab(176, 28, 250, 'candidate plans', G, 400, 'left'), lab(20, 177, 260, 'world model', K, 600, fs=26)]
        if second:
            s += arrow(150, 238, 150, 286, G, 4, 12) + f'<rect x="20" y="290" width="260" height="84" rx="10" fill="{WH}" stroke="{c}" stroke-width="4"/>' + arrow(150, 378, 150, 436, G, 4, 12)
            L.append(lab(20, 317, 260, 'distance model', c, 700, fs=26))
        else:
            s += arrow(150, 238, 150, 436, G, 4, 12)
            s += f'<line x1="284" y1="192" x2="330" y2="192" stroke="{c}" stroke-width="3" stroke-dasharray="8 7"/><line x1="330" y1="192" x2="330" y2="286" stroke="{c}" stroke-width="3" stroke-dasharray="8 7"/>'
            s += f'<rect x="210" y="290" width="240" height="84" rx="10" fill="{WH}" stroke="{c}" stroke-width="4" stroke-dasharray="12 9"/>'
            L += [lab(210, 317, 240, 'length head', c, 700, fs=26), lab(210, 382, 240, 'training only', c, 700)]
        L += [lab(20, 442, 260, 'cost', K, 700, fs=26), lab(0, 500, 460, note, K, 400, 'left', fs=28, lh=34)]
        return (f'<div{bld(k)} style="flex:none; width:460px; display:flex; flex-direction:column; gap:20px">'
                f'<p class="ptl" style="font-weight:700; color:{c}; font-size:34px; line-height:42px">{head}</p>' + host(460, 540, [plain_layer(460, 540, s, L, aria)]) + '</div>')
    ma = loop(0, BLU, 'Learned distance', True, 'negative samples, new biases', 'Planning loop with a learned distance: every candidate plan passes through the world model and then through a second model, the distance model, which gives the cost.')
    mb = loop(1, TE, 'VTL (ours)', False, 'fewer assumptions', 'Planning loop with VTL (variable-length training with the length loss): every candidate plan passes through the world model only, which gives the cost. The length head is dashed: it is used in training only.')
    mc = panel(620, 'Time per search call',
               vbars(620, 520, [('VTL', [(1.40, TE, '1.40', None)]), ('QRL', [(2.90, BLU, '2.90', None)]), ('T2G', [(3.54, BLU, '3.54', None)])], 4, [0, 1, 2, 3, 4], 100, 0,
                     'Time for one search call of the upper level in AntMaze: VTL 1.40 seconds, plain with QRL 2.90 seconds, plain with T2G 3.54 seconds.',
                     'time (s), lower is better', 'method'), 0, gap=14)
    # the bars of QRL and T2G are shown with the learned distance (opening state); the bar of VTL comes in with VTL (click 1)
    import re as _re
    _fr = ' data-build="1" data-fragment-index="1"'
    _m = _re.search(r'<rect [^>]*fill="' + _re.escape(TE) + r'"/>', mc); assert _m
    mc = mc.replace(_m.group(0), '', 1)
    _i = mc.index('>1.40</p>'); _j = mc.rindex('<p class="spl"', 0, _i); mc = mc[:_j] + '<p class="spl fragment"' + _fr + mc[_j + len('<p class="spl"'):]
    _i = mc.index('>VTL</p>'); _j = mc.rindex('<p class="xl"', 0, _i); mc = mc[:_j] + '<p class="xl fragment"' + _fr + mc[_j + len('<p class="xl"'):]
    _k = mc.index('</svg>') + len('</svg>')
    mc = mc[:_k] + f'<svg class="fragment"{_fr} width="620" height="520" viewBox="0 0 620 520" aria-label="Bar of VTL: 1.40 seconds." style="position:absolute; left:0px; top:0px">{_m.group(0)}</svg>' + mc[_k:]
    S['motivation'] = section('motivation', 'Motivation: A Remedy Inside the World Model',
                              '<div style="display:flex; gap:70px; align-items:flex-start; margin-top:40px">' + ma + mb + mc + '</div>')

    # ======================= SLIDE 4: method =======================
    # 4a plain: segments of fixed length 2, 4b VTL (variable-length training with the length loss)
    def base(lengths_teal):
        s = []
        rows = [(100, 3, G)] if not lengths_teal else [(70, 2, TE), (100, 3, G), (130, 4, TE)]
        for y, n, c in rows:
            xs = [190 - 60 * j for j in range(n)][::-1]
            s += [arrow(xs[j] + 9, y, xs[j + 1] - 9, y, c, 3, 8) for j in range(n - 1)] + [f'<circle cx="{x}" cy="{y}" r="7" fill="{c if c == TE else K}"/>' for x in xs]
        if lengths_teal: s.append(f'<path d="M204 70 H216 V130 H204" fill="none" stroke="{G}" stroke-width="3"/>' + arrow(216, 100, 306, 100, G, 3, 10))
        else: s.append(arrow(204, 100, 306, 100, G, 3, 10))
        s.append(f'<circle cx="330" cy="100" r="20" fill="{WH}" stroke="{GR}" stroke-width="4"/><circle cx="330" cy="210" r="20" fill="{K}"/>')
        s.append(f'<path d="M354 100 H374 V210 H354" fill="none" stroke="{G}" stroke-width="3"/>' + arrow(374, 155, 428, 155, G, 3, 10))
        s.append(f'<rect x="432" y="110" width="200" height="90" rx="10" fill="{WH}" stroke="{K}" stroke-width="3"/>' + arrow(636, 155, 716, 155, G, 3, 10) + f'<circle cx="740" cy="155" r="20" fill="{K}"/>')
        L = [lab(310, 85, 40, 'u', G, 700), lab(180, 195, 120, 'state', K, 400, 'right'),
             lab(432, 140, 200, 'predictor P', K, 600), lab(768, 140, 52, 'next', K, 400, 'left')]
        return s, L
    s, L = base(False)
    L += [lab(0, 0, 300, 'plain', OR, 700, 'left', fs=26), lab(240, 42, 180, 'macro-action', G), lab(60, 128, 160, 'length 2', K)]
    d0 = (f'<div{bld(0)} style="display:flex; gap:40px; align-items:center">'
          + scaled(820, 290, 1.22, host(820, 290, [plain_layer(820, 290, ''.join(s), L, 'Plain: a segment of real actions of fixed length 2 is encoded into one macro-action u. The predictor P takes the state and u and outputs the next upper-level state.')]))
          + '<p class="eq" style="font-size:30px; line-height:40px">next = P(state, macro-action)</p></div>')
    s, L = base(True)
    s.append(arrow(532, 62, 532, 107, TE, 4, 12))
    s.append(f'<path d="M374 210 V263 H419" fill="none" stroke="{TE}" stroke-width="3"/><polygon points="430,263 419,257 419,269" fill="{TE}"/>')
    s.append(f'<rect x="432" y="236" width="200" height="54" rx="10" fill="{WH}" stroke="{TE}" stroke-width="3"/>' + arrow(636, 263, 698, 263, TE, 3, 10))
    L += [lab(0, 0, 300, 'VTL', TE, 700, 'left', fs=26), lab(20, 150, 240, 'length 1, 2 or 3', TE, 700, 'center'), lab(462, 28, 140, 'length', TE, 700),
          lab(432, 248, 200, 'length head', TE, 700), lab(708, 248, 112, 'length', TE, 700, 'left')]
    d1 = (f'<div{bld(1)} style="display:flex; gap:40px; align-items:center">'
          + scaled(820, 300, 1.22, host(820, 300, [plain_layer(820, 300, ''.join(s), L, 'VTL: segments of length 1, 2 or 3 are encoded into one macro-action u. The length is a further input to the predictor P, and a length head predicts the length from the state and u.')]))
          + f'<div style="flex:none; width:640px; display:flex; flex-direction:column; gap:18px"><p class="eq" style="font-size:30px; line-height:40px">next = P(state, macro-action,<br>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<b style="color:{TE}">length</b>)</p>'
          '<p class="axl" style="font-size:28px; line-height:36px">length held at 2 when planning</p></div></div>')
    S['method'] = section('method', 'Method: Variable-Length Training (VTL)', '<div style="display:flex; flex-direction:column; gap:30px; margin-top:10px">' + d0 + d1 + '</div>')

    # ======================= SLIDE 5: results (success only) =======================
    # 5a tasks solved in five environments (wide), 5b the way left by the first plan and 5c one first plan on the map, 5d the answer.
    # The two causal tests (read-out, length 2 only) are not on this slide: one purpose per figure. They are in the notes.
    env = [('AntMaze', 35.1, 64.2), ('FourRoom', 70.0, 88.7), ('Cube', 43.1, 49.8), ('Push-T', 39.3, 37.1), ('Scene', 49.3, 40.7)]
    ra = panel(1680, 'Tasks solved',
               vbars(1680, 200, [(e, [(p, OR, f'{p:.0f}', None), (l, TE, f'{l:.0f}', None)]) for e, p, l in env], 100, T3, 80, 10,
                     'Tasks solved, plain then VTL: AntMaze 35 and 64, FourRoom 70 and 89, Cube 43 and 50, Push-T 39 and 37, Scene 49 and 41.',
                     'tasks solved (%)', 'environment (3 training seeds x 3 planner seeds); higher is better'), 0, legend=[(OR, 'plain'), (TE, 'VTL (ours)')])
    rw = panel(760, 'Distance left after one plan',
               vbars(760, 290, [('AntMaze', [(83, OR, '83', None), (11, TE, '11', None)]), ('FourRoom', [(77, OR, '77', None), (8, TE, '8', None)])], 100, T, 90, 10,
                     'Share of the way to the goal left by the first plan, plain then VTL: AntMaze 83% and 11%, FourRoom 77% and 8%.',
                     'distance to the goal left (%)', 'environment; lower is better'), 1)
    MS = 290; mp = lambda v: v / 220 * MS
    maps = ('<div style="display:flex; gap:60px; align-items:flex-start">'
            + ''.join(f'<div style="flex:none; width:{MS}px; display:flex; flex-direction:column; gap:4px">'
                      + fmap(MS, w, None, [], al, local) + f'<p class="xl" style="color:{c}; font-weight:700">{t}</p></div>'
                      for w, c, t, al in (('map_plain', OR, 'plain', 'FourRoom map: the first plan of the plain model (orange) ends far from the goal (star).'),
                                          ('map_lenloss', TE, 'VTL', 'FourRoom map: the first plan of the VTL model (teal) ends near the goal (star).')))
            + '</div>')
    rm = panel(700, 'First plan in FourRoom', maps, 1)
    ans = (f'<p class="ptl fragment" data-build="2" data-fragment-index="2" style="font-weight:700; font-size:32px; line-height:40px; color:{OR}">'
           'The plateau remains, and VTL learns the duration of a move.</p>')
    S['results'] = section('results', 'Results: Plain vs VTL',
                           ra + '<div style="display:flex; gap:220px; align-items:flex-start; margin-top:4px">' + rw + rm + '</div>' + ans)


    # ======================= SLIDE 6: VTL with the residual predictor (VTLR) =======================
    # 6a the four models at normal and far goals (the interaction), 6b VTLR against plain + QRL in every environment.
    # Sources: summary.tex Section 6 and Figures 5 and 6 (appendix tables "Far Goals per Training Seed" and "Learned Distances at Normal Goals").
    four = [('AntMaze, normal goals', 42.0, 51.3, 51.3, 72.7), ('AntMaze, far goals (5 cells)', 8.7, 4.7, 5.3, 28.7), ('FourRoom, far goals (3 doors)', 1.3, 0.7, 24.0, 68.0)]
    va = panel(1680, 'Tasks solved',
               vbars(1680, 230, [(g, [(a, OR, f'{a:.0f}', None), (b, TE, f'{b:.0f}', None), (c, '#8E6BBF', f'{c:.0f}', None), (d, NAVY, f'{d:.0f}', None)]) for g, a, b, c, d in four], 100, T3, 80, 10,
                     'Tasks solved by plain, VTL, the residual predictor and VTLR. AntMaze, normal goals: 42, 51, 51 and 73. AntMaze, far goals: 9, 5, 5 and 29. FourRoom, far goals: 1, 1, 24 and 68.',
                     'tasks solved (%)', 'task set (training seed 42; mean of 3 planner seeds); higher is better'), 0,
               legend=[(OR, 'plain'), (TE, 'VTL'), ('#8E6BBF', 'residual'), (NAVY, 'VTLR (ours): VTL + residual')])
    envq = [('AntMaze', 35.1, 69.8, 82.0), ('FourRoom', 67.3, 100.0, 100.0), ('Push-T', 37.3, 43.3, 48.0), ('Scene', 49.3, 46.7, 44.7), ('Cube', 44.7, 64.0, 48.0)]
    vb = panel(1680, 'VTLR against plain with QRL',
               vbars(1680, 230, [(e, [(a, OR, f'{a:.0f}', None), (b, NAVY, f'{b:.0f}', None), (c, BLU, f'{c:.0f}', None)]) for e, a, b, c in envq], 100, T3, 80, 10,
                     'Tasks solved at normal goals by plain, VTLR and plain with QRL. AntMaze 35, 70 and 82. FourRoom 67, 100 and 100. Push-T 37, 43 and 48. Scene 49, 47 and 45. Cube 45, 64 and 48.',
                     'tasks solved (%)', 'environment, from navigation to a simulated robot arm (training seed 42; AntMaze: 3 seeds); higher is better'), 1,
               legend=[(OR, 'plain'), (NAVY, 'VTLR (ours)'), (BLU, 'plain + QRL')])
    S['vtlr'] = section('vtlr', 'VTLR: VTL with the Residual Predictor', '<p class="axl" style="color:#000000">On the plateau, a changed move must still change the end of the plan. Change preserved (AntMaze): plain 11%, residual 81%.</p>' + va + '<div style="margin-top:10px">' + vb + '</div>')

    # ======================= SLIDE 7: comparison with learned distances =======================
    # A 2 x 2 grid of panels (AntMaze, far goals, beyond the data, DROID) and a right column with the key and the three takeaways.
    # In each panel: plain, VTLR, every drawn method that beats VTLR there. Under the bars that beat VTLR, a bracket
    # names the weakness they accept. Every name under a bar reads without the key. Sources of every value: script_notes.md.
    HB6 = 162

    def bpanel(bars, brackets, setting, cond, aria, k, ylab='tasks solved (%)', ymax=100, ticks=(0, 50, 100), fmt='{:.0f}', X0=80):
        """Bars on one baseline with a slot width per bar, names under them (two lines at most), brackets with a weakness label (two lines
        at most) under the names. bars = [(value, color | ('hollow', c) | ('hatch', c, c2), value text or None, name, slot width)];
        brackets = [(first bar, last bar, text)]. One host for the vertical axis, one for the bars."""
        H = HB6; Y0 = H - 4; ys = (H - 40) / ymax; HH = H + 150
        edges = [0]
        for b_ in bars: edges.append(edges[-1] + b_[4])
        W = edges[-1]
        L = [rot(14, Y0 / 2 + 10, H, ylab)] + [lab(28, Y0 - t * ys - 15, X0 - 36, str(t), G, 400, 'right', ax=True) for t in ticks]
        ax = host(X0, HH, [plain_layer(X0, HH, '', L, 'Vertical axis: ' + ylab)])
        sv = ['<path d="' + ' '.join(f'M0 {Y0 - t * ys:.1f} H{W}' for t in ticks if t) + f'" fill="none" stroke="{GRID}" stroke-width="1.5"/>'
              + f'<line x1="0" y1="{Y0}" x2="{W}" y2="{Y0}" stroke="{K}" stroke-width="1.5"/>']
        L = []; bw = 46
        for i, (v, col, vt, name, sw) in enumerate(bars):
            cx = (edges[i] + edges[i + 1]) / 2; x = cx - bw / 2; h = max(v * ys, 3)
            if isinstance(col, tuple) and col[0] == 'hatch':
                sv.append(f'<rect x="{x:.1f}" y="{Y0 - h:.1f}" width="{bw}" height="{h:.1f}" fill="{col[1]}"/><path d="{stripes(x + 3, Y0 - h + 3, bw - 6, h - 6)}" fill="none" stroke="{col[2]}" stroke-width="6"/>')
            elif isinstance(col, tuple): sv.append(f'<rect x="{x + 2:.1f}" y="{Y0 - h + 2:.1f}" width="{bw - 4}" height="{h - 2:.1f}" fill="{WH}" stroke="{col[1]}" stroke-width="4"/>')
            else: sv.append(f'<rect x="{x:.1f}" y="{Y0 - h:.1f}" width="{bw}" height="{h:.1f}" fill="{col}"/>')
            L.append(lab(cx - 45, Y0 - h - 33, 90, vt or fmt.format(v), K, 700, 'center', fs=24, lh=32))
            L.append(lab(cx - sw / 2 - 10, Y0 + 6, sw + 20, name, K, 400, 'center', extra='; white-space:nowrap', ax=True))
        d = []
        for i0, i1, txt in brackets:
            x0 = edges[i0] + 6; x1 = edges[i1 + 1] - 6; yb = Y0 + 72
            d.append(f'M{x0:.0f} {yb} V{yb + 10} H{x1:.0f} V{yb}')
            cw = max(x1 - x0, 130); L.append(lab(min(max((x0 + x1) / 2 - cw / 2, -X0 + 40), W - cw + 20), yb + 16, cw, txt, G, 400, 'center'))
        sv.append(f'<path d="{" ".join(d)}" fill="none" stroke="{G}" stroke-width="2.5"/>')
        bh = host(W, HH, [plain_layer(W, HH, ''.join(sv), L, aria)])
        return (f'<div{bld(k)} style="flex:none; width:{X0 + W}px; display:flex; flex-direction:column; gap:2px">'
                f'<div style="display:flex">{ax}{bh}</div>'
                f'<p class="xl" data-ax="1" style="padding-left:{X0 // 2}px; font-weight:700">{setting}</p>'
                f'<p class="axl" data-ax="1" style="padding-left:{X0 // 2}px; text-align:center">{cond}</p></div>')

    NEG, HOL, HT = 'negatives +<br>2nd model', ('hollow', NAVY), ('hatch', NAVY, BLU)
    VR, VRQ, ST, EP = 'VTLR', 'VTLR<br>+ QRL', 'stitched<br>pairs', '1-episode<br>pairs'
    pa = bpanel([(35.1, OR, None, 'plain', 62), (69.8, NAVY, None, VR, 76), (82.0, BLU, None, 'QRL', 60), (78.0, BLU, None, 'T2G', 60), (75.1, BLU, None, 'HILP', 62)],
                [(2, 4, NEG)], 'AntMaze', 'method (3 seeds; T2G: seed 42)',
                'AntMaze, tasks solved: plain 35, VTLR 70; plain + QRL 82, plain + T2G 78, plain + HILP 75 (negative samples and a second model).', 0)
    pb = bpanel([(8.7, OR, None, 'plain', 62), (28.7, NAVY, None, VR, 76),
                 (44.7, HOL, None, ST, 100), (54.0, HOL, None, EP, 112), (68.7, BLU, None, 'QRL', 62), (68.7, BLU, None, 'T2G', 60), (65.3, BLU, None, 'HILP', 62), (40.0, BLU, None, 'CRL', 60)],
                [(2, 3, '2nd model'), (4, 7, NEG)], 'AntMaze, far goals (5 cells away)', 'method (training seed 42)',
                'AntMaze, goals five cells away, training seed 42: plain 9, VTLR 29; VTLR with a head trained on positive pairs only (a second model, no negatives): stitched pairs 45, pairs within one episode 54; plain + QRL 69, plain + T2G 69, plain + HILP 65, plain + CRL 40 (negative samples and a second model).', 1)
    pc = bpanel([(4.7, OR, None, 'plain', 62), (5.3, NAVY, None, VR, 76), (18.7, HOL, None, ST, 100), (22.0, HOL, None, EP, 112), (72.7, BLU, None, 'QRL', 70), (48.7, HT, None, VRQ, 118)],
                [(2, 3, '2nd model'), (4, 5, NEG)], 'Beyond the data (7 cells away)', 'method (training seed 42)',
                'AntMaze, goals seven cells away, beyond the four cells of the training trajectories, training seed 42: plain 5, VTLR 5, plain + QRL 73 and VTLR + QRL 49 (negative samples and a second model); VTLR with a head trained on positive pairs only (a second model, no negatives): stitched pairs 19, pairs within one episode 22.', 2)
    pd = bpanel([(2.988, OR, '2.99', 'plain', 66), (2.987, BLU, '2.99', 'QRL', 62), (3.065, BLU, '3.07', 'CRL', 62), (3.024, BLU, '3.02', 'HILP', 62), (3.045, BLU, '3.04', 'T2G', 62),
                 (2.884, NAVY, '2.88', VR, 80), (2.702, HT, '2.70', VRQ, 122)],
                [(1, 4, NEG)], 'Real robots (DROID): lower is better', 'method (mean of 3 training seeds)',
                'DROID, real robot data. End distance between the end of the planned actions and the end of the real actions, mean of three training seeds; lower is better. Plain 2.99; plain with a learned distance: QRL 2.99, CRL 3.07, HILP 3.02, T2G 3.04; VTLR 2.88; VTLR + QRL 2.70.', 3,
                ylab='end distance', ymax=3.5, ticks=(0, 1, 2, 3))
    chip = lambda c, t, hollow=False: f'<div class="key">{key(c, hollow)}<p class="klab">{t}</p></div>'
    side = ('<div style="flex:none; width:400px; display:flex; flex-direction:column; gap:26px">'
            '<div data-build="0" style="display:flex; flex-direction:column; gap:10px">' + chip(NAVY, 'VTLR (ours): VTL + residual') + chip(NAVY, '+ head, no negatives', True) + '</div>'
            '<div class="fragment" data-build="4" data-fragment-index="4" style="display:flex; flex-direction:column; gap:22px">'
            + ''.join(f'<p class="ptl" style="font-weight:700; font-size:32px; line-height:42px">{t}</p>' for t in ('VTL reduces the problem without a second model.', 'Every method that solves more tasks than VTLR adds a second model.', 'Beyond the data, a learned distance is required.'))
            + '</div></div>')
    grid = ('<div style="flex:none; display:flex; flex-direction:column; gap:14px">'
            '<div style="display:flex; gap:36px; align-items:flex-start">' + pa + pb + '</div>'
            '<div style="display:flex; gap:36px; align-items:flex-start">' + pc + pd + '</div></div>')
    FIG4['html'] = grid
    S['takeaways'] = section('takeaways', 'Comparison with Learned Distances', '<div style="display:flex; gap:30px; align-items:flex-start">' + grid + side + '</div>')
    # ======================= 21 Dec declutter: six slides =======================
    # Slide 4 = method and results of VTL in one slide (the two mazes only; the other environments show no informative difference
    # and are named in the script and the notes). Slide 5 = the interaction with the residual predictor, one chart.
    # Slide 6 = VTLR against plain + QRL in every environment, the goals beyond the data, and the takeaways.
    del S['results']
    s, L = base(True)
    s.append(arrow(532, 62, 532, 107, TE, 4, 12))
    s.append(f'<path d="M374 210 V263 H419" fill="none" stroke="{TE}" stroke-width="3"/><polygon points="430,263 419,257 419,269" fill="{TE}"/>')
    s.append(f'<rect x="432" y="236" width="200" height="54" rx="10" fill="{WH}" stroke="{TE}" stroke-width="3"/>' + arrow(636, 263, 698, 263, TE, 3, 10))
    L += [lab(20, 150, 240, 'length 1, 2 or 3', TE, 700, 'center'), lab(462, 28, 140, 'length', TE, 700),
          lab(432, 248, 200, 'length head', TE, 700), lab(708, 248, 112, 'length', TE, 700, 'left')]
    ml = (f'<div{bld(0)} style="flex:none; width:820px; display:flex; flex-direction:column; gap:22px">'
          '<p class="ptl" style="font-weight:700">Training of the upper level</p>'
          + host(820, 300, [plain_layer(820, 300, ''.join(s), L, 'VTL: segments of length 1, 2 or 3 are encoded into one macro-action u. The length is a further input to the predictor P, and a length head predicts the length from the state and u.')])
          + f'<p class="eq" style="font-size:28px; line-height:38px">next = P(state, macro-action, <b style="color:{TE}">length</b>)</p>'
          f'<p class="axl" style="font-size:26px; line-height:34px; color:#000000">Plain: the length is fixed at 2.<br>VTL: the length is 1, 2 or 3. The length is trained to be<br>decodable from the latent state and action.</p></div>')
    mr1 = panel(395, 'Tasks solved',
                vbars(395, 380, [('AntMaze', [(35.1, OR, '35', None), (64.2, TE, '64', None)]), ('FourRoom', [(70.0, OR, '70', None), (88.7, TE, '89', None)])], 100, T, 60, 8,
                      'Tasks solved, plain then VTL: AntMaze 35% and 64%, FourRoom 70% and 89%.', 'tasks solved (%)', 'higher is better', xfs=24), None)
    mr2 = panel(395, 'Distance left after one plan',
                vbars(395, 380, [('AntMaze', [(83, OR, '83', None), (11, TE, '11', None)]), ('FourRoom', [(77, OR, '77', None), (8, TE, '8', None)])], 100, T, 60, 8,
                      'Share of the way to the goal left by the first plan, plain then VTL: AntMaze 83% and 11%, FourRoom 77% and 8%.', 'distance left (%)', 'lower is better', xfs=24), None)
    mr = (f'<div{bld(1)} style="flex:none; width:820px; display:flex; flex-direction:column; gap:14px">' + '<div style="display:flex; gap:18px; align-items:center">' + keys([(OR, 'plain'), (TE, 'VTL (ours)')]) + '</div>'
          + '<div style="display:flex; gap:30px; align-items:flex-start">' + mr2 + mr1 + '</div></div>')
    ans = (f'<p class="ptl fragment" data-build="2" data-fragment-index="2" style="font-weight:700; font-size:32px; line-height:40px; color:{OR}">'
           'Being able to take variable-length, mostly longer strides, is required for success.<br>This can coincide with escaping the plateau region.</p>')
    S['method'] = section('method', 'Method and Results: VTL', '<div style="display:flex; gap:40px; align-items:flex-start; margin-top:10px">' + ml + mr + '</div>' + ans)

    va = panel(1010, 'Tasks solved',
               vbars(1010, 520, [(g_.replace(', ', ',<br>'), [(a, OR, f'{a:.0f}', None), (b, TE, f'{b:.0f}', None), (c, '#8E6BBF', f'{c:.0f}', None), (d, NAVY, f'{d:.0f}', None)]) for g_, a, b, c, d in four], 100, T, 60, 8,
                     'Tasks solved by plain, VTL, the residual predictor and VTLR. AntMaze, normal goals: 42, 51, 51 and 73. AntMaze, far goals: 9, 5, 5 and 29. FourRoom, far goals: 1, 1, 24 and 68.',
                     'tasks solved (%)', 'training seed 42; mean of 3 planner seeds; higher is better'), 0,
               legend=[(OR, 'plain'), (TE, 'VTL'), ('#8E6BBF', 'residual'), (NAVY, 'VTLR (ours)')])
    # small drawing of the residual predictor: the predictor outputs the change, and the state is added back
    PU = '#8E6BBF'
    rs = (f'<circle cx="40" cy="190" r="20" fill="{K}"/>' + arrow(64, 190, 146, 190, G, 3, 11)
          + f'<rect x="150" y="145" width="200" height="90" rx="10" fill="{WH}" stroke="{K}" stroke-width="3"/>' + arrow(354, 190, 464, 190, G, 3, 11)
          + f'<circle cx="490" cy="190" r="22" fill="{WH}" stroke="{PU}" stroke-width="4"/><path d="M478 190 H502 M490 178 V202" fill="none" stroke="{PU}" stroke-width="4"/>'
          + f'<path d="M40 166 V70 H490" fill="none" stroke="{PU}" stroke-width="4"/>' + arrow(490, 70, 490, 164, PU, 4, 12)
          + arrow(514, 190, 556, 190, G, 3, 11) + f'<circle cx="580" cy="190" r="20" fill="{K}"/>')
    rL = [lab(0, 218, 80, 'state'), lab(150, 174, 200, 'predictor P', K, 700), lab(358, 150, 104, 'change', K, 400), lab(135, 30, 260, 'state is added back', PU, 700), lab(540, 218, 80, 'next')]
    vr = panel(620, 'Residual predictor',
               host(620, 260, [plain_layer(620, 260, rs, rL, 'Residual predictor: the predictor P takes the state and outputs the change in state. The state is added back to the change to give the next state.')])
               + '<p class="eq" style="font-size:28px; line-height:38px">next = state + P(state, &hellip;)</p>'
               + '<p class="axl" style="font-size:26px; line-height:34px; color:#000000">Plain: P outputs the next state.<br>Residual: P outputs the change in state.</p>', 0, gap=14)
    S['vtlr'] = section('vtlr', 'VTLR: VTL with the Residual Predictor', '<div style="display:flex; gap:50px; align-items:flex-start; margin-top:14px">' + va + vr + '</div>')

    ca = panel(1180, 'Normal goals',
               vbars(1180, 380, [(e, [(a, OR, f'{a:.0f}', None), (b, NAVY, f'{b:.0f}', None), (c, BLU, f'{c:.0f}', None)]) for e, a, b, c in envq], 100, T, 56, 8,
                     'Tasks solved at normal goals by plain, VTLR and plain with QRL. AntMaze 35, 70 and 82. FourRoom 67, 100 and 100. Push-T 37, 43 and 48. Scene 49, 47 and 45. Cube 45, 64 and 48.',
                     'tasks solved (%)', 'training seed 42 (AntMaze: 3 seeds); higher is better'), 0)
    cb = panel(360, 'Beyond the data',
               vbars(360, 380, [('AntMaze, 7 cells away', [(4.7, OR, '5', None), (5.3, NAVY, '5', None), (72.7, BLU, '73', None)])], 100, T, 56, 8,
                     'Tasks solved at goals seven cells away in AntMaze, beyond the length of the training trajectories: plain 5%, VTLR 5%, plain with QRL 73%.',
                     'tasks solved (%)', 'training seed 42'), 1)
    # The strip of Figure 7 of the summary: the difference per environment on one color gradient, the environments ordered by
    # their resemblance to real robot data (the arrow), and DROID below it (end distance, another unit).
    rows7 = [('AntMaze', '&minus;12.2', WH), ('FourRoom', '0.0', K), ('Push-T', '&minus;4.7', K), ('Scene', '+2.0', K), ('Cube', '+16.0', WH)]
    sv = (f'<defs><linearGradient id="gs7" x1="0" y1="0" x2="0" y2="1"><stop offset="0.08" stop-color="{BLU}"/><stop offset="0.3" stop-color="#E3E6EA"/>'
          f'<stop offset="0.5" stop-color="#B9CDF2"/><stop offset="0.7" stop-color="#CFE6E2"/><stop offset="0.92" stop-color="{TE}"/></linearGradient></defs>'
          '<rect x="200" y="34" width="170" height="250" fill="url(#gs7)"/><rect x="200" y="336" width="170" height="50" fill="#9CC7C1"/>'
          + arrow(40, 34, 40, 386, G, 3, 10))
    L7 = [rot(4, 210, 352, 'closer to real robot data'), lab(200, 2, 180, 'plain + QRL ahead', BLU, 400, 'left', extra='; white-space:nowrap'),
          lab(200, 288, 180, 'VTLR (ours) ahead', TE, 400, 'left', extra='; white-space:nowrap'),
          lab(56, 346, 134, 'DROID', K, 400, 'right'), lab(200, 344, 170, '+0.10', K, 700, 'center', fs=28, lh=34)]
    for r, (nm, val, fg) in enumerate(rows7):
        L7 += [lab(56, 44 + 50 * r, 134, nm, K, 400, 'right'), lab(200, 42 + 50 * r, 170, val, fg, 700, 'center', fs=28, lh=34)]
    strip = (host(380, 390, [plain_layer(380, 390, sv, L7, 'VTLR minus plain with QRL in tasks solved, in points, with the environments ordered from navigation toward real robot data. AntMaze minus 12.2, FourRoom 0.0, Push-T minus 4.7, Scene plus 2.0, Cube plus 16.0. Below: DROID, the end distance of plain with QRL minus that of VTLR, plus 0.10, which is within the noise between seeds.')])
             + '<p class="axl" style="text-align:center">points; DROID: end distance</p>')
    cs = panel(380, 'VTLR minus QRL', strip, 0, gap=6)
    tk = ''.join(f'<li>{t}</li>' for t in ('VTLR reduces the effect of the plateau without a second model.', 'QRL solves more tasks in AntMaze and Push-T, and VTLR solves more in Cube.', 'Closer to real robot data, VTLR closes the gap to QRL.'))
    S['takeaways'] = section('takeaways', 'Comparison with a Learned Distance',
                             '<div style="display:flex; gap:18px; align-items:center">' + keys([(OR, 'plain'), (NAVY, 'VTLR (ours)'), (BLU, 'plain + QRL (learned distance)')]) + '</div>'
                             + '<div style="display:flex; gap:80px; align-items:flex-start">' + ca + cs + '</div>'
                             + '<p class="ptl" style="font-weight:700; font-size:30px; line-height:40px; margin-top:10px">VTLR allows for the overcoming of the symptoms of the latent goal distance plateau without the use of a specialized auxiliary model, and seems to fare better than alternatives in environments that resemble real robot data.</p>')
    return S



DECK = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-19T15:00:00Z"}, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
        "title": "DL talk: Going the Distance: Remedying Near-Sightedness in World Models (six slides)", "cover": "title", "order": ORDER,
        "sections": {"s1": {"description": "Set-up, problem, motivation, method, results and takeaways: variable-length training of the upper level of H-JEPA with the length loss (VTL).", "start": "title"}},
        "faces": {}, "designSystems": []}

BASE = """* { margin: 0 } html, body { background: #555 }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate; margin-bottom: 8px }
aside { display: none !important } p, li, h2 { overflow-wrap: break-word }
.fragment { opacity: 1 !important; transition: none !important } .lhide { visibility: hidden !important }"""
LAYER = """* { margin: 0 } html, body { background: transparent !important }
section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative }
aside { display: none !important } p, li, h2 { overflow-wrap: break-word }
section { background: transparent !important } .fragment { opacity: 1 !important; transition: none !important } .lhide { visibility: hidden !important }"""

if __name__ == '__main__':
    pub, loc = build(False), build(True)
    json.dump(DECK, open(f'{ROOT}/project/deck.json', 'w'))
    open(f'{ROOT}/project/deck.css', 'w').write(CSS)
    for sid in ORDER:
        open(f'{ROOT}/project/slides/{sid}.html', 'w').write(pub[sid])
        open(f'{ROOT}/build/{sid}.html', 'w').write('<!doctype html><meta charset="utf-8"><style>' + LAYER.split('section { background')[0] + '</style><style>' + CSS + '</style><style>section { background: transparent !important } .fragment { opacity: 1 !important; transition: none !important } .lhide { visibility: hidden !important }</style><body>' + loc[sid] + '</body>')
    open(f'{ROOT}/build/preview.html', 'w').write('<!doctype html><meta charset="utf-8"><style>' + CSS + '</style><style>' + BASE + '</style><body>' + ''.join(loc[s] for s in ORDER) + '</body>')
    open(f'{ROOT}/build/fig4.html', 'w').write('<!doctype html><meta charset="utf-8"><style>' + CSS + '</style><style>' + BASE + '</style><body><section id="fig4" style="padding:24px; width:auto; height:auto; display:block"><div id="fig4grid" style="display:inline-block; padding:8px">' + FIG4['html'] + '</div></section></body>')
    for sid in ORDER:
        assert 'data:' not in pub[sid] and '<text' not in pub[sid] and 'file://' not in pub[sid]
        sizes = [int(x) for x in re.findall(r'font-size:(\d+)px', pub[sid])] or [24]; assert min(sizes) >= 24, (sid, min(sizes))
        print(sid, len(pub[sid]), 'bytes; builds', 1 + max(int(x) for x in re.findall(r'data-build="(\d+)"', pub[sid])), '; elements', len(re.findall(r'<(?!/)[a-z]', pub[sid])))
