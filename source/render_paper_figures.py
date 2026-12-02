import argparse
import json
import os
import re
import tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'tgames-visual-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle, FancyArrowPatch, PathPatch, Polygon
from matplotlib.path import Path as MPath
import numpy as np
INK = '#1E2433'
NAVY = '#26365E'
BLUE = '#0072B2'
ORANGE = '#D55E00'
GRAY = '#8A929D'
MUTED = '#5A6475'
DARKORANGE = '#A74600'
GOLD = '#F0E442'
SHADOW = '#C8D1DD'
LINE = '#D3DAE4'
FOG = '#E6EAF0'
W = 515.52
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 9, 'text.color': INK, 'mathtext.fontset': 'dejavusans', 'svg.fonttype': 'none', 'svg.hashsalt': 'tgames-pixel-hud-v1', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'hatch.linewidth': 0.45, 'savefig.transparent': False})
GLYPHS = {'supported': ['........', '.......w', '......ww', '.w...ww.', '.ww.ww..', '..www...', '...w....', '........'], 'violated': ['........', '.w....w.', '.ww..ww.', '..wwww..', '..wwww..', '.ww..ww.', '.w....w.', '........'], 'unknown': ['..wwww..', '.ww..ww.', '.....ww.', '....ww..', '...ww...', '........', '...ww...', '........'], 'na': ['........', '........', '........', '.wwwwww.', '.wwwwww.', '........', '........', '........']}
STATES = {'supported': (BLUE, '#5AA5D6', '#00578A', 'white', INK), 'violated': (ORANGE, '#EC8A56', '#9E4500', 'white', INK), 'unknown': (GRAY, '#B3B9C1', '#646C77', 'white', INK), 'na': ('#EEF1F5', 'white', '#D3DAE4', GRAY, GRAY)}
PAD = ['..kkkkkkkkk..', '.kgggggggggk.', 'kggkgggggbggk', 'kgkkkgggogbgk', 'kggkgggggoggk', 'kggggkkkggggk', '.kggk...kggk.', '..kk.....kk..']
SCROLL = ['kkkkkk...', 'kwwwwkk..', 'kwwwwkwk.', 'kwwwwkkkk', 'kwbbwwwwk', 'kwwwwwwwk', 'kwbbbbwwk', 'kwwwwwwwk', 'kwbbbwwwk', 'kwwwwwwwk', 'kkkkkkkkk']
COIN = ['..kkkk..', '.kyyyyk.', 'kywyydyk', 'kywyydyk', 'kyyyydyk', 'kyyyydyk', '.kyddyk.', '..kkkk..']
TROPHY = ['..kkkkkkk..', 'kkkfhfffkkk', 'k.kfhfffk.k', 'k.kfffffk.k', '.kkfffffkk.', '...kfffk...', '....kfk....', '....kfk....', '...kkkkk...', '...kfffk...', '..kkkkkkk..']
PLAY = ['k....', 'kk...', 'kkkk.', 'kkkkk', 'kkkk.', 'kk...', 'k....']
PENNANT = ['bb.....', 'bbbb...', 'bbbbbb.', 'bbbb...', 'bb.....']
CHECKER = ['k' * 10] + ['k' + ''.join(('k' if (c // 2 + r // 2) % 2 == 0 else 'w' for c in range(8))) + 'k' for r in range(6)] + ['k' * 10]
CURSOR = ['k....', 'kk...', 'kkk..', 'kk...', 'k....']
MORE = ['kkkkk', '.kkk.', '..k..']

def canvas(h):
    fig = plt.figure(figsize=(W / 72, h / 72), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(h, 0)
    ax.axis('off')
    return (fig, ax)

def txt(ax, x, y, s, size=9, weight='normal', ha='left', color=INK, va='center_baseline', z=8, **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, ha=ha, va=va, color=color, linespacing=1.15, zorder=z, **kw)

def width(ax, t):
    return t.get_window_extent(ax.figure.canvas.get_renderer()).width

def line(ax, x1, y1, x2, y2, color=LINE, lw=0.7, ls='-', z=2):
    return ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, solid_capstyle='butt', zorder=z)[0]

def rect(ax, x, y, w, h, fill='white', edge='none', lw=0, z=2, **kw):
    a = Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z, **kw)
    ax.add_patch(a)
    return a

def notch(ax, x, y, w, h, fill, edge='none', lw=0, c=2, z=1, **kw):
    pts = [(x + c, y), (x + w - c, y), (x + w - c, y + c), (x + w, y + c), (x + w, y + h - c), (x + w - c, y + h - c), (x + w - c, y + h), (x + c, y + h), (x + c, y + h - c), (x, y + h - c), (x, y + c), (x + c, y + c)]
    a = Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, linewidth=lw, joinstyle='miter', zorder=z, **kw)
    ax.add_patch(a)
    return a

def arrow(ax, x1, y1, x2, y2, color=INK, ls='-', lw=0.9, rad=0, z=5):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7, linewidth=lw, color=color, linestyle=ls, connectionstyle=f'arc3,rad={rad}', zorder=z)
    ax.add_patch(a)
    return a

def tint(c, a):
    return tuple((1 - a + a * v for v in colors.to_rgb(c)))

def pixels(ax, x, y, rows, pal, p=1.0, z=6):
    shapes = {}
    for r, row in enumerate(rows):
        c = 0
        while c < len(row):
            e = c
            while e < len(row) and row[e] == row[c]:
                e += 1
            if row[c] != '.':
                x0, y0, x1, y1 = (x + c * p, y + r * p, x + e * p, y + (r + 1) * p)
                shapes.setdefault(row[c], []).append([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
            c = e
    for ch, polys in shapes.items():
        verts = [v for poly in polys for v in poly]
        codes = [k for poly in polys for k in [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=pal[ch], edgecolor=pal[ch], lw=0.12, joinstyle='miter', zorder=z))

def block(ax, cx, cy, state, p=0.8, z=6):
    f, h, s, g, k = STATES[state]
    rows = []
    for r in range(12):
        row = ''
        for c in range(12):
            if r in (0, 11) and c in (0, 11):
                row += '.'
            elif r in (0, 11) or c in (0, 11):
                row += 'k'
            elif 2 <= r <= 9 and 2 <= c <= 9 and (GLYPHS[state][r - 2][c - 2] == 'w'):
                row += 'w'
            elif r == 1 or c == 1:
                row += 'h'
            elif r == 10 or c == 10:
                row += 's'
            else:
                row += 'f'
        rows.append(row)
    pixels(ax, cx - 6 * p, cy - 6 * p, rows, {'k': k, 'h': h, 's': s, 'f': f, 'w': g}, p, z)

def legend_block(ax, x, y, state, label, size=8.5):
    block(ax, x, y + 0.6, state)
    return txt(ax, x + 9, y, label, size)

def window(ax, x, y, w, h, title):
    notch(ax, x + 2.4, y + 2.4, w, h, SHADOW, c=2.4, z=0)
    notch(ax, x, y, w, h, 'white', INK, 0.9, c=2.4, z=1)
    t = txt(ax, x + 15, y, title, 9.5, 'bold', color='white', z=9)
    notch(ax, x + 8, y - 7.5, width(ax, t) + 14, 15, INK, c=1.8, z=8)

def dialog(ax, x, y, w, h):
    notch(ax, x, y, w, h, NAVY, INK, 0.9, c=2.4, z=2)
    notch(ax, x + 2.6, y + 2.6, w - 5.2, h - 5.2, 'none', 'white', 0.6, c=1.4, z=3)
    pixels(ax, x + w - 12, y + h - 9, MORE, {'k': GOLD}, 1, 4)

def tile(ax, x, y, state, s=8):
    fill, edge = {'prefix': (tint(BLUE, 0.45), BLUE), 'fog': (FOG, '#AEB6C2'), 'cut': (BLUE, INK), 'choice': ('white', BLUE), 'fail': (ORANGE, INK), 'event': (tint(BLUE, 0.25), BLUE)}[state]
    notch(ax, x, y, s, s, fill, edge, 0.7 if state in ('cut', 'choice', 'fail') else 0.55, c=1.2, z=4)
    if state in ('prefix', 'event', 'cut'):
        line(ax, x + 1.4, y + 1.5, x + s - 1.6, y + 1.5, 'white', 0.7, z=5)

def fog(ax, x, y, w, h):
    rect(ax, x, y, w, h, '#F4F6F9', z=3)
    rect(ax, x, y, w, h, 'none', '#D3D9E2', 0, z=3, hatch='/////')

def flag(ax, x, y0, y1, label=None, size=9):
    line(ax, x, y0, x, y1, BLUE, 1.3, z=6)
    pixels(ax, x + 0.65, y0, PENNANT, {'b': BLUE}, 1.0, 7)
    if label:
        txt(ax, x + 8.5, y0 + 2.5, label, size, color=BLUE)

def finish(ax, x, y0, y1):
    line(ax, x, y0, x, y1, INK, 1.0, z=6)
    pixels(ax, x + 0.5, y0, CHECKER, {'k': INK, 'w': 'white'}, 0.75, 7)

def hpbar(ax, x, y, w, h, parts, size=8.5):
    notch(ax, x - 1.4, y - 1.4, w + 2.8, h + 2.8, INK, c=1.4, z=3)
    cx = x
    for frac, c, label in parts:
        pw = w * frac
        rect(ax, cx, y, pw, h, c, z=4)
        rect(ax, cx, y, pw, h * 0.24, tint(c, 0.45) if c != 'white' else 'white', z=4)
        if cx > x:
            line(ax, cx, y, cx, y + h, 'white', 1.0, z=5)
        if label:
            txt(ax, cx + pw / 2, y + h / 2 + 0.8, label, size, ha='center')
        cx += pw

def xpbar(ax, x, y, w, h, v, color=BLUE):
    notch(ax, x - 1.4, y - 1.4, w + 2.8, h + 2.8, INK, c=1.4, z=3)
    rect(ax, x, y, w, h, FOG, z=4)
    rect(ax, x, y, w * v, h, color, z=4)
    rect(ax, x, y, w * v, h * 0.26, tint(color, 0.55), z=4)
    for k in range(1, 10):
        line(ax, x + w * k / 10, y, x + w * k / 10, y + h, 'white', 0.8, z=5)

def interval(ax, x0, x1, y, color, lw=1.8):
    line(ax, x0, y, x1, y, color, lw, z=5)
    for z in [x0, x1]:
        rect(ax, z - 0.9, y - 3.2, 1.8, 6.4, color, z=5)

def diamond(ax, x, y, color, p=0.9):
    pixels(ax, x - 3.5 * p, y - 3.5 * p, ['...k...', '..kfk..', '.kfffk.', 'kfffffk', '.kfffk.', '..kfk..', '...k...'], {'k': INK, 'f': color}, p, 7)

def square(ax, x, y, color, p=0.9):
    pixels(ax, x - 3 * p, y - 3 * p, ['kkkkkk', 'kffffk', 'kffffk', 'kffffk', 'kffffk', 'kkkkkk'], {'k': INK, 'f': color}, p, 7)

def coin(ax, x, y, empty=False, p=1.0):
    pal = {'k': GRAY, 'y': '#E3E7ED', 'w': 'white', 'd': '#C3CAD4'} if empty else {'k': INK, 'y': GOLD, 'w': 'white', 'd': '#C9B400'}
    pixels(ax, x, y, COIN, pal, p, 7)

def save(fig, path):
    fig.canvas.draw()
    bounds = fig.bbox
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        for text in ax.texts:
            bb = text.get_window_extent(renderer)
            if bb.x0 < bounds.x0 - 0.5 or bb.y0 < bounds.y0 - 0.5 or bb.x1 > bounds.x1 + 0.5 or (bb.y1 > bounds.y1 + 0.5):
                raise ValueError(f'Text extends beyond {path.name}: {text.get_text()}')
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ['svg', 'pdf', 'png']:
        meta = {'Date': None} if ext == 'svg' else {'CreationDate': None, 'ModDate': None} if ext == 'pdf' else {}
        fig.savefig(path.with_suffix('.' + ext), dpi=350, metadata=meta, facecolor='white', bbox_inches=None)
    p = path.with_suffix('.svg')
    p.write_text(re.sub('<!--.*?-->', '', p.read_text(encoding='utf-8'), flags=re.S), encoding='utf-8')
    plt.close(fig)

def overview(out):
    fig, ax = canvas(192)
    window(ax, 2, 8, 322, 120, '(a) Reconstruct the task')
    window(ax, 334, 8, 177, 120, '(b) Evaluate each property')
    pixels(ax, 12, 19, PAD, {'k': INK, 'g': '#D9E0EA', 'b': BLUE, 'o': ORANGE}, 1.0)
    txt(ax, 30, 23, 'Observed events', 9, 'bold')
    for i in range(6):
        tile(ax, 12 + i * 13, 31, 'prefix' if i % 2 == 0 else 'event', 9)
    arrow(ax, 12, 46, 89, 46, GRAY)
    txt(ax, 12, 54.5, 'Recorded order', 8.5, color=MUTED)
    pixels(ax, 12, 61, SCROLL, {'k': INK, 'w': 'white', 'b': BLUE}, 1.0)
    txt(ax, 26, 67, 'Historical source', 9, 'bold')
    dialog(ax, 12, 76, 92, 43)
    txt(ax, 20, 87.5, 'if condition:', 8.5, color='white', family='Liberation Mono')
    txt(ax, 28, 98.5, 'emit outcome', 8.5, color='white', family='Liberation Mono')
    txt(ax, 20, 109.5, 'revision R', 8.5, color='#A9C8EC', family='Liberation Mono')
    arrow(ax, 95, 35.5, 124, 35.5, BLUE)
    arrow(ax, 107, 98.5, 124, 98.5, GRAY, '--')
    notch(ax, 127, 18, 190, 104, '#F3F7FB', '#B9C6D6', 0.6, c=2, z=2)
    txt(ax, 135, 28.5, 'Task + evidence record', 9.5, 'bold')
    for x, s in [(135, 'Unit $u$'), (186, 'Target $Y$'), (245, 'Reference $R$')]:
        txt(ax, x, 41.5, s, 9)
    xs = [135 + i * 12.4 for i in range(14)]
    cut = xs[6] - 1.7
    fog(ax, cut, 65, 309 - cut, 16)
    for i, x in enumerate(xs):
        tile(ax, x, 68.75, 'prefix' if i < 6 else 'fog', 8.5)
    line(ax, xs[0], 61, cut - 1, 61, BLUE, 0.7)
    line(ax, xs[0], 58.5, xs[0], 63.5, BLUE, 0.7)
    txt(ax, (xs[0] + cut) / 2, 55.5, 'Permitted prefix', 8.5, ha='center')
    flag(ax, cut, 53.5, 84)
    txt(ax, cut, 90.5, '$\\tau$', 10, ha='center', color=BLUE)
    finish(ax, xs[11] + 4.25, 53, 68.75)
    notch(ax, xs[11], 68.75, 8.5, 8.5, 'none', INK, 0.8, c=1.2, z=5)
    txt(ax, xs[11] + 4.25, 90.5, '$t_Y$', 10, ha='center')
    tile(ax, 135, 99, 'prefix', 8.5)
    txt(ax, 148, 103.5, 'Candidate $y$', 9)
    notch(ax, 212, 96, 15, 15, 'white', INK, 0.8, c=1.8, z=5)
    txt(ax, 219.5, 103.8, '=', 10, 'bold', ha='center')
    arrow(ax, 200, 103.5, 210, 103.5, BLUE)
    arrow(ax, 241, 103.5, 229, 103.5, GRAY)
    txt(ax, 309, 103.5, 'Reference $y^*$', 9, ha='right')
    txt(ax, 135, 116.5, 'Evidence links', 8.5, color=MUTED)
    line(ax, 198, 116.5, 262, 116.5, GRAY, 0.9, '--')
    txt(ax, 280, 116.5, '$R$', 9.5, ha='center')
    arrow(ax, 318, 68, 333, 68, INK)
    rows = [('Availability', '$a(x)<\\tau$'), ('Prediction time', '$\\tau\\leq t_Y$'), ('Target agreement', '$y=y^*$'), ('Deployment', 'revision match')]
    for i, (name, pred) in enumerate(rows):
        y = 28 + i * 18
        if i % 2 == 0:
            rect(ax, 340, y - 8.5, 165, 17, '#F4F6FA', z=1.5)
        txt(ax, 345, y, name, 9)
        txt(ax, 501, y, pred, 9, ha='right', color=MUTED)
    for x, y, state, label in [(348, 101, 'supported', 'Supported'), (430, 101, 'violated', 'Violated'), (348, 117, 'unknown', 'Unknown'), (430, 117, 'na', 'N/A')]:
        legend_block(ax, x, y, state, label)
    window(ax, 2, 150, 266, 36, 'Execution comparison')
    txt(ax, 12, 170, 'Same evidence', 9, 'bold')
    arrow(ax, 79, 170, 89, 170, GRAY)
    for x, w, label in [(92, 48, 'Fixed core'), (144, 41, 'Pandera')]:
        notch(ax, x, 163.5, w, 13, '#F3F7FB', INK, 0.6, c=1.5, z=3)
        txt(ax, x + w / 2, 170, label, 8.5, ha='center')
    arrow(ax, 188, 170, 198, 170, GRAY)
    txt(ax, 204, 170, '=', 12, 'bold', ha='center')
    txt(ax, 212, 170, 'Same states', 9)
    window(ax, 276, 150, 152, 36, 'Experimental consequences')
    for i in range(5):
        tile(ax, 292 + i * 7.4, 165, 'prefix' if i < 3 else 'fog', 6)
    flag(ax, 314, 159.5, 174)
    txt(ax, 310, 180, 'Window', 8.5, ha='center')
    for r in range(3):
        for c in range(3):
            notch(ax, 346 + c * 5.4, 160 + r * 5.4, 4.4, 4.4, tint(BLUE, 0.45) if r * 3 + c not in (2, 6, 7) else FOG, BLUE if r * 3 + c not in (2, 6, 7) else '#AEB6C2', 0.5, c=0.8, z=4)
    txt(ax, 353.5, 180, 'Cohort', 8.5, ha='center')
    notch(ax, 384, 162.5, 8, 8, BLUE, INK, 0.7, c=1.2, z=4)
    notch(ax, 404, 162.5, 8, 8, ORANGE, INK, 0.7, c=1.2, z=4)
    txt(ax, 398, 166.5, '≠', 10, ha='center', color=DARKORANGE)
    txt(ax, 398, 180, 'Target', 8.5, ha='center')
    line(ax, 438, 162, 454, 162, INK, 0.9)
    txt(ax, 458, 162, 'Data flow', 8.5, color=MUTED)
    line(ax, 438, 177, 454, 177, GRAY, 0.9, '--')
    txt(ax, 458, 177, 'Source links', 8.5, color=MUTED)
    save(fig, out / 'fig00-protocol-overview')

def witnesses(out, e):
    j = e['jowilder_witness']['target']
    l = e['lakeland_witness']['episode']
    assert [int(j[k]) for k in ['checkpoint_position', 'trigger_position', 'first_feedback_position']] == [3, 174, 186]
    assert [l[k] for k in ['start', 'selection_money', 'selection_cost', 'first_buy_position']] == [26, 2150, 1000, 59]
    assert [int(j[k]) for k in ['question', 'first_candidate', 'first_append_feedback']] == [10, 1, 0]
    assert e['jowilder_witness']['replay']['candidate_answer'] == 'tunic.entry_teddytaken'
    assert j['feedback_command'].endswith('chap2_teddy_finale_0_fail')
    assert [(x['position'], x['flag']) for x in l['buys']] == [(59, 0), (61, 1)]
    assert [l[k] for k in ['selection_flag', 'label']] == [1, 0]
    units = e['lakeland_witness']['units']
    assert [units['affordability']['unit'][k] for k in ['cutoff', 'candidate_label', 'reference_label']] == [26, 1, 1]
    assert [units['placement']['unit'][k] for k in ['cutoff', 'candidate_label', 'reference_label']] == [27, None, None]
    fig, ax = canvas(150)
    window(ax, 2, 8, 252, 136, '(a) Jo Wilder: timing passes, labels differ')
    window(ax, 264, 8, 247, 136, '(b) Lakeland: two meanings of success')
    dialog(ax, 12, 19, 232, 32)
    txt(ax, 21, 29, 'Accepted choice: entry_teddytaken', 9, color='white')
    txt(ax, 21, 42, 'Failure command: …teddy_finale_0_fail', 9, color='white')
    xs = [16 + i * 11.3 for i in range(20)]
    cut = xs[3] - 1.65
    fog(ax, cut, 66, xs[-1] + 8 - cut, 16)
    special = {2: 'cut', 11: 'choice', 18: 'fail'}
    for i, x in enumerate(xs):
        tile(ax, x, 70, special.get(i, 'prefix' if i < 3 else 'fog'))
    flag(ax, cut, 56, 86, '$\\tau=4$')
    for i, label in [(2, 'Checkpoint 3'), (11, 'Choice 174'), (18, 'Failure 186')]:
        txt(ax, xs[i] + 4, 93, label, 9, ha='center')
    arrow(ax, xs[11] + 2, 99, 92, 110, BLUE)
    arrow(ax, xs[18] + 2, 99, 206, 110, ORANGE)
    txt(ax, 78, 117, 'Candidate 1', 10, 'bold', ha='center', color=BLUE)
    txt(ax, 143, 117, '$\\neq$', 13, ha='center', color=DARKORANGE)
    txt(ax, 206, 117, 'Reference 0', 10, 'bold', ha='center', color=DARKORANGE)
    for x, state, label in [(18, 'supported', 'Timing'), (90, 'violated', 'Target'), (158, 'unknown', 'Deployment')]:
        legend_block(ax, x, 135, state, label)
    dialog(ax, 274, 19, 227, 32)
    coin(ax, 282, 25, p=1.0)
    txt(ax, 295, 29, 'Selection: money ≥ cost', 9, color='white')
    txt(ax, 283, 42, '2,150 ≥ 1,000  →  affordability = 1', 9, color='white')
    xs = [280 + i * 11.3 for i in range(19)]
    cut = xs[3] - 1.65
    fog(ax, cut, 66, xs[-1] + 8 - cut, 16)
    for i, x in enumerate(xs):
        if i not in (2, 12, 17):
            tile(ax, x, 70, 'prefix' if i < 3 else 'fog')
    for i, state in [(2, 'supported'), (12, 'violated'), (17, 'supported')]:
        block(ax, xs[i] + 4, 74, state)
    flag(ax, cut, 56, 86, '$\\tau=27$')
    for i, label in [(2, 'Selection 26'), (12, 'Invalid 59'), (17, 'Valid 61')]:
        txt(ax, xs[i] + 4, 93, label, 9, ha='center')
    txt(ax, 282, 115, 'Affordability:', 9)
    txt(ax, 343, 115, '1 = 1', 10, 'bold')
    block(ax, 378, 115.6, 'supported')
    txt(ax, 398, 115, 'Placement:', 9)
    txt(ax, 449, 115, '0 vs ?', 10, 'bold')
    block(ax, 490, 115.6, 'unknown')
    txt(ax, 282, 135, 'Recorded flag vs independent reference', 8.5, color=MUTED)
    save(fig, out / 'fig04-evidence-traces')

def timing(out, d, e):
    j = d['jowilder']
    fig, ax = canvas(160)
    window(ax, 2, 8, 276, 146, '(a) Separate audit properties')
    window(ax, 286, 8, 225, 146, '(b) Where the prediction gap occurs')
    txt(ax, 12, 26, f"{j['n']:,} checkpoint units; counts and shares within each property", 8.5, color=MUTED)
    headers = [('supported', 'Supported', BLUE), ('violated', 'Violated', DARKORANGE), ('unknown', 'Unknown', MUTED)]
    fills = {'supported': BLUE, 'violated': ORANGE, 'unknown': GRAY}
    for k, (state, label, c) in enumerate(headers):
        t0 = txt(ax, 0, 0, label, 8.5, 'bold')
        lw = width(ax, t0)
        t0.remove()
        x0 = 72 + k * 67 + 32 - (lw + 14) / 2
        block(ax, x0 + 4.8, 41.6, state)
        txt(ax, x0 + 14, 41, label, 8.5, 'bold', color=c)
    labels = ['Feature\navailability', 'Pre-feedback\ntiming', 'Target\nagreement', 'Deployment\nbinding']
    for i, (key, counts) in enumerate(j['checks'].items()):
        y = 52 + i * 25
        txt(ax, 12, y + 10.5, labels[i], 8.5)
        for k, (state, label, c) in enumerate(headers):
            n = counts.get(label.lower(), 0)
            p = n / j['n']
            x = 72 + k * 67
            notch(ax, x, y, 64, 21, tint(fills[state], 0.06 + 0.44 * p) if n else 'white', '#AEB8C6', 0.6, c=2, z=2)
            if n:
                line(ax, x + 2, y + 1.6, x + 62, y + 1.6, tint(fills[state], 0.03 + 0.22 * p), 0.9, z=3)
            if n:
                txt(ax, x + 31, y + 11, f'{n:,}', 9, 'bold', ha='right')
                txt(ax, x + 35, y + 11, f'{100 * p:.1f}%', 8.5)
            else:
                txt(ax, x + 32, y + 11, '0', 9, ha='center', color=MUTED)
    xlo, xhi = (382, 500)
    mapx = lambda v: xlo + (v + 0.004) / 0.047 * (xhi - xlo)
    overall = j['primary_contrast']
    rows = [('All targets', sum((r['changed_windows'] for r in e['chapters'])), sum((r['rows'] for r in e['chapters'])), overall['primary_difference'], *overall['joint_percentile95'])]
    rows += [('Level ' + r['group'][5:], r['changed_windows'], r['rows'], r['difference'], r['ci_low'], r['ci_high']) for r in e['chapters']]
    for i, (name, changed, n, v, lo, hi) in enumerate(rows):
        y = 47 + i * 23.5
        c = INK if i == 0 else ORANGE if i == 1 else BLUE
        if i == 1:
            notch(ax, 292, y - 12.5, 213, 25, tint(ORANGE, 0.09), c=2, z=1.5)
            pixels(ax, 294, y - 6.5, CURSOR, {'k': DARKORANGE}, 1.0)
        txt(ax, 302, y - 4.5, name, 9, 'bold' if i < 2 else 'normal')
        txt(ax, 302, y + 6.5, f'{changed:,} / {n:,}', 8.5, color=MUTED)
        interval(ax, mapx(lo), mapx(hi), y + 2, c)
        (diamond if i == 0 else square)(ax, mapx(v), y + 2, c if i else INK)
        right = mapx(hi) + 44 <= xhi
        txt(ax, mapx(hi) + 4 if right else mapx(lo) - 4, y + 2, f'{v:+.5f}'.replace('-', '−'), 8.5, ha='left' if right else 'right', color=DARKORANGE if c == ORANGE else c)
    line(ax, mapx(0), 33, mapx(0), 122, GRAY, 0.7, '--')
    line(ax, xlo, 125, xhi, 125, INK, 0.8)
    for v in [0, 0.02, 0.04]:
        rect(ax, mapx(v) - 0.6, 125, 1.2, 3.5, INK, z=3)
        txt(ax, mapx(v), 134, f'{v:.2f}', 8.5, ha='center')
    txt(ax, (xlo + xhi) / 2, 146, 'Δ Brier (capped − checkpoint)', 8.5, ha='center')
    txt(ax, 296, 26, 'Changed / evaluated windows', 8.5, color=MUTED)
    save(fig, out / 'fig01-timing-and-prediction')

def aqualab(out, d):
    a = d['aqualab']
    fig, ax = canvas(160)
    window(ax, 2, 8, 258, 146, '(a) June cohort composition')
    window(ax, 270, 8, 241, 146, '(b) Rejection can precede completion')
    palette = [tint(ORANGE, 0.55), tint(BLUE, 0.45), tint(GRAY, 0.4)]
    for i, (key, name) in enumerate([('old', 'Original'), ('restored', 'Restored')]):
        r = a['june_cohorts'][key]
        y = 26 + 31 * i
        txt(ax, 12, y, f"{name}  ·  {r['episodes']:,} segments", 9, 'bold')
        hpbar(ax, 13, y + 6.5, 234, 13, [(r[k] / r['episodes'], c, f"{100 * r[k] / r['episodes']:.1f}%") for k, c in zip(['rejection', 'completion', 'unresolved'], palette)])
    for x, label, c in [(12, 'Rejection', palette[0]), (90, 'Completion', palette[1]), (176, 'Unresolved', palette[2])]:
        notch(ax, x, 87, 8, 8, c, INK, 0.6, c=1.2, z=4)
        txt(ax, x + 12, 91, label, 8.5)
    delta = a['june_difference']
    lo, hi = delta['percentile95']
    pt = delta['point']
    mp = lambda v: 28 + v / 8 * 206
    txt(ax, 12, 105, f'Rejection difference: +{100 * pt:.2f} pp', 9, 'bold')
    line(ax, mp(0), 118.5, mp(8), 118.5, LINE, 0.8)
    interval(ax, mp(lo * 100), mp(hi * 100), 118.5, ORANGE, 2.0)
    diamond(ax, mp(pt * 100), 118.5, ORANGE)
    for v in [0, 2, 4, 6, 8]:
        rect(ax, mp(v) - 0.5, 123.5, 1, 3, GRAY, z=3)
        txt(ax, mp(v), 133, str(v), 8.5, ha='center')
    txt(ax, 12, 144.5, 'Restored − original (pp)', 8.5)
    txt(ax, 250, 144.5, f'95% interval [{100 * lo:.2f}, {100 * hi:.2f}]', 8.5, ha='right', color=MUTED)
    notch(ax, 280, 21, 12, 12, 'white', INK, 0.8, c=1.6, z=4)
    pixels(ax, 284, 23.5, PLAY, {'k': INK}, 1.0)
    txt(ax, 297, 27.5, 'Begin', 9)
    block(ax, 366, 27.6, 'violated')
    txt(ax, 374, 27.5, 'Reject', 9)
    pixels(ax, 442, 21.5, TROPHY, {'k': INK, 'f': BLUE, 'h': '#8CC2E6'}, 1.1)
    txt(ax, 457, 27.5, 'Complete', 9)
    arrow(ax, 325, 27.5, 357, 27.5, GRAY)
    arrow(ax, 404, 27.5, 437, 27.5, GRAY)
    line(ax, 366, 37, 449, 37, MUTED, 0.6)
    line(ax, 366, 34, 366, 37, MUTED, 0.6)
    line(ax, 449, 34, 449, 37, MUTED, 0.6)
    txt(ax, 407.5, 46, 'Same segment', 8.5, ha='center', color=MUTED)
    x0, x1 = (372, 499)
    for i, (month, r) in enumerate(a['feedback'].items()):
        y = 68 + i * 22
        v = r['later_completion'] / r['first_rejection']
        txt(ax, 280, y, {'202605': 'May', '202606': 'June', '202608': 'August'}[month], 9, 'bold')
        txt(ax, 320, y, f"{r['later_completion']:,} / {r['first_rejection']:,}", 8.5, color=MUTED)
        xpbar(ax, x0, y - 5.5, x1 - x0, 11, v)
        txt(ax, x0 + (x1 - x0) * v - 2.5, y, f'{100 * v:.1f}%', 8.5, 'bold', ha='right', color='white', z=9, bbox={'facecolor': BLUE, 'edgecolor': 'none', 'pad': 0.3})
    for v in [0, 0.5, 1]:
        rect(ax, x0 + (x1 - x0) * v - 0.5, 124, 1, 3, GRAY, z=3)
        txt(ax, x0 + (x1 - x0) * v, 134, str(int(v * 100)), 8.5, ha='center')
    txt(ax, 499, 146, 'Later completion after first rejection (%)', 8.5, ha='right')
    save(fig, out / 'fig02-aqualab-cohorts-and-feedback')

def ribbon(ax, x0, x1, y0, y1, h, color):
    dx = (x1 - x0) * 0.48
    verts = [(x0, y0), (x0 + dx, y0), (x1 - dx, y1), (x1, y1), (x1, y1 + h), (x1 - dx, y1 + h), (x0 + dx, y0 + h), (x0, y0 + h), (x0, y0)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    p = PathPatch(MPath(verts, codes), facecolor=color, edgecolor='none', lw=0, zorder=3)
    ax.add_patch(p)

def pillar(ax, x, y, h):
    rect(ax, x - 3.5, y, 7, h, '#3B465C', z=5)
    if h > 6:
        for k, yy in enumerate(np.arange(y + 4.5, y + h - 0.5, 4.5)):
            line(ax, x - 3.5, yy, x + 3.5, yy, '#6F7B91', 0.45, z=6)
            xx = x if k % 2 else x - 1.75
            line(ax, xx, yy - 4.5, xx, yy, '#6F7B91', 0.45, z=6)

def lakeland(out, d):
    l = d['lakeland']
    m = l['metrics']
    mat = np.array(l['paired_matrix'])
    n = int(mat.sum())
    fig, ax = canvas(166)
    window(ax, 2, 8, 300, 152, '(a) Affordability vs placement validity')
    window(ax, 312, 8, 199, 152, '(b) Coverage and later placement')
    txt(ax, 12, 26, f'{n:,} segments with both flags observed', 9, color=MUTED)
    top = 40
    scale = 70 / n
    gap = 14
    x0 = 110
    x1 = 196
    sufficient = int(mat[1].sum())
    insufficient = int(mat[0].sum())
    valid = int(mat[:, 1].sum())
    invalid = int(mat[:, 0].sum())
    left1 = top
    left0 = top + sufficient * scale + gap
    right1 = top
    right0 = top + valid * scale + gap
    ribbon(ax, x0, x1, left1, right1, mat[1, 1] * scale, tint(BLUE, 0.55))
    ribbon(ax, x0, x1, left1 + mat[1, 1] * scale, right0, mat[1, 0] * scale, ORANGE)
    ribbon(ax, x0, x1, left0, right1 + mat[1, 1] * scale, mat[0, 1] * scale, ORANGE)
    ribbon(ax, x0, x1, left0 + mat[0, 1] * scale, right0 + mat[1, 0] * scale, mat[0, 0] * scale, tint(BLUE, 0.55))
    for x, ys, heights in [(x0, [left1, left0], [sufficient * scale, insufficient * scale]), (x1, [right1, right0], [valid * scale, invalid * scale])]:
        for y, h in zip(ys, heights):
            pillar(ax, x, y, h)
    coin(ax, 12, 44)
    txt(ax, 24, 43, f'Funds sufficient\n{sufficient:,}', 9, va='top')
    block(ax, 290, 48.5, 'supported')
    txt(ax, 282, 43, f'Placement valid\n{valid:,}', 9, ha='right', va='top')
    txt(ax, 153, 73, f'{mat[1, 1]:,}\nboth flags = 1', 10, 'bold', ha='center')
    coin(ax, 12, left0 - 5, empty=True)
    txt(ax, 24, left0 - 6, f'Funds insufficient\n{insufficient:,}', 9, va='top')
    block(ax, 290, right0 - 0.5, 'violated')
    txt(ax, 282, right0 - 6, f'Placement invalid\n{invalid:,}', 9, ha='right', va='top')
    txt(ax, 127, 138, f'{mat[1, 0]:,}', 9, 'bold', color=DARKORANGE, ha='center')
    line(ax, 127, 132, 127, 115, ORANGE, 0.6, z=4)
    txt(ax, 180, 138, f'{mat[0, 1]:,}', 9, 'bold', color=DARKORANGE, ha='center')
    line(ax, 180, 132, 180, 113, ORANGE, 0.6, z=4)
    txt(ax, 153, 138, f'{mat[0, 0]:,}', 8.5, color=BLUE, ha='center')
    line(ax, 153, 132, 153, 126.5, BLUE, 0.6, z=4)
    txt(ax, 12, 152, f"{m['selection_flag_differs_from_placement']:,} unequal flags / {n:,} = {100 * m['selection_flag_differs_from_placement'] / n:.2f}%", 9, 'bold', color=DARKORANGE)
    txt(ax, 322, 26, f"All {m['units']:,} selection segments", 9, color=MUTED)
    hpbar(ax, 323, 35, 177, 12, [(m[k] / m['units'], c, None) for k, c in [('positive', BLUE), ('negative', ORANGE), ('unresolved', GRAY)]])
    for i, (label, k, state) in enumerate([('Valid', 'positive', 'supported'), ('Invalid', 'negative', 'violated'), ('Unresolved', 'unresolved', 'unknown')]):
        y = 62 + i * 16
        block(ax, 328, y + 0.6, state)
        txt(ax, 338, y, label, 9)
        txt(ax, 456, y, f'{m[k]:,}', 9, ha='right')
        txt(ax, 500, y, f"{100 * m[k] / m['units']:.1f}%", 8.5, ha='right', color=MUTED)
    line(ax, 322, 103, 501, 103, LINE, 0.8)
    txt(ax, 322, 114, 'After a first invalid placement', 9, 'bold')
    v = m['rejected_then_valid'] / m['negative']
    txt(ax, 322, 128, f"{m['rejected_then_valid']:,} / {m['negative']:,} = {100 * v:.1f}%", 10, 'bold', color=BLUE)
    xpbar(ax, 323, 135, 177, 10, v)
    txt(ax, 322, 153, 'Later valid', 8.5, color=BLUE)
    txt(ax, 500, 153, 'No later valid', 8.5, ha='right', color=MUTED)
    save(fig, out / 'fig03-lakeland-target-semantics')

def render(data, evidence, output):
    out = output / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    overview(out)
    witnesses(out, evidence)
    timing(out, data, evidence)
    aqualab(out, data)
    lakeland(out, data)
    print(json.dumps({'figures': 5, 'formats': ['pdf', 'svg', 'png'], 'font': 'Liberation Sans', 'minimum_label_pt': 8.5}))
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=root / 'build/publication/figure-data.json')
    p.add_argument('--evidence', type=Path, default=root / 'build/latex/revision-evidence-check.json')
    p.add_argument('--output', type=Path, default=root / 'assets')
    a = p.parse_args()
    render(json.loads(a.data.read_text(encoding='utf-8')), json.loads(a.evidence.read_text(encoding='utf-8')), a.output)
