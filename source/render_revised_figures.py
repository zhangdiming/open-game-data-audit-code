from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import cairo
import gi
gi.require_version('Pango', '1.0')
gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango, PangoCairo
WIDTH_PT = 515.52
SERIF = 'Liberation Serif'
MONO = 'Liberation Mono'
INK = '#111827'
SUBINK = '#334155'
MUTED = '#64748B'
FAINT = '#94A3B8'
BORDER = '#CBD5E1'
RULE = '#E2E8F0'
GRID = '#E8ECF2'
PANEL_HDR = '#F1F5F9'
CARD_BG = '#F8FAFC'
BLUE = '#0072B2'
BLUE_DARK = '#004F7C'
BLUE_LIGHT = '#DCEBF5'
BLUE_SOFT = '#EEF6FB'
ORANGE = '#D55E00'
ORANGE_DARK = '#9A4000'
ORANGE_LIGHT = '#FADEC9'
ORANGE_SOFT = '#FDF3EB'
SLATE = '#5B6B7F'
SLATE_DARK = '#3E4C5E'
SLATE_LIGHT = '#E2E8F0'
SLATE_SOFT = '#F1F5F9'
NA_GRAY = '#94A3B8'
NA_LIGHT = '#F1F5F9'

def sub_mk(txt: str, base_pt: float=8.5, italic: bool=True) -> str:
    sz = int(round(base_pt * 0.7 * Pango.SCALE))
    rise = -int(round(base_pt * 0.22 * Pango.SCALE))
    inner = f'<i>{txt}</i>' if italic else txt
    return f'<span size="{sz}" rise="{rise}">{inner}</span>'

def sup_mk(txt: str, base_pt: float=8.5, italic: bool=False) -> str:
    sz = int(round(base_pt * 0.72 * Pango.SCALE))
    rise = int(round(base_pt * 0.28 * Pango.SCALE))
    inner = f'<i>{txt}</i>' if italic else txt
    return f'<span size="{sz}" rise="{rise}">{inner}</span>'

def hex_rgb(color: str) -> tuple[float, float, float]:
    c = color.lstrip('#')
    return (int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0)

def blend(hex_color: str, alpha_on_white: float) -> str:
    r, g, b = hex_rgb(hex_color)
    nr = int(round((alpha_on_white * r + (1.0 - alpha_on_white) * 1.0) * 255))
    ng = int(round((alpha_on_white * g + (1.0 - alpha_on_white) * 1.0) * 255))
    nb = int(round((alpha_on_white * b + (1.0 - alpha_on_white) * 1.0) * 255))
    return f'#{nr:02X}{ng:02X}{nb:02X}'

class Canvas:

    def __init__(self, ctx: cairo.Context, width: float, height: float) -> None:
        self.ctx = ctx
        self.w = width
        self.h = height
        self.rect(0, 0, width, height, fill='#FFFFFF')

    def set_color(self, color: str, alpha: float=1.0) -> None:
        r, g, b = hex_rgb(color)
        if alpha < 1.0:
            self.ctx.set_source_rgba(r, g, b, alpha)
        else:
            self.ctx.set_source_rgb(r, g, b)

    def rect(self, x: float, y: float, w: float, h: float, fill: str | None=None, stroke: str | None=None, lw: float=0.75, radius: float=0.0, dash: tuple[float, ...] | None=None) -> None:
        c = self.ctx
        c.new_path()
        if radius > 0:
            r = min(radius, w / 2.0, h / 2.0)
            c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
            c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
            c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
            c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
            c.close_path()
        else:
            c.rectangle(x, y, w, h)
        if fill is not None:
            self.set_color(fill)
            if stroke is not None:
                c.fill_preserve()
            else:
                c.fill()
        if stroke is not None:
            self.set_color(stroke)
            c.set_line_width(lw)
            c.set_dash(list(dash) if dash else [])
            c.stroke()
            c.set_dash([])

    def top_rounded_rect(self, x: float, y: float, w: float, h: float, radius: float, fill: str) -> None:
        c = self.ctx
        r = min(radius, w / 2.0, h)
        c.new_path()
        c.move_to(x, y + h)
        c.line_to(x, y + r)
        c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        c.line_to(x + w - r, y)
        c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        c.line_to(x + w, y + h)
        c.close_path()
        self.set_color(fill)
        c.fill()

    def panel(self, x: float, y: float, w: float, h: float, title: str) -> None:
        hdr_h = 19.0
        self.rect(x, y, w, h, fill='#FFFFFF', stroke=BORDER, lw=0.8, radius=3.5)
        self.top_rounded_rect(x + 0.4, y + 0.4, w - 0.8, hdr_h, 3.1, PANEL_HDR)
        self.line(x, y + hdr_h, x + w, y + hdr_h, color=BORDER, lw=0.7)
        self.rect(x + 0.4, y + 3.8, 2.4, hdr_h - 7.2, fill=BLUE_DARK, radius=1.0)
        self.text(x + 9.0, y + hdr_h / 2.0, title, size=9.5, weight='bold', color=INK, va='center')

    def line(self, x0: float, y0: float, x1: float, y1: float, color: str=INK, lw: float=0.8, dash: tuple[float, ...] | None=None, cap: cairo.LineCap=cairo.LINE_CAP_BUTT) -> None:
        c = self.ctx
        c.save()
        self.set_color(color)
        c.set_line_width(lw)
        c.set_line_cap(cap)
        if dash:
            c.set_dash(list(dash))
        c.move_to(x0, y0)
        c.line_to(x1, y1)
        c.stroke()
        c.restore()

    def arrow(self, x0: float, y0: float, x1: float, y1: float, color: str=SUBINK, lw: float=0.9, dash: tuple[float, ...] | None=None, head_len: float=5.2, head_w: float=2.6) -> None:
        dx, dy = (x1 - x0, y1 - y0)
        dist = math.hypot(dx, dy)
        if dist < 1e-06:
            return
        ux, uy = (dx / dist, dy / dist)
        sx1 = x1 - ux * (head_len * 0.72)
        sy1 = y1 - uy * (head_len * 0.72)
        self.line(x0, y0, sx1, sy1, color=color, lw=lw, dash=dash)
        c = self.ctx
        c.save()
        self.set_color(color)
        px, py = (-uy, ux)
        bx, by = (x1 - ux * head_len, y1 - uy * head_len)
        c.new_path()
        c.move_to(x1, y1)
        c.line_to(bx + px * head_w, by + py * head_w)
        c.line_to(bx - px * head_w, by - py * head_w)
        c.close_path()
        c.fill()
        c.restore()

    def hatch_rect(self, x: float, y: float, w: float, h: float, bg: str='#F5F7FA', stripe: str='#E2E8F0', step: float=6.0, radius: float=2.0) -> None:
        c = self.ctx
        self.rect(x, y, w, h, fill=bg, radius=radius)
        c.save()
        if radius > 0:
            r = min(radius, w / 2.0, h / 2.0)
            c.new_path()
            c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
            c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
            c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
            c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
            c.close_path()
        else:
            c.rectangle(x, y, w, h)
        c.clip()
        self.set_color(stripe)
        c.set_line_width(0.6)
        t = -h
        while t < w + h:
            c.move_to(x + t, y + h)
            c.line_to(x + t + h, y)
            t += step
        c.stroke()
        c.restore()

    def _make_layout(self, content: str, size: float, weight: str='normal', style: str='normal', family: str=SERIF, markup: bool=False, line_spacing: float=1.08, align: str='left') -> tuple[Pango.Layout, float, float]:
        layout = PangoCairo.create_layout(self.ctx)
        desc = Pango.FontDescription()
        desc.set_family(family)
        PangoCairo.context_set_resolution(layout.get_context(), 72.0)
        desc.set_size(int(round(size * Pango.SCALE)))
        desc.set_weight(Pango.Weight.BOLD if weight == 'bold' else Pango.Weight.NORMAL)
        desc.set_style(Pango.Style.ITALIC if style == 'italic' else Pango.Style.NORMAL)
        layout.set_font_description(desc)
        layout.set_spacing(int(round((line_spacing - 1.0) * size * Pango.SCALE)))
        if align == 'center':
            layout.set_alignment(Pango.Alignment.CENTER)
        elif align == 'right':
            layout.set_alignment(Pango.Alignment.RIGHT)
        else:
            layout.set_alignment(Pango.Alignment.LEFT)
        if markup:
            layout.set_markup(content, -1)
        else:
            layout.set_text(content, -1)
        _, logical = layout.get_extents()
        return (layout, logical.width / Pango.SCALE, logical.height / Pango.SCALE)

    def measure(self, content: str, size: float=8.5, weight: str='normal', style: str='normal', family: str=SERIF, markup: bool=False) -> tuple[float, float]:
        _, w, h = self._make_layout(content, size, weight, style, family, markup)
        return (w, h)

    def text(self, x: float, y: float, content: str, size: float=8.5, weight: str='normal', style: str='normal', color: str=INK, ha: str='left', va: str='center', family: str=SERIF, markup: bool=False, line_spacing: float=1.08) -> tuple[float, float]:
        layout, w, h = self._make_layout(content, size, weight, style, family, markup, line_spacing, align=ha)
        tx = x if ha == 'left' else x - w / 2.0 if ha == 'center' else x - w
        ty = y if va == 'top' else y - h / 2.0 if va == 'center' else y - h
        self.ctx.save()
        self.set_color(color)
        self.ctx.move_to(tx, ty)
        PangoCairo.show_layout(self.ctx, layout)
        self.ctx.restore()
        return (w, h)

    def badge(self, cx: float, cy: float, state: str, size: float=10.5) -> None:
        r = size / 2.0
        c = self.ctx
        c.save()
        if state == 'supported':
            c.new_path()
            c.arc(cx, cy, r, 0, 2 * math.pi)
            self.set_color(BLUE)
            c.fill_preserve()
            self.set_color(BLUE_DARK)
            c.set_line_width(0.7)
            c.stroke()
            self.set_color('#FFFFFF')
            c.set_line_width(1.35)
            c.set_line_cap(cairo.LINE_CAP_ROUND)
            c.set_line_join(cairo.LINE_JOIN_ROUND)
            c.move_to(cx - r * 0.44, cy + r * 0.04)
            c.line_to(cx - r * 0.12, cy + r * 0.38)
            c.line_to(cx + r * 0.46, cy - r * 0.34)
            c.stroke()
        elif state == 'violated':
            self.rect(cx - r, cy - r, size, size, fill=ORANGE, stroke=ORANGE_DARK, lw=0.7, radius=2.0)
            self.set_color('#FFFFFF')
            c.set_line_width(1.35)
            c.set_line_cap(cairo.LINE_CAP_ROUND)
            d = r * 0.38
            c.move_to(cx - d, cy - d)
            c.line_to(cx + d, cy + d)
            c.move_to(cx - d, cy + d)
            c.line_to(cx + d, cy - d)
            c.stroke()
        elif state == 'unknown':
            self.rect(cx - r, cy - r, size, size, fill=SLATE_LIGHT, stroke=SLATE_DARK, lw=0.8, radius=2.0)
            self.text(cx, cy, '?', size=7.8, weight='bold', color=SLATE_DARK, ha='center', va='center')
        elif state == 'na':
            self.rect(cx - r, cy - r, size, size, fill=NA_LIGHT, stroke=NA_GRAY, lw=0.75, radius=2.0)
            self.line(cx - r * 0.42, cy, cx + r * 0.42, cy, color=SLATE_DARK, lw=1.2, cap=cairo.LINE_CAP_ROUND)
        c.restore()

    def diamond(self, cx: float, cy: float, r: float, fill: str, stroke: str, lw: float=0.85) -> None:
        c = self.ctx
        c.save()
        c.new_path()
        c.move_to(cx, cy - r)
        c.line_to(cx + r, cy)
        c.line_to(cx, cy + r)
        c.line_to(cx - r, cy)
        c.close_path()
        self.set_color(fill)
        c.fill_preserve()
        self.set_color(stroke)
        c.set_line_width(lw)
        c.stroke()
        c.restore()

    def circle(self, cx: float, cy: float, r: float, fill: str, stroke: str, lw: float=0.85) -> None:
        c = self.ctx
        c.save()
        c.new_path()
        c.arc(cx, cy, r, 0, 2 * math.pi)
        self.set_color(fill)
        c.fill_preserve()
        self.set_color(stroke)
        c.set_line_width(lw)
        c.stroke()
        c.restore()

    def ribbon(self, x0: float, x1: float, y0: float, y1: float, h: float, fill: str, alpha: float=0.82, stroke: str | None=None, lw: float=0.4) -> None:
        c = self.ctx
        dx = (x1 - x0) * 0.46
        c.save()
        c.new_path()
        c.move_to(x0, y0)
        c.curve_to(x0 + dx, y0, x1 - dx, y1, x1, y1)
        c.line_to(x1, y1 + h)
        c.curve_to(x1 - dx, y1 + h, x0 + dx, y0 + h, x0, y0 + h)
        c.close_path()
        self.set_color(fill, alpha=alpha)
        if stroke:
            c.fill_preserve()
            self.set_color(stroke, alpha=min(1.0, alpha + 0.12))
            c.set_line_width(lw)
            c.stroke()
        else:
            c.fill()
        c.restore()

def export_figure(draw_fn, height_pt: float, pdf_path: Path, png_path: Path | None=None) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = pdf_path.with_suffix('.tmp.pdf')
    surf = cairo.PDFSurface(str(tmp_pdf), WIDTH_PT, height_pt)
    ctx = cairo.Context(surf)
    draw_fn(Canvas(ctx, WIDTH_PT, height_pt))
    surf.finish()
    tmp_pdf.replace(pdf_path)
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_png = png_path.with_suffix('.tmp.png')
        scale = 300.0 / 72.0
        pw = int(round(WIDTH_PT * scale))
        ph = int(round(height_pt * scale))
        isurf = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
        ictx = cairo.Context(isurf)
        ictx.scale(scale, scale)
        draw_fn(Canvas(ictx, WIDTH_PT, height_pt))
        isurf.write_to_png(str(tmp_png))
        isurf.finish()
        tmp_png.replace(png_path)

def draw_fig00(cv: Canvas) -> None:
    tY_mk = f'<i>t</i>{sub_mk('Y', 8.6, italic=True)}'
    ystar_81 = f'<i>y</i>{sup_mk('*', 8.1)}'
    ystar_85 = f'<i>y</i>{sup_mk('*', 8.5)}'
    cv.panel(1.0, 1.5, 330.0, 136.5, '(a) Reconstruct the task and evidence')
    cv.panel(340.0, 1.5, 174.5, 136.5, '(b) Evaluate each property')
    cv.rect(9.0, 26.0, 104.0, 45.0, fill=CARD_BG, stroke=BORDER, lw=0.7, radius=2.5)
    cv.text(15.0, 35.0, 'Observed event log', size=8.6, weight='bold', color=INK)
    for k in range(6):
        ex = 15.0 + k * 14.8
        cv.rect(ex, 43.0, 11.5, 10.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.65, radius=1.5)
    cv.arrow(15.0, 60.0, 104.0, 60.0, color=SLATE, lw=0.75, head_len=4.2, head_w=2.1)
    cv.text(59.5, 66.2, 'Recorded order', size=7.8, color=MUTED, ha='center')
    cv.rect(9.0, 77.0, 104.0, 55.0, fill=CARD_BG, stroke=BORDER, lw=0.7, radius=2.5)
    cv.text(15.0, 86.2, 'Historical game source', size=8.6, weight='bold', color=INK)
    cv.rect(14.0, 93.2, 94.0, 33.5, fill='#FFFFFF', stroke=BORDER, lw=0.6, radius=2.0)
    cv.rect(14.0, 93.2, 2.2, 33.5, fill=SLATE, radius=1.0)
    cv.text(19.5, 100.8, 'if condition:', size=7.8, family=MONO, color=SUBINK)
    cv.text(19.5, 110.2, '  emit outcome', size=7.8, family=MONO, color=SUBINK)
    cv.text(19.5, 119.8, 'revision <i>R</i>', size=8.0, color=MUTED, markup=True)
    cv.arrow(114.5, 48.5, 127.5, 48.5, color=BLUE_DARK, lw=1.0)
    cv.arrow(114.5, 105.0, 127.5, 105.0, color=SLATE, lw=0.9, dash=(2.8, 2.0))
    rx, ry, rw, rh = (129.0, 26.0, 194.0, 106.0)
    cv.rect(rx, ry, rw, rh, fill='#F8FAFC', stroke='#94A3B8', lw=0.85, radius=3.0)
    cv.text(rx + 8.0, ry + 10.2, 'Normalized task + evidence record', size=8.8, weight='bold', color=INK)
    pills = [(rx + 8.0, 48.0, 'Unit <i>u</i>'), (rx + 60.0, 62.0, 'Target <i>Y</i>'), (rx + 126.0, 60.0, 'Source ref. <i>R</i>')]
    for px, pw, plabel in pills:
        cv.rect(px, ry + 18.0, pw, 13.2, fill='#FFFFFF', stroke=BORDER, lw=0.6, radius=2.0)
        cv.text(px + pw / 2.0, ry + 24.6, plabel, size=8.0, color=SUBINK, ha='center', markup=True)
    seq_y = ry + 47.5
    n_slots = 12
    slot_w, slot_step = (11.2, 14.5)
    sx0 = rx + 10.0
    cut_idx = 5
    cut_x = sx0 + cut_idx * slot_step - 1.6
    post_w = sx0 + (n_slots - 1) * slot_step + slot_w + 2.5 - cut_x
    cv.hatch_rect(cut_x, seq_y - 3.0, post_w, 16.0, bg='#F1F5F9', stripe='#DCE3EC', step=5.5, radius=2.0)
    for k in range(n_slots):
        bx = sx0 + k * slot_step
        if k < cut_idx:
            cv.rect(bx, seq_y, slot_w, 10.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.65, radius=1.4)
        elif k == 9:
            cv.rect(bx, seq_y, slot_w, 10.0, fill='#FFFFFF', stroke=INK, lw=1.0, radius=1.4)
        else:
            cv.rect(bx, seq_y, slot_w, 10.0, fill='#FFFFFF', stroke='#CBD5E1', lw=0.55, radius=1.4)
    b_left, b_right = (sx0, cut_x - 2.0)
    cv.line(b_left, seq_y - 5.5, b_right, seq_y - 5.5, color=BLUE_DARK, lw=0.8)
    cv.line(b_left, seq_y - 5.5, b_left, seq_y - 2.5, color=BLUE_DARK, lw=0.8)
    cv.line(b_right, seq_y - 5.5, b_right, seq_y - 2.5, color=BLUE_DARK, lw=0.8)
    cv.text((b_left + b_right) / 2.0, seq_y - 10.2, 'Permitted prefix', size=7.8, color=BLUE_DARK, ha='center')
    cv.line(cut_x, seq_y - 9.0, cut_x, seq_y + 14.5, color=BLUE, lw=1.35)
    cv.text(cut_x, seq_y + 20.2, '<i>τ</i>', size=8.8, weight='bold', color=BLUE_DARK, ha='center', markup=True)
    out_cx = sx0 + 9 * slot_step + slot_w / 2.0
    cv.line(out_cx, seq_y - 6.5, out_cx, seq_y, color=INK, lw=0.9)
    cv.circle(out_cx, seq_y - 7.5, 2.0, fill=INK, stroke=INK, lw=0.6)
    cv.text(out_cx, seq_y + 20.2, tY_mk, size=8.6, color=INK, ha='center', markup=True)
    ly = ry + 83.2
    cv.rect(rx + 8.0, ly - 7.5, 62.0, 15.0, fill=BLUE_SOFT, stroke=BLUE_DARK, lw=0.65, radius=2.0)
    cv.text(rx + 39.0, ly, 'Candidate <i>y</i>', size=8.1, color=BLUE_DARK, ha='center', markup=True)
    cv.arrow(rx + 71.5, ly, rx + 85.5, ly, color=SUBINK, lw=0.8, head_len=4.0, head_w=2.0)
    cv.rect(rx + 87.0, ly - 7.5, 18.0, 15.0, fill='#FFFFFF', stroke=SUBINK, lw=0.75, radius=2.0)
    cv.text(rx + 96.0, ly, '=', size=9.2, weight='bold', color=INK, ha='center')
    cv.arrow(rx + 119.5, ly, rx + 106.5, ly, color=SLATE, lw=0.8, head_len=4.0, head_w=2.0)
    cv.rect(rx + 121.0, ly - 7.5, 65.0, 15.0, fill='#FFFFFF', stroke=SLATE_DARK, lw=0.65, radius=2.0)
    cv.text(rx + 153.5, ly, f'Reference {ystar_81}', size=8.1, color=SUBINK, ha='center', markup=True)
    cv.line(rx + 8.0, ry + 98.2, rx + 186.0, ry + 98.2, color=SLATE, lw=0.75, dash=(2.6, 1.8))
    cv.rect(rx + 54.0, ry + 93.2, 86.0, 9.5, fill='#F8FAFC')
    cv.text(rx + 97.0, ry + 98.2, 'Source-evidence links', size=7.6, color=MUTED, ha='center')
    cv.arrow(324.0, 72.0, 340.0, 72.0, color=INK, lw=1.05)
    predicates = [('Availability', '<i>a</i>(<i>x</i>) &lt; <i>τ</i>'), ('Prediction time', f'<i>τ</i> ≤ {tY_mk}'), ('Target agreement', f'<i>y</i> = {ystar_85}'), ('Deployment', 'rev = <i>R</i>')]
    for idx, (pname, pmath) in enumerate(predicates):
        py = 29.5 + idx * 17.2
        if idx % 2 == 0:
            cv.rect(346.0, py - 6.5, 162.5, 15.8, fill=CARD_BG, radius=1.5)
        cv.text(351.0, py + 1.4, pname, size=8.5, color=INK)
        cv.text(504.0, py + 1.4, pmath, size=8.5, color=SUBINK, ha='right', markup=True)
    cv.line(346.0, 99.5, 508.5, 99.5, color=RULE, lw=0.7)
    states = [(354.0, 110.2, 'supported', 'Supported'), (437.0, 110.2, 'violated', 'Violated'), (354.0, 126.0, 'unknown', 'Unknown'), (437.0, 126.0, 'na', 'N/A')]
    for sx, sy, st, slabel in states:
        cv.badge(sx, sy, st, size=9.8)
        cv.text(sx + 8.0, sy, slabel, size=8.3, color=INK)
    cv.panel(1.0, 144.5, 246.0, 41.0, 'Execution comparison')
    cv.text(9.0, 174.0, 'Same evidence', size=8.4, weight='bold', color=INK)
    cv.arrow(69.5, 174.0, 79.5, 174.0, color=SUBINK, lw=0.85, head_len=4.0, head_w=2.0)
    cv.rect(81.5, 166.5, 45.0, 15.0, fill=CARD_BG, stroke=SUBINK, lw=0.7, radius=2.0)
    cv.text(104.0, 174.0, 'Fixed core', size=8.1, color=INK, ha='center')
    cv.rect(130.0, 166.5, 40.0, 15.0, fill=CARD_BG, stroke=SUBINK, lw=0.7, radius=2.0)
    cv.text(150.0, 174.0, 'Pandera', size=8.1, color=INK, ha='center')
    cv.arrow(172.5, 174.0, 182.5, 174.0, color=SUBINK, lw=0.85, head_len=4.0, head_w=2.0)
    cv.text(213.0, 174.0, '= Same states', size=8.4, weight='bold', color=BLUE_DARK, ha='center')
    cv.panel(256.0, 144.5, 258.5, 41.0, 'Experimental consequences')
    for k in range(4):
        cv.rect(266.0 + k * 7.8, 168.0, 6.2, 6.2, fill=BLUE_LIGHT if k < 2 else '#F1F5F9', stroke=BLUE_DARK if k < 2 else BORDER, lw=0.55, radius=1.0)
    cv.line(281.0, 165.2, 281.0, 177.0, color=BLUE, lw=1.15)
    cv.text(281.5, 180.8, 'Window', size=8.0, color=SUBINK, ha='center')
    for r in range(2):
        for c in range(3):
            kept = r * 3 + c not in (2, 5)
            cv.rect(318.0 + c * 6.8, 166.2 + r * 5.8, 5.2, 4.4, fill=BLUE_LIGHT if kept else ORANGE_LIGHT, stroke=BLUE_DARK if kept else ORANGE_DARK, lw=0.55, radius=0.8)
    cv.text(328.0, 180.8, 'Cohort', size=8.0, color=SUBINK, ha='center')
    cv.rect(364.0, 167.2, 8.0, 8.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.65, radius=1.2)
    cv.text(377.5, 171.2, '≠', size=9.2, weight='bold', color=ORANGE_DARK, ha='center')
    cv.rect(383.0, 167.2, 8.0, 8.0, fill=ORANGE_LIGHT, stroke=ORANGE_DARK, lw=0.65, radius=1.2)
    cv.text(377.5, 180.8, 'Target', size=8.0, color=SUBINK, ha='center')
    cv.line(406.0, 165.5, 406.0, 182.0, color=RULE, lw=0.7)
    cv.arrow(414.0, 169.0, 432.0, 169.0, color=BLUE_DARK, lw=0.95, head_len=4.0, head_w=2.0)
    cv.text(436.0, 169.0, 'Data flow', size=8.0, color=SUBINK)
    cv.arrow(414.0, 179.2, 432.0, 179.2, color=SLATE, lw=0.85, dash=(2.6, 1.8), head_len=4.0, head_w=2.0)
    cv.text(436.0, 179.2, 'Source links', size=8.0, color=MUTED)

def draw_fig04(cv: Canvas, evidence: dict) -> None:
    j = evidence['jowilder_witness']['target']
    l = evidence['lakeland_witness']['episode']
    units = evidence['lakeland_witness']['units']
    assert [int(j[k]) for k in ['checkpoint_position', 'trigger_position', 'first_feedback_position']] == [3, 174, 186]
    assert [l[k] for k in ['start', 'selection_money', 'selection_cost', 'first_buy_position']] == [26, 2150, 1000, 59]
    assert [int(j[k]) for k in ['question', 'first_candidate', 'first_append_feedback']] == [10, 1, 0]
    assert evidence['jowilder_witness']['replay']['candidate_answer'] == 'tunic.entry_teddytaken'
    assert j['feedback_command'].endswith('chap2_teddy_finale_0_fail')
    assert [(x['position'], x['flag']) for x in l['buys']] == [(59, 0), (61, 1)]
    assert [l[k] for k in ['selection_flag', 'label']] == [1, 0]
    assert [units['affordability']['unit'][k] for k in ['cutoff', 'candidate_label', 'reference_label']] == [26, 1, 1]
    assert [units['placement']['unit'][k] for k in ['cutoff', 'candidate_label', 'reference_label']] == [27, None, None]
    ystar_85 = f'<i>y</i>{sup_mk('*', 8.5)}'
    ystar_81 = f'<i>y</i>{sup_mk('*', 8.1)}'
    cv.panel(1.0, 1.5, 252.0, 146.0, '(a) Jo Wilder: timing passes, labels differ')
    cv.panel(262.0, 1.5, 252.5, 146.0, '(b) Lakeland: two meanings of success')
    cv.rect(10.0, 26.0, 234.0, 31.0, fill=CARD_BG, stroke=BORDER, lw=0.7, radius=2.5)
    cv.rect(10.0, 26.0, 2.5, 31.0, fill=BLUE_DARK, radius=1.0)
    cv.text(17.0, 34.8, 'Accepted choice:', size=8.1, weight='bold', color=SUBINK)
    cv.text(85.0, 34.8, 'tunic.entry_teddytaken', size=7.8, family=MONO, color=BLUE_DARK)
    cv.text(17.0, 47.5, 'Failure feedback:', size=8.1, weight='bold', color=SUBINK)
    cv.text(85.0, 47.5, '…chap2_teddy_finale_0_fail', size=7.8, family=MONO, color=ORANGE_DARK)
    ty = 76.0
    xs_a = [14.0 + i * 12.1 for i in range(19)]
    cut_a = xs_a[3] - 2.0
    cv.hatch_rect(cut_a, ty - 4.0, xs_a[-1] + 9.5 - cut_a, 17.0, bg='#F4F6F9', stripe='#E0E6EE', step=5.5, radius=2.0)
    for i, x in enumerate(xs_a):
        if i == 2:
            cv.rect(x, ty, 8.8, 9.0, fill=BLUE, stroke=BLUE_DARK, lw=0.8, radius=1.5)
        elif i == 11:
            cv.rect(x, ty, 8.8, 9.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=1.0, radius=1.5)
        elif i == 17:
            cv.rect(x, ty, 8.8, 9.0, fill=ORANGE, stroke=ORANGE_DARK, lw=0.9, radius=1.5)
        elif i < 3:
            cv.rect(x, ty, 8.8, 9.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.6, radius=1.5)
        else:
            cv.rect(x, ty, 8.8, 9.0, fill='#FFFFFF', stroke='#CBD5E1', lw=0.55, radius=1.5)
    cv.line(cut_a, ty - 11.0, cut_a, ty + 15.0, color=BLUE, lw=1.35)
    cv.text(cut_a + 3.5, ty - 9.0, 'Cutoff <i>τ</i> = 4', size=8.2, weight='bold', color=BLUE_DARK, markup=True)
    for idx, lbl in [(2, 'Checkpoint 3'), (11, 'Choice 174'), (17, 'Failure 186')]:
        cx = xs_a[idx] + 4.4
        cv.line(cx, ty + 9.5, cx, ty + 13.5, color=SUBINK, lw=0.65)
        cv.text(cx, ty + 19.2, lbl, size=8.1, color=INK, ha='center')
    cy = 115.0
    cv.arrow(xs_a[11] + 4.4, ty + 24.5, 76.0, cy - 8.5, color=BLUE_DARK, lw=0.85, head_len=4.2, head_w=2.1)
    cv.arrow(xs_a[17] + 4.4, ty + 24.5, 184.0, cy - 8.5, color=ORANGE_DARK, lw=0.85, head_len=4.2, head_w=2.1)
    cv.rect(24.0, cy - 7.8, 94.0, 15.2, fill=BLUE_SOFT, stroke=BLUE_DARK, lw=0.75, radius=2.5)
    cv.text(71.0, cy, 'Candidate <i>y</i> = 1', size=8.5, weight='bold', color=BLUE_DARK, ha='center', markup=True)
    cv.text(129.0, cy - 0.5, '≠', size=11.0, weight='bold', color=ORANGE_DARK, ha='center')
    cv.rect(140.0, cy - 7.8, 94.0, 15.2, fill=ORANGE_SOFT, stroke=ORANGE_DARK, lw=0.75, radius=2.5)
    cv.text(187.0, cy, f'Reference {ystar_85} = 0', size=8.5, weight='bold', color=ORANGE_DARK, ha='center', markup=True)
    cv.line(10.0, 128.0, 244.0, 128.0, color=RULE, lw=0.65)
    for bx, st, blbl in [(18.0, 'supported', 'Timing'), (94.0, 'violated', 'Target'), (170.0, 'unknown', 'Deployment')]:
        cv.badge(bx, 137.8, st, size=9.6)
        cv.text(bx + 7.5, 137.8, blbl, size=8.3, color=INK)
    cv.rect(271.0, 26.0, 234.5, 31.0, fill=CARD_BG, stroke=BORDER, lw=0.7, radius=2.5)
    cv.rect(271.0, 26.0, 2.5, 31.0, fill=SLATE_DARK, radius=1.0)
    cv.text(278.0, 34.8, 'Selection rule:', size=8.1, weight='bold', color=SUBINK)
    cv.text(340.0, 34.8, 'money 2,150 ≥ cost 1,000 (flag = 1)', size=8.1, color=BLUE_DARK)
    cv.text(278.0, 47.5, 'Placement log:', size=8.1, weight='bold', color=SUBINK)
    cv.text(340.0, 47.5, 'board validity flag; no board-state replay', size=8.0, color=MUTED)
    xs_b = [275.0 + i * 12.1 for i in range(19)]
    cut_b = xs_b[3] - 2.0
    cv.hatch_rect(cut_b, ty - 4.0, xs_b[-1] + 9.5 - cut_b, 17.0, bg='#F4F6F9', stripe='#E0E6EE', step=5.5, radius=2.0)
    for i, x in enumerate(xs_b):
        if i == 2:
            cv.rect(x, ty, 8.8, 9.0, fill=BLUE, stroke=BLUE_DARK, lw=0.8, radius=1.5)
        elif i == 12:
            cv.rect(x, ty, 8.8, 9.0, fill=ORANGE, stroke=ORANGE_DARK, lw=0.9, radius=1.5)
        elif i == 17:
            cv.rect(x, ty, 8.8, 9.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.85, radius=1.5)
        elif i < 3:
            cv.rect(x, ty, 8.8, 9.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.6, radius=1.5)
        else:
            cv.rect(x, ty, 8.8, 9.0, fill='#FFFFFF', stroke='#CBD5E1', lw=0.55, radius=1.5)
    cv.line(cut_b, ty - 11.0, cut_b, ty + 15.0, color=BLUE, lw=1.35)
    cv.text(cut_b + 3.5, ty - 9.0, 'Placement cutoff <i>τ</i> = 27', size=8.2, weight='bold', color=BLUE_DARK, markup=True)
    for idx, lbl in [(2, 'Selection 26'), (12, 'Invalid 59'), (17, 'Valid 61')]:
        cx = xs_b[idx] + 4.4
        cv.line(cx, ty + 9.5, cx, ty + 13.5, color=SUBINK, lw=0.65)
        cv.text(cx, ty + 19.2, lbl, size=8.1, color=INK, ha='center')
    r1_y = 113.0
    r2_y = 133.0
    cv.rect(271.0, r1_y - 8.2, 234.5, 16.5, fill=BLUE_SOFT, stroke=BORDER, lw=0.55, radius=2.0)
    cv.text(275.5, r1_y, 'Afford. (<i>τ</i> = 26):', size=8.0, weight='bold', color=INK, markup=True)
    cv.text(340.5, r1_y, f'<i>y</i> = {ystar_81} (1 = 1)', size=8.0, color=BLUE_DARK, markup=True)
    cv.badge(417.0, r1_y, 'supported', size=9.0)
    cv.text(424.0, r1_y, 'Target', size=7.9, color=INK)
    cv.badge(462.0, r1_y, 'unknown', size=9.0)
    cv.text(469.0, r1_y, 'Deploy.', size=7.9, color=SUBINK)
    cv.rect(271.0, r2_y - 8.2, 234.5, 16.5, fill=CARD_BG, stroke=BORDER, lw=0.55, radius=2.0)
    cv.text(275.5, r2_y, 'Place. (<i>τ</i> = 27):', size=8.0, weight='bold', color=INK, markup=True)
    cv.text(340.5, r2_y, f'flag 0; no <i>y</i>, {ystar_81}', size=8.0, color=SUBINK, markup=True)
    cv.badge(417.0, r2_y, 'unknown', size=9.0)
    cv.text(424.0, r2_y, 'Target', size=7.9, color=INK)
    cv.badge(462.0, r2_y, 'unknown', size=9.0)
    cv.text(469.0, r2_y, 'Deploy.', size=7.9, color=SUBINK)

def draw_fig01(cv: Canvas, data: dict, evidence: dict) -> None:
    j = data['jowilder']
    cv.panel(1.0, 1.5, 266.0, 154.0, '(a) Separate audit properties')
    cv.panel(276.0, 1.5, 238.5, 154.0, '(b) Where the prediction gap occurs')
    cv.text(10.0, 28.5, f'{j['n']:,} checkpoint units; row counts and within-property shares', size=8.2, color=MUTED)
    cols = [('supported', 'Supported', BLUE, BLUE_DARK), ('violated', 'Violated', ORANGE, ORANGE_DARK), ('unknown', 'Unknown', SLATE, SLATE_DARK)]
    col_x0 = 76.0
    col_step = 61.5
    col_w = 58.0
    for k, (st, clabel, _, cdark) in enumerate(cols):
        cx = col_x0 + k * col_step + col_w / 2.0
        tw, _ = cv.measure(clabel, size=8.3, weight='bold')
        bx = cx - (tw + 13.0) / 2.0 + 4.5
        cv.badge(bx, 43.0, st, size=9.2)
        cv.text(bx + 7.2, 43.0, clabel, size=8.3, weight='bold', color=cdark)
    row_labels = ['Feature\navailability', 'Pre-feedback\ntiming', 'Target\nagreement', 'Deployment\nbinding']
    for i, (_, counts) in enumerate(j['checks'].items()):
        ry = 53.0 + i * 24.2
        cv.text(10.0, ry + 10.2, row_labels[i], size=8.3, color=INK, line_spacing=1.02)
        for k, (st, clabel, cfill, cdark) in enumerate(cols):
            n = counts.get(clabel.lower(), 0)
            p = n / j['n']
            x = col_x0 + k * col_step
            if n > 0:
                bg = blend(cfill, 0.08 + 0.34 * p)
                stroke_c = cdark if p > 0.25 else blend(cdark, 0.55)
                cv.rect(x, ry, col_w, 20.5, fill=bg, stroke=stroke_c, lw=0.75, radius=2.0)
                cv.rect(x, ry, 2.3, 20.5, fill=cdark, radius=1.0)
                cv.text(x + col_w / 2.0, ry + 7.0, f'{n:,}', size=8.7, weight='bold', color=INK, ha='center')
                cv.text(x + col_w / 2.0, ry + 15.4, f'{100.0 * p:.1f}%', size=7.9, color=SUBINK, ha='center')
            else:
                cv.rect(x, ry, col_w, 20.5, fill='#FFFFFF', stroke=RULE, lw=0.65, radius=2.0)
                cv.text(x + col_w / 2.0, ry + 10.2, '0', size=8.4, color=FAINT, ha='center')
    cv.text(285.0, 28.5, 'Changed / rows', size=8.1, color=MUTED)
    cv.diamond(374.0, 28.5, 2.8, fill=INK, stroke=INK, lw=0.7)
    cv.text(379.5, 28.5, 'Primary', size=7.9, color=SUBINK)
    cv.rect(417.0, 26.1, 4.8, 4.8, fill=BLUE, stroke=BLUE_DARK, lw=0.7, radius=0.8)
    cv.text(424.5, 28.5, 'By level (95% joint CI)', size=7.9, color=SUBINK)
    xlo, xhi = (372.0, 504.5)
    vmin, vmax = (-0.0038, 0.0415)
    mapx = lambda v: xlo + (v - vmin) / (vmax - vmin) * (xhi - xlo)
    for gv in (0.01, 0.02, 0.03, 0.04):
        cv.line(mapx(gv), 38.5, mapx(gv), 125.0, color=GRID, lw=0.6)
    overall = j['primary_contrast']
    rows = [('All targets (19)', sum((r['changed_windows'] for r in evidence['chapters'])), sum((r['rows'] for r in evidence['chapters'])), overall['primary_difference'], overall['joint_percentile95'][0], overall['joint_percentile95'][1])]
    for r in evidence['chapters']:
        lvl = r['group'][5:]
        rows.append((f'Level {lvl} ({r['target_ids']})', r['changed_windows'], r['rows'], r['difference'], r['ci_low'], r['ci_high']))
    for i, (rname, changed, nrows, val, lo, hi) in enumerate(rows):
        ry = 48.0 + i * 21.5
        if i == 1:
            cv.rect(282.0, ry - 10.2, 226.0, 20.5, fill=ORANGE_SOFT, stroke=ORANGE_LIGHT, lw=0.6, radius=2.0)
            cv.rect(282.0, ry - 10.2, 2.5, 20.5, fill=ORANGE, radius=1.0)
        cv.text(288.0, ry - 3.9, rname, size=8.5, weight='bold' if i < 2 else 'normal', color=INK)
        cv.text(288.0, ry + 5.1, f'{changed:,} / {nrows:,}', size=7.9, color=MUTED)
    cv.line(mapx(0.0), 38.0, mapx(0.0), 125.0, color=SLATE, lw=0.85, dash=(2.8, 2.0))
    for i, (_, _, _, val, lo, hi) in enumerate(rows):
        ry = 48.0 + i * 21.5
        mfill = INK if i == 0 else ORANGE if i == 1 else BLUE
        mstroke = INK if i == 0 else ORANGE_DARK if i == 1 else BLUE_DARK
        xl, xh, xv = (mapx(lo), mapx(hi), mapx(val))
        cv.line(xl, ry, xh, ry, color=mstroke, lw=1.35)
        cv.line(xl, ry - 2.9, xl, ry + 2.9, color=mstroke, lw=1.05)
        cv.line(xh, ry - 2.9, xh, ry + 2.9, color=mstroke, lw=1.05)
        if i == 0:
            cv.diamond(xv, ry, 2.6, fill=mfill, stroke=mstroke, lw=0.7)
        else:
            cv.rect(xv - 2.3, ry - 2.3, 4.6, 4.6, fill=mfill, stroke=mstroke, lw=0.8, radius=0.7)
        label_str = f'{val:+.5f}'.replace('-', '−')
        lw_txt, _ = cv.measure(label_str, size=8.1, weight='bold' if i < 2 else 'normal')
        place_right = xh + 4.5 + lw_txt <= xhi + 4.0
        cv.text(xh + 4.5 if place_right else xl - 4.5, ry, label_str, size=8.1, weight='bold' if i < 2 else 'normal', color=mstroke, ha='left' if place_right else 'right')
    cv.line(xlo, 125.0, xhi, 125.0, color=INK, lw=0.8)
    for tv in (0.0, 0.02, 0.04):
        tx = mapx(tv)
        cv.line(tx, 125.0, tx, 128.5, color=INK, lw=0.8)
        cv.text(tx, 134.5, f'{tv:.2f}', size=8.1, weight='bold', color=INK, ha='center')
    cv.text((xlo + xhi) / 2.0, 146.5, 'Δ Brier loss (capped − checkpoint)', size=8.4, weight='bold', color=INK, ha='center')

def draw_fig02(cv: Canvas, data: dict) -> None:
    a = data['aqualab']
    cv.panel(1.0, 1.5, 256.0, 154.0, '(a) June cohort composition')
    cv.panel(266.0, 1.5, 248.5, 154.0, '(b) Rejection can precede completion')
    bx0, bw, bh = (11.0, 236.0, 14.2)
    cohorts = [('old', 'Original cohort', a['june_cohorts']['old']), ('restored', 'Restored cohort', a['june_cohorts']['restored'])]
    slices_meta = [('rejection', 'Rejection', ORANGE_LIGHT, ORANGE_DARK), ('completion', 'Completion', BLUE_LIGHT, BLUE_DARK), ('unresolved', 'Unresolved', SLATE_LIGHT, SLATE_DARK)]
    for idx, (_, cname, rec) in enumerate(cohorts):
        y_top = 28.5 + idx * 33.0
        cv.text(bx0, y_top, f'{cname}  ({rec['episodes']:,} segments; {rec['sessions']:,} sessions)', size=8.3, weight='bold', color=INK)
        bar_y = y_top + 6.2
        cur_x = bx0
        for skey, _, sfill, sstroke in slices_meta:
            frac = rec[skey] / rec['episodes']
            sw = bw * frac
            cv.rect(cur_x, bar_y, sw, bh, fill=sfill, stroke=sstroke, lw=0.75)
            pct_str = f'{100.0 * frac:.2f}%' if skey == 'rejection' else f'{100.0 * frac:.1f}%'
            cv.text(cur_x + sw / 2.0, bar_y + bh / 2.0, pct_str, size=7.4 if skey == 'rejection' and idx == 0 else 7.8 if skey == 'rejection' else 8.1, weight='bold' if skey == 'rejection' else 'normal', color=INK, ha='center')
            cur_x += sw
    leg_x = [11.0, 92.0, 178.0]
    for lx, (_, slabel, sfill, sstroke) in zip(leg_x, slices_meta):
        cv.rect(lx, 89.0, 8.5, 8.5, fill=sfill, stroke=sstroke, lw=0.75, radius=1.2)
        cv.text(lx + 12.0, 93.2, slabel, size=8.2, color=INK)
    cv.line(11.0, 102.0, 247.0, 102.0, color=RULE, lw=0.65)
    delta = a['june_difference']
    lo, hi = (delta['percentile95'][0] * 100.0, delta['percentile95'][1] * 100.0)
    pt = delta['point'] * 100.0
    ax0, ax1 = (22.0, 238.0)
    mp = lambda v: ax0 + v / 8.0 * (ax1 - ax0)
    cv.text(11.0, 110.2, f'First-rejection difference: +{pt:.2f} pp', size=8.5, weight='bold', color=ORANGE_DARK)
    cv.text(247.0, 110.2, f'95% CI [{lo:.2f}, {hi:.2f}]', size=8.0, color=MUTED, ha='right')
    iy = 123.0
    cv.line(ax0, iy, ax1, iy, color=GRID, lw=0.9)
    cv.line(mp(0.0), iy - 4.5, mp(0.0), iy + 4.5, color=SLATE, lw=0.85, dash=(2.2, 1.6))
    cv.line(mp(lo), iy, mp(hi), iy, color=ORANGE_DARK, lw=1.7)
    cv.line(mp(lo), iy - 3.5, mp(lo), iy + 3.5, color=ORANGE_DARK, lw=1.2)
    cv.line(mp(hi), iy - 3.5, mp(hi), iy + 3.5, color=ORANGE_DARK, lw=1.2)
    cv.diamond(mp(pt), iy, 3.6, fill=ORANGE, stroke=ORANGE_DARK, lw=0.85)
    cv.line(ax0, 130.5, ax1, 130.5, color=INK, lw=0.75)
    for tv in (0, 2, 4, 6, 8):
        tx = mp(float(tv))
        cv.line(tx, 130.5, tx, 133.7, color=INK, lw=0.75)
        cv.text(tx, 139.2, str(tv), size=8.0, weight='bold', color=INK, ha='center')
    cv.text((ax0 + ax1) / 2.0, 148.5, 'Restored − original rejection rate (pp)', size=8.3, weight='bold', color=INK, ha='center')
    sy = 33.0
    nodes = [(277.0, 56.0, 'Begin', CARD_BG, SUBINK), (354.0, 68.0, '1st: Reject', ORANGE_SOFT, ORANGE_DARK), (443.0, 62.0, 'Complete', BLUE_SOFT, BLUE_DARK)]
    for nx, nw, nlbl, nfill, nstroke in nodes:
        cv.rect(nx, sy - 7.2, nw, 14.5, fill=nfill, stroke=nstroke, lw=0.75, radius=2.5)
        cv.text(nx + nw / 2.0, sy, nlbl, size=8.2, weight='bold' if '1st' in nlbl or 'Complete' in nlbl else 'normal', color=nstroke if nstroke != SUBINK else INK, ha='center')
    cv.arrow(334.5, sy, 352.0, sy, color=SUBINK, lw=0.85, head_len=4.2, head_w=2.1)
    cv.arrow(423.5, sy, 441.0, sy, color=SUBINK, lw=0.85, head_len=4.2, head_w=2.1)
    cv.line(388.0, sy + 9.0, 388.0, sy + 12.2, color=MUTED, lw=0.7)
    cv.line(474.0, sy + 9.0, 474.0, sy + 12.2, color=MUTED, lw=0.7)
    cv.line(388.0, sy + 12.2, 474.0, sy + 12.2, color=MUTED, lw=0.7)
    cv.text(431.0, sy + 18.0, 'Within the same segment', size=7.9, color=MUTED, ha='center')
    px0, px1 = (368.0, 498.0)
    for gv in (0.25, 0.5, 0.75, 1.0):
        gx = px0 + (px1 - px0) * gv
        cv.line(gx, 60.0, gx, 127.5, color=GRID, lw=0.6)
    month_names = {'202605': 'May', '202606': 'June', '202608': 'August'}
    for i, (mkey, rec) in enumerate(a['feedback'].items()):
        ry = 71.0 + i * 21.5
        rate = rec['later_completion'] / rec['first_rejection']
        cv.text(276.0, ry, month_names[mkey], size=8.6, weight='bold', color=INK)
        cv.text(362.0, ry, f'{rec['later_completion']:,} / {rec['first_rejection']:,}', size=8.0, color=MUTED, ha='right')
        cv.rect(px0, ry - 5.5, px1 - px0, 11.0, fill='#F1F5F9', stroke=BORDER, lw=0.6, radius=1.8)
        fw = (px1 - px0) * rate
        cv.rect(px0, ry - 5.5, fw, 11.0, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.85, radius=1.8)
        cv.circle(px0 + fw, ry, 2.8, fill=BLUE, stroke=BLUE_DARK, lw=0.8)
        cv.text(px0 + fw + 5.5, ry, f'{100.0 * rate:.1f}%', size=8.3, weight='bold', color=BLUE_DARK, ha='left')
    cv.line(px0, 130.5, px1, 130.5, color=INK, lw=0.75)
    for tv in (0, 50, 100):
        tx = px0 + (px1 - px0) * (tv / 100.0)
        cv.line(tx, 130.5, tx, 133.7, color=INK, lw=0.75)
        cv.text(tx, 139.2, str(tv), size=8.0, weight='bold', color=INK, ha='center')
    cv.text((px0 + px1) / 2.0, 148.5, 'Later completion after first rejection (%)', size=8.3, weight='bold', color=INK, ha='center')

def draw_fig03(cv: Canvas, data: dict) -> None:
    l = data['lakeland']
    m = l['metrics']
    mat = l['paired_matrix']
    n_paired = mat[0][0] + mat[0][1] + mat[1][0] + mat[1][1]
    assert n_paired == 79914
    cv.panel(1.0, 1.5, 304.0, 158.5, '(a) Affordability vs. placement validity')
    cv.panel(314.0, 1.5, 200.5, 158.5, '(b) Coverage and later placement')
    cv.text(10.0, 28.5, f'{n_paired:,} segments with both flags observed', size=8.2, color=MUTED)
    sufficient = mat[1][0] + mat[1][1]
    insufficient = mat[0][0] + mat[0][1]
    valid = mat[0][1] + mat[1][1]
    invalid = mat[0][0] + mat[1][0]
    top = 40.5
    span_h = 72.5
    scale = span_h / n_paired
    gap = 11.5
    x0, x1 = (74.0, 138.0)
    bar_w = 5.2
    left1_y = top
    left1_h = sufficient * scale
    left0_y = top + left1_h + gap
    left0_h = max(insufficient * scale, 1.1)
    right1_y = top
    right1_h = valid * scale
    right0_y = top + right1_h + gap
    right0_h = max(invalid * scale, 2.5)
    cv.ribbon(x0 + bar_w, x1, left1_y, right1_y, mat[1][1] * scale, BLUE_LIGHT, alpha=0.88, stroke=BLUE_DARK, lw=0.45)
    cv.ribbon(x0 + bar_w, x1, left1_y + mat[1][1] * scale, right0_y, mat[1][0] * scale, ORANGE, alpha=0.85, stroke=ORANGE_DARK, lw=0.5)
    cv.ribbon(x0 + bar_w, x1, left0_y, right1_y + mat[1][1] * scale, mat[0][1] * scale, ORANGE, alpha=0.85, stroke=ORANGE_DARK, lw=0.5)
    cv.ribbon(x0 + bar_w, x1, left0_y + mat[0][1] * scale, right0_y + mat[1][0] * scale, max(mat[0][0] * scale, 0.45), BLUE, alpha=0.85, stroke=BLUE_DARK, lw=0.45)
    cv.rect(x0, left1_y, bar_w, left1_h, fill=BLUE_DARK, radius=1.0)
    cv.rect(x0, left0_y, bar_w, left0_h, fill=ORANGE_DARK, radius=0.6)
    cv.rect(x1, right1_y, bar_w, right1_h, fill=BLUE_DARK, radius=1.0)
    cv.rect(x1, right0_y, bar_w, right0_h, fill=ORANGE_DARK, radius=0.8)
    cv.text(10.0, left1_y + 10.0, f'Funds ≥ cost\n{sufficient:,}', size=8.0, weight='bold', color=INK, line_spacing=1.05)
    cv.text(10.0, left0_y + 1.0, f'Funds < cost\n{insufficient:,}', size=7.9, color=SUBINK, line_spacing=1.05)
    cv.text((x0 + bar_w + x1) / 2.0, left1_y + left1_h * 0.48, f'{mat[1][1]:,}\nboth = 1', size=8.4, weight='bold', color=INK, ha='center', line_spacing=1.04)
    cv.text(147.0, right1_y + 10.0, f'Valid (1)\n{valid:,}', size=8.0, weight='bold', color=INK, line_spacing=1.05)
    cv.text(147.0, right0_y + 1.0, f'Invalid (0)\n{invalid:,}', size=7.9, color=SUBINK, line_spacing=1.05)
    bx = 193.0
    cv.line(188.0, 36.5, 188.0, 133.5, color=RULE, lw=0.7)
    cv.text(bx, 40.0, 'Paired cells (afford. / place.)', size=7.9, weight='bold', color=SUBINK)
    cell_rows = [('1', '1', 'both 1', mat[1][1], BLUE_SOFT, BLUE_DARK, 'bold'), ('1', '0', 'differs', mat[1][0], ORANGE_SOFT, ORANGE_DARK, 'bold'), ('0', '1', 'differs', mat[0][1], ORANGE_SOFT, ORANGE_DARK, 'bold'), ('0', '0', 'both 0', mat[0][0], BLUE_SOFT, BLUE_DARK, 'normal')]
    for idx, (f_left, f_right, tag_note, cval, cbg, ccol, cwgt) in enumerate(cell_rows):
        cy = 55.5 + idx * 20.5
        cv.rect(bx, cy - 7.3, 104.5, 16.0, fill=cbg, stroke=blend(ccol, 0.35), lw=0.6, radius=2.0)
        cv.rect(bx, cy - 7.3, 2.2, 16.0, fill=ccol, radius=1.0)
        cv.text(bx + 6.0, cy + 0.6, f_left, size=8.2, weight='bold', color=ccol)
        cv.arrow(bx + 12.5, cy + 0.6, bx + 22.0, cy + 0.6, color=ccol, lw=0.75, head_len=3.3, head_w=1.7)
        cv.text(bx + 24.5, cy + 0.6, f_right, size=8.2, weight='bold', color=ccol)
        cv.text(bx + 34.0, cy + 0.6, tag_note, size=7.7, color=MUTED)
        cv.text(bx + 100.5, cy + 0.6, f'{cval:,}', size=8.3, weight=cwgt, color=INK, ha='right')
    cv.rect(10.0, 138.2, 287.5, 15.8, fill=ORANGE_SOFT, stroke=ORANGE_LIGHT, lw=0.65, radius=2.0)
    diff_pct = 100.0 * m['selection_flag_differs_from_placement'] / n_paired
    cv.text(153.75, 146.1, f'Unequal flags (1 / 0 or 0 / 1): {m['selection_flag_differs_from_placement']:,} / {n_paired:,} = {diff_pct:.2f}%', size=8.3, weight='bold', color=ORANGE_DARK, ha='center')
    cv.text(323.0, 28.5, f'All {m['units']:,} selection segments', size=8.2, color=MUTED)
    sx0, sw, sh = (323.0, 182.5, 11.8)
    cur_x = sx0
    cov_slices = [('positive', 'Valid', 'supported', BLUE_LIGHT, BLUE_DARK), ('negative', 'Invalid', 'violated', ORANGE_LIGHT, ORANGE_DARK), ('unresolved', 'Unresolved', 'unknown', SLATE_LIGHT, SLATE_DARK)]
    for skey, _, _, sfill, sstroke in cov_slices:
        w_part = sw * (m[skey] / m['units'])
        cv.rect(cur_x, 37.5, w_part, sh, fill=sfill, stroke=sstroke, lw=0.75)
        cur_x += w_part
    for i, (skey, slabel, st, _, _) in enumerate(cov_slices):
        ry = 61.0 + i * 15.2
        cv.badge(328.0, ry, st, size=9.0)
        cv.text(336.5, ry, slabel, size=8.3, color=INK)
        cv.text(461.0, ry, f'{m[skey]:,}', size=8.4, weight='bold' if i < 2 else 'normal', color=INK, ha='right')
        cv.text(505.0, ry, f'{100.0 * m[skey] / m['units']:.1f}%', size=8.0, color=MUTED, ha='right')
    cv.line(323.0, 102.5, 505.5, 102.5, color=RULE, lw=0.7)
    cv.text(323.0, 112.5, 'After a first invalid placement', size=8.4, weight='bold', color=INK)
    rec_rate = m['rejected_then_valid'] / m['negative']
    no_later = m['negative'] - m['rejected_then_valid']
    cv.text(323.0, 125.0, f'{m['rejected_then_valid']:,} / {m['negative']:,} = {100.0 * rec_rate:.1f}% later valid', size=8.6, weight='bold', color=BLUE_DARK)
    bar_y = 133.2
    w_lat = sw * rec_rate
    cv.rect(sx0, bar_y, w_lat, 10.8, fill=BLUE_LIGHT, stroke=BLUE_DARK, lw=0.8)
    cv.rect(sx0 + w_lat, bar_y, sw - w_lat, 10.8, fill=SLATE_SOFT, stroke=BORDER, lw=0.7)
    cv.text(sx0, 151.0, f'Later valid ({m['rejected_then_valid']:,})', size=7.9, color=BLUE_DARK)
    cv.text(sx0 + sw, 151.0, f'No later valid ({no_later:,})', size=7.9, color=MUTED, ha='right')

def render_all(data: dict, evidence: dict, pdf_dir: Path, preview_dir: Path | None) -> dict:
    specs = [('fig00-protocol-overview', 187.0, lambda cv: draw_fig00(cv)), ('fig04-evidence-traces', 149.0, lambda cv: draw_fig04(cv, evidence)), ('fig01-timing-and-prediction', 157.0, lambda cv: draw_fig01(cv, data, evidence)), ('fig02-aqualab-cohorts-and-feedback', 157.0, lambda cv: draw_fig02(cv, data)), ('fig03-lakeland-target-semantics', 161.5, lambda cv: draw_fig03(cv, data))]
    outputs = []
    for stem, h_pt, fn in specs:
        pdf_p = pdf_dir / f'{stem}.pdf'
        png_p = preview_dir / f'{stem}.png' if preview_dir is not None else None
        export_figure(fn, h_pt, pdf_p, png_p)
        outputs.append({'stem': stem, 'width_pt': WIDTH_PT, 'height_pt': h_pt, 'pdf': str(pdf_p)})
    return {'status': 'rendered', 'figures': len(outputs), 'font_primary': SERIF, 'font_mono': MONO, 'outputs': outputs}

def main() -> None:
    task_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=task_root / 'data/figure-data.json')
    parser.add_argument('--evidence', type=Path, default=task_root / 'data/revision-evidence-check.json')
    parser.add_argument('--pdf-dir', type=Path, default=task_root / 'build/figures')
    parser.add_argument('--preview-dir', type=Path, default=None)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding='utf-8'))
    evidence = json.loads(args.evidence.read_text(encoding='utf-8'))
    summary = render_all(data, evidence, args.pdf_dir, args.preview_dir)
    print(json.dumps(summary, indent=2))
if __name__ == '__main__':
    main()
