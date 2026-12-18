#!/usr/bin/env python3
"""Render the one-page ISP SIMD pipeline overview as an A4 landscape PDF."""
import sys
import cairo
import re
import html

OUT = sys.argv[1]
PW, PH = 842, 595          # A4 landscape, points
M = 24                     # margin
CW = PW - 2 * M            # content width

surf = cairo.PDFSurface(OUT, PW, PH)
surf.set_metadata(cairo.PDFMetadata.TITLE, 'Green9 SIMD ISP pipeline - one-page overview')
cr = cairo.Context(surf)

SANS, MONO = 'DejaVu Sans', 'DejaVu Sans Mono'


def rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


TAG_RE = re.compile(r'(<b>|</b>|<span[^>]*>|</span>)')


def parse(markup, bold, family, color):
    """Tiny subset of Pango markup: <b>, <span font_family/foreground/background/weight>."""
    segs, stack = [], [{'bold': bold, 'family': family, 'color': color, 'bg': None}]
    for tok in TAG_RE.split(markup):
        if not tok:
            continue
        if tok == '<b>':
            st = dict(stack[-1]); st['bold'] = True; stack.append(st)
        elif tok.startswith('<span'):
            st = dict(stack[-1])
            for k, v in re.findall(r'(\w+)="([^"]*)"', tok):
                if k == 'font_family': st['family'] = v
                elif k == 'foreground': st['color'] = v
                elif k == 'background': st['bg'] = v
                elif k == 'weight': st['bold'] = (v == 'bold')
            stack.append(st)
        elif tok in ('</b>', '</span>'):
            stack.pop()
        else:
            segs.append((html.unescape(tok), stack[-1]))
    return segs


def setfont(st, size):
    cr.select_font_face(st['family'], cairo.FONT_SLANT_NORMAL,
                        cairo.FONT_WEIGHT_BOLD if st['bold'] else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size * (0.93 if st['family'] == MONO else 1.0))


def layout(markup, size, width, bold, family, color):
    """Return lines: each a list of (x, text, style, w); and the line height."""
    lines, cur, x = [], [], 0.0
    for txt, st in parse(markup, bold, family, color):
        setfont(st, size)
        toks = [txt] if st['bg'] else re.findall(r'\S+|\s+', txt)
        for t in toks:
            w = cr.text_extents(t).x_advance
            if t.isspace() and not st['bg']:
                if cur:
                    cur.append((x, t, st, w)); x += w
                continue
            if width and cur and x + w > width:
                while cur and cur[-1][1].isspace() and not cur[-1][2]['bg']:
                    x -= cur.pop()[3]
                lines.append((cur, x)); cur, x = [], 0.0
            cur.append((x, t, st, w)); x += w
    while cur and cur[-1][1].isspace() and not cur[-1][2]['bg']:
        x -= cur.pop()[3]
    lines.append((cur, x))
    return lines, size * 1.3


def text(x, y, markup, size, width=None, align='left', color='#1d2430', bold=False,
         family=SANS, spacing=0):
    lines, lh = layout(markup, size, width, bold, family, color)
    for i, (items, lw) in enumerate(lines):
        if align == 'center':
            dx = (width - lw) / 2 if width else -lw / 2
        elif align == 'right':
            dx = (width - lw) if width else -lw
        else:
            dx = 0
        base = y + i * lh + size * 0.98
        for (ix, t, st, w) in items:
            setfont(st, size)
            if st['bg']:
                rrect(x + dx + ix, base - size * 0.86, w, size * 1.12, 1.5, fill=st['bg'])
            cr.set_source_rgb(*rgb(st['color']))
            cr.move_to(x + dx + ix, base)
            cr.show_text(t)
    return len(lines) * lh


def measure(markup, size, width, family=SANS):
    lines, lh = layout(markup, size, width, False, family, '#000000')
    return len(lines) * lh


def rrect(x, y, w, h, r, fill=None, stroke=None, lw=1.0):
    cr.new_path()
    cr.arc(x + w - r, y + r, r, -1.5708, 0)
    cr.arc(x + w - r, y + h - r, r, 0, 1.5708)
    cr.arc(x + r, y + h - r, r, 1.5708, 3.1416)
    cr.arc(x + r, y + r, r, 3.1416, 4.7124)
    cr.close_path()
    if fill:
        cr.set_source_rgb(*rgb(fill))
        cr.fill_preserve() if stroke else cr.fill()
    if stroke:
        cr.set_source_rgb(*rgb(stroke))
        cr.set_line_width(lw)
        cr.stroke()


def code(s):
    return f'<span font_family="{MONO}" foreground="#263b5e">{s}</span>'


def tag(label, color):
    return f'<span background="{color}" foreground="#ffffff" weight="bold"> {label} </span>'


SIMD, CPU, MEM = tag('SIMD', '#2f6fd6'), tag('CPU', '#7a8597'), tag('MEM', '#8a5cc2')

# ---------------------------------------------------------------- header
y = M - 4
y += text(M, y, 'Green9 ISP pipeline on one Cortex-A53 with NEON SIMD (ZCU102)', 14.5, bold=True) + 1
y += text(M, y, f'{code("isp_test_optimisation/src/isp_neon.c")}  ·  640 × 480 Bayer <b>Gb B / R Gr</b> → three RGB planes  ·  '
          'one core at 1.2 GHz, bare metal  ·  processed <b>row by row</b> through small line buffers (no full intermediate frames)  ·  '
          'all integer arithmetic, exact division', 7.6, width=CW, color='#4a5568') + 5

# ---------------------------------------------------------------- KPI row
kpis = [('≈ 8.3 ms', 'Total per frame, AWB statistics through RGB output', 'good'),
        ('≈ 120 fps', 'Frame rate at 640 × 480 on one A53 core', None),
        ('13 + 9 taps', 'Bilateral noise filter: 13 taps red/blue, 9 taps green', None),
        ('8 pixels', 'Per NEON instruction (16-bit lanes, 128-bit registers)', None),
        ('≈ 40 KB', 'Line buffers, all in L1 cache; only raw in and RGB out use DDR', None)]
gap = 7
kw = (CW - gap * (len(kpis) - 1)) / len(kpis)
kh = 39
for i, (v, l, good) in enumerate(kpis):
    x = M + i * (kw + gap)
    rrect(x, y, kw, kh, 5, fill='#f2faf4' if good else '#fafbfc', stroke='#9fd3b0' if good else '#d6dbe3', lw=0.8)
    text(x + 6, y + 3, v, 11.5, bold=True)
    text(x + 6, y + 19, l, 6.0, width=kw - 10, color='#5a6474')
y += kh + 8

# ---------------------------------------------------------------- flow diagram
S = CW / 1000.0       # diagram drawn in a 1000-unit coordinate system
ox, oy = M, y


def D(v):
    return v * S


def box(x, y0, w, h, kind):
    fill, stroke = {'bay': ('#e6f0fc', '#9dbbe3'), 'rgb': ('#fdeee3', '#e9b896'),
                    'io': ('#f0f1f3', '#b9bec7')}[kind]
    rrect(ox + D(x), oy + D(y0), D(w), D(h), D(9), fill=fill, stroke=stroke, lw=1.0)


def ct(cx, yy, s, size, bold=False, color='#1d2430', family=SANS):
    """Centered single-line text; yy is the top of the line in diagram units."""
    text(ox + D(cx), oy + D(yy), s, size, align='center', bold=bold, color=color, family=family)


def badge(cx, yy, label, color, w=50):
    rrect(ox + D(cx - w / 2), oy + D(yy), D(w), D(14), 2, fill=color)
    ct(cx, yy + 1.2, label, 6.2, bold=True, color='#ffffff')


def arrow(points):
    cr.set_source_rgb(*rgb('#4a5568'))
    cr.set_line_width(1.2)
    cr.new_path()
    cr.move_to(ox + D(points[0][0]), oy + D(points[0][1]))
    for px, py in points[1:]:
        cr.line_to(ox + D(px), oy + D(py))
    cr.stroke()
    (x1, y1), (x2, y2) = points[-2], points[-1]
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    tx, ty = ox + D(x2), oy + D(y2)
    L = 6
    cr.new_path()
    cr.move_to(tx, ty)
    cr.line_to(tx - L * math.cos(a - 0.45), ty - L * math.sin(a - 0.45))
    cr.line_to(tx - L * math.cos(a + 0.45), ty - L * math.sin(a + 0.45))
    cr.close_path()
    cr.fill()


T1, T2, T3, TM = 10.0, 7.4, 6.8, 7.6
stages = [
    # x, y, w, kind, title, line2, range, time, badges
    (10, 8, 214, 'io', 'RAW input', 'Bayer Gb B / R Gr, in DDR', 'u16 0..1023', None, [], '614,400 bytes per frame'),
    (262, 8, 214, 'bay', '1  AWB statistics', 'grey-world gains R, B (Q12)', '60 of 240 row pairs',
     '≈ 0.5 ms', [('SIMD', '#2f6fd6', 50), ('+ CPU hist.', '#7a8597', 74)], None),
    (514, 8, 214, 'bay', '2  BLC + DG + unpack', '−64, clamp, split c / g planes', 'u16 0..959',
     '≈ 0.3 ms', [('SIMD', '#2f6fd6', 50)], None),
    (766, 8, 224, 'bay', '3  Green guide', '5×5 green estimate at R/B sites', 'u16 0..959',
     '≈ 0.7 ms', [('SIMD', '#2f6fd6', 50)], None),
    (10, 150, 214, 'bay', '4  BNR red/blue + WB', '13-tap bilateral, × WB gain', 'u16 0..959',
     '≈ 3.0 ms', [('SIMD', '#2f6fd6', 50)], None),
    (262, 150, 214, 'bay', '5  BNR green', 'Green9: 9-tap bilateral', 'u16 0..959',
     '≈ 1.9 ms', [('SIMD', '#2f6fd6', 50)], None),
    (514, 150, 214, 'rgb', '6  Demosaic', '1 → 3 channels (Malvar 5×5)', 'u16 RGB 0..959',
     '≈ 1.9 ms', [('SIMD', '#2f6fd6', 50)], None),
    (766, 150, 224, 'io', 'RGB output', '3 planes R, G, B in DDR', 'u16 RGB 0..959', None, [], '1,843,200 bytes per frame'),
]
for (x, y0, w, kind, t, l2, rng, tm, badges, extra) in stages:
    box(x, y0, w, 104, kind)
    cx = x + w / 2
    ct(cx, y0 + 9, t, T1, bold=True)
    ct(cx, y0 + 32, l2, T2, color='#2d3748')
    ct(cx, y0 + 49, rng, T3, color='#5a6474', family=MONO)
    if tm:
        ct(cx, y0 + 66, tm, TM, bold=True)
    if extra:
        ct(cx, y0 + 66, extra, T2, color='#2d3748')
        ct(cx, y0 + 83, 'read once' if kind == 'io' and y0 < 100 else 'written once, line by line', T2, color='#5a6474')
    if badges:
        total = sum(b[2] for b in badges) + 6 * (len(badges) - 1)
        bx = cx - total / 2
        for label, color, bw in badges:
            badge(bx + bw / 2, y0 + 85, label, color, bw)
            bx += bw + 6

for row_y in (60, 202):
    for x1 in (224, 476, 728):
        arrow([(x1 + 2, row_y), (x1 + 36, row_y)])
arrow([(878, 112), (878, 130), (117, 130), (117, 149)])
text(ox + D(205), oy + D(116), 'blue = Bayer domain, one value per pixel', 6.6, color='#5a6474')
text(ox + D(520), oy + D(116), 'orange = RGB domain, three values per pixel', 6.6, color='#5a6474')

y = oy + D(262) + 2
y += text(M, y, '<b>Figure 1.</b> Green9 stages in execution order with data type, value range and time per frame. Stages 2–6 run interleaved '
          f'row by row (scheduler {code("isp_neon()")}, scalar CPU code). Stage times are estimates: the total frame time split by each stage\'s '
          'instruction count.', 6.5, width=CW, color='#5a6474') + 5

# ---------------------------------------------------------------- table
cols = [('Stage', 62), ('What happens', 160), ('SIMD (NEON) part', 238), ('CPU (scalar) part', 128),
        ('ms', 30), ('Key technique', CW - 62 - 160 - 238 - 128 - 30)]
rows = [
    ('1 AWB',
     'Black level on sample pixels, Gb+Gr brightness, reject saturated/black quads, histogram, percentile clip, gains rq, bq',
     f'{SIMD} {code("vld2q")} de-interleaves 8 quads; {code("vqsubq/vminq")} BLC; {code("vceqq")}+{code("vsubq")} zero count; '
     f'{code("vcltq/vtstq/vandq")} keep test; {code("vbslq")} reject bin; {code("vaddlvq")} lane sum',
     f'{CPU} histogram scatter (2 copies), percentile and gain in double, full-frame retry',
     '≈ 0.5', 'NEON does black level and reject tests for 8 quads; 2 histogram copies avoid store stalls'),
    ('2 BLC + DG',
     'raw − 64, clamp to 959 (gain 1 needs no multiply), split row into green and colour planes',
     f'{SIMD} {code("vld2q_u16")} splits even/odd columns; {code("vqsubq_u16")} (−64, ≥0); {code("vminq_u16")} (≤959); 16 pixels in 10 instructions',
     f'{CPU} edge padding ({code("pad_pair")})',
     '≈ 0.3', 'BLC + DG + split in one pass'),
    ('3 Green guide',
     '(4C + 2·ΣG₄ − ΣC₄) / 8 at every R/B site; edge detector for stage 4',
     f'{SIMD} {code("vaddq")}; {code("vshlq_n")} for ×2, ×4; {code("vqsubq")}; {code("vrshrq_n")} rounded ÷8; {code("vminq")}',
     f'{CPU} mirror padding',
     '≈ 0.7', 'half-width planes, no shuffles'),
    ('4 BNR R/B + WB',
     'Σw·v / Σw over 13 taps; weight from |guide difference| and distance; result × WB gain',
     f'{SIMD} weight = {code("vabdq")} → {code("vqrshrn_n")} → {code("vqtbl1")}; west weights {code("vext_u8")}; '
     f'{code("vmovl")}+{code("vmlaq")} sum; {code("vadd_u8")} Σw; divide: {code("vqtbl4")} reciprocal, {code("vzip1q")}, '
     f'{code("vmull")}, {code("vshrn")}, {code("vmlsq")}, {code("vcgeq")}; gain {code("vmull_n")}+{code("vrshrn")}',
     f'{CPU} row pointers, 2 edge weights per row ({code("weight1")})',
     '≈ 3.0', 'symmetric weights: 6 of 12 computed, north weights stored as bytes; division fused, tables in registers; WB folded in'),
    ('5 BNR green',
     'centre + 8 measured green neighbours (4 diagonal, 4 at distance 2)',
     f'{SIMD} same building blocks as stage 4; two accumulators for the in-order pipeline',
     f'{CPU} 2 edge weights per row',
     '≈ 1.9', 'symmetric weights: 4 of 8 computed, rest reused; division fused'),
    ('6 Demosaic',
     'two missing colours per pixel, Malvar–He–Cutler coefficients ÷16, clamp',
     f'{SIMD} {code("vextq_u16")} for x−1 neighbours; {code("vaddq/vshlq_n/vmulq_n")}; {code("vqsubq")}+{code("vrshrq_n")}+{code("vminq")}; '
     f'{code("vst2q_u16")} re-interleaves the output',
     f'{CPU} row pointers and parity selection',
     '≈ 1.9', 'x−1 neighbours from the previous vector; 2 vectors per iteration'),
    ('Scheduler',
     'decides which row of which stage runs next; ring buffers of 13 / 9 / 5 rows',
     '—',
     f'{CPU} {code("isp_neon()")} loop, {code("reflect()")} at frame edges',
     'small', 'working set stays in L1; only raw in and RGB out touch DDR'),
]

FS = 6.7
PADX, PADY = 3, 2.6
# header
hh = 12
cr.set_source_rgb(*rgb('#edf0f4'))
cr.rectangle(M, y, CW, hh)
cr.fill()
x = M
for name, w in cols:
    text(x + PADX, y + 2, name, 6.6, bold=True, color='#2d3748')
    x += w
y += hh
cr.set_source_rgb(*rgb('#c9d0da'))
cr.set_line_width(0.7)
cr.move_to(M, y); cr.line_to(M + CW, y); cr.stroke()

for r in rows:
    heights = [measure(cell, FS, w - 2 * PADX, ) for cell, (_, w) in zip(r, cols)]
    rh = max(heights) + 2 * PADY
    x = M
    for i, (cell, (_, w)) in enumerate(zip(r, cols)):
        text(x + PADX, y + PADY, cell, FS, width=w - 2 * PADX, bold=(i == 0),
             align='right' if i == 4 else 'left')
        x += w
    y += rh
    cr.set_source_rgb(*rgb('#e3e7ed'))
    cr.set_line_width(0.5)
    cr.move_to(M, y); cr.line_to(M + CW, y); cr.stroke()

# ---------------------------------------------------------------- footer
y += 4
foot = (f'<b>Legend:</b> {SIMD} NEON, 8 pixels (16-bit lanes) per instruction · {CPU} scalar A64 code. Times in ms per frame for Green9. '
        f'<b>Timing note:</b> stage times are estimates; build with {code("-DISP_PROFILE")} to measure them on the board. '
        '<b>Exactness:</b> integer arithmetic throughout; division exact for every value. '
        f'Details: {code("docs/SIMD_ISP_Pipeline.md")}.')
fh = text(M, y, foot, 6.0, width=CW, color='#5a6474')
print(f'content bottom at {y + fh:.1f} pt of {PH - M + 10} available')
surf.finish()
