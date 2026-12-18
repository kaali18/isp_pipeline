#!/usr/bin/env python3
"""Small Markdown -> PDF converter for the documents in this folder (needs only pycairo).

Usage:  python3 md2pdf.py SIMD_ISP_Pipeline.md SIMD_ISP_Pipeline.pdf

Supports the subset these documents use: # / ## / ### headings, paragraphs,
**bold**, *italic*, `code`, [links](target) (rendered as text), "- " and "1. "
lists, pipe tables with :--- / ---: alignment, fenced code blocks (diagrams are
kept character-exact in a monospace font, shrunk to fit the page width) and
--- rules. A4 portrait, running header and page numbers.
"""
import html
import re
import sys

import cairo

SRC, OUT = sys.argv[1], sys.argv[2]
PW, PH = 595.28, 841.89                    # A4 portrait in points
ML, MR, MT, MB = 52, 52, 58, 54
CW = PW - ML - MR
SANS, MONO = 'DejaVu Sans', 'DejaVu Sans Mono'
BODY, LEAD = 9.0, 1.45                     # body size and line spacing factor
INK, MUTED, RULE = '#1d2430', '#5a6474', '#d5dae2'
CODE_INK = '#1f3a68'

lines_md = open(SRC, encoding='utf-8').read().split('\n')
TITLE = next((l[2:].strip() for l in lines_md if l.startswith('# ')), SRC)

surf = cairo.PDFSurface(OUT, PW, PH)
surf.set_metadata(cairo.PDFMetadata.TITLE, TITLE)
cr = cairo.Context(surf)


def rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


# ------------------------------------------------------------------ inline markup
def inline(s):
    """Markdown inline syntax -> the small markup understood by parse()."""
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return f'\x00{len(codes) - 1}\x00'

    s = re.sub(r'`([^`]+)`', keep, s)
    s = html.escape(s.replace('\\|', '|'), quote=False)
    s = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<i>\1</i>', s)
    return re.sub('\x00(\\d+)\x00', lambda m: f'<span font_family="{MONO}" foreground="{CODE_INK}">'
                  f'{html.escape(codes[int(m.group(1))].replace(chr(92) + "|", "|"), quote=False)}</span>', s)


TAG_RE = re.compile(r'(<b>|</b>|<i>|</i>|<span[^>]*>|</span>)')


def parse(markup, bold=False, color=INK, family=SANS):
    segs, stack = [], [{'bold': bold, 'italic': False, 'family': family, 'color': color}]
    for tok in TAG_RE.split(markup):
        if not tok:
            continue
        if tok in ('<b>', '<i>'):
            st = dict(stack[-1]); st['bold' if tok == '<b>' else 'italic'] = True; stack.append(st)
        elif tok.startswith('<span'):
            st = dict(stack[-1])
            for k, v in re.findall(r'(\w+)="([^"]*)"', tok):
                if k == 'font_family': st['family'] = v
                elif k == 'foreground': st['color'] = v
            stack.append(st)
        elif tok in ('</b>', '</i>', '</span>'):
            if len(stack) > 1:
                stack.pop()
        else:
            segs.append((html.unescape(tok), stack[-1]))
    return segs


def setfont(st, size):
    cr.select_font_face(st['family'],
                        cairo.FONT_SLANT_ITALIC if st['italic'] else cairo.FONT_SLANT_NORMAL,
                        cairo.FONT_WEIGHT_BOLD if st['bold'] else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size * (0.92 if st['family'] == MONO else 1.0))


def wrap(markup, size, width, bold=False, color=INK):
    """Word-wrap rich text. Returns (lines, longest_word); a line is (items, width)."""
    lines, cur, x, longest = [], [], 0.0, 0.0
    for txt, st in parse(markup, bold, color):
        setfont(st, size)
        for t in re.findall(r'\S+|\s+', txt):
            w = cr.text_extents(t).x_advance
            if t.isspace():
                if cur:
                    cur.append((x, t, st, w)); x += w
                continue
            longest = max(longest, w)
            if width and cur and x + w > width + 0.01:
                while cur and cur[-1][1].isspace():
                    x -= cur.pop()[3]
                lines.append((cur, x)); cur, x = [], 0.0
            cur.append((x, t, st, w)); x += w
    while cur and cur[-1][1].isspace():
        x -= cur.pop()[3]
    lines.append((cur, x))
    return lines, longest


def draw_line(items, x, y, size, align='left', width=0, lw=0):
    dx = (width - lw) if align == 'right' else ((width - lw) / 2 if align == 'center' else 0)
    for (ix, t, st, w) in items:
        if t.isspace():
            continue
        setfont(st, size)
        cr.set_source_rgb(*rgb(st['color']))
        cr.move_to(x + dx + ix, y + size * 0.95)
        cr.show_text(t)


# ------------------------------------------------------------------ page flow
class Flow:
    def __init__(self):
        self.page = 0
        self.y = 0
        self.new_page()

    def new_page(self):
        if self.page:
            cr.show_page()
        self.page += 1
        self.y = MT
        # running header and footer
        cr.select_font_face(SANS, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        cr.set_font_size(7)
        cr.set_source_rgb(*rgb(MUTED))
        if self.page > 1:
            cr.move_to(ML, MT - 24)
            cr.show_text(TITLE)
            cr.set_source_rgb(*rgb(RULE)); cr.set_line_width(0.5)
            cr.move_to(ML, MT - 18); cr.line_to(PW - MR, MT - 18); cr.stroke()
        cr.set_source_rgb(*rgb(MUTED))
        t = f'{self.page}'
        cr.move_to(PW / 2 - cr.text_extents(t).x_advance / 2, PH - MB + 26)
        cr.show_text(t)

    def room(self):
        return PH - MB - self.y

    def need(self, h):
        if h > self.room():
            self.new_page()


F = Flow()


def rule(y, color=RULE, lw=0.6, x0=ML, x1=PW - MR):
    cr.set_source_rgb(*rgb(color)); cr.set_line_width(lw)
    cr.move_to(x0, y); cr.line_to(x1, y); cr.stroke()


# ------------------------------------------------------------------ blocks
def paragraph(text, size=BODY, indent=0, marker=None, gap=5.5, color=INK):
    lines, _ = wrap(inline(text), size, CW - indent, color=color)
    lh = size * LEAD
    for i, (items, lw) in enumerate(lines):
        F.need(lh)
        if i == 0 and marker:
            setfont({'family': SANS, 'bold': False, 'italic': False}, size)
            cr.set_source_rgb(*rgb(INK))
            mw = cr.text_extents(marker).x_advance
            cr.move_to(ML + indent - 5 - mw, F.y + size * 0.95)   # right-aligned marker
            cr.show_text(marker)
        draw_line(items, ML + indent, F.y, size)
        F.y += lh
    F.y += gap


def heading(level, text):
    size = {1: 19, 2: 14, 3: 11}[level]
    before = {1: 0, 2: 14, 3: 9}[level]
    lines, _ = wrap(inline(text), size, CW, bold=True, color='#14213d')
    h = len(lines) * size * 1.3
    if F.y > MT:
        F.y += before
    F.need(h + 60)                       # keep the heading with what follows
    for items, lw in lines:
        draw_line(items, ML, F.y, size)
        F.y += size * 1.3
    if level <= 2:
        rule(F.y + 1, '#b9c2cf' if level == 2 else '#14213d', 0.7 if level == 2 else 1.2)
        F.y += 7
    else:
        F.y += 3


def code_block(lines):
    lines = [l.replace('\t', '    ') for l in lines] or ['']
    longest = max(len(l) for l in lines)
    size = min(7.9, (CW - 16) / max(1, longest) / 0.602 / 0.92)   # mono advance ~0.602 em
    # Box-drawing diagrams need rows that touch, so their vertical lines join up.
    boxy = any(ch in l for l in lines for ch in '│┌┐└┘├┬┴─')
    lh = size * (1.08 if boxy else 1.34)
    pad = 6
    i = 0
    F.y += 1
    whole = len(lines) * lh + 2 * pad
    if len(lines) <= 30 and whole > F.room():
        F.new_page()                     # keep short blocks (diagrams) in one piece
    while i < len(lines):
        fit = int((F.room() - 2 * pad) // lh)
        if fit < min(3, len(lines) - i):
            F.new_page()
            continue
        chunk = lines[i:i + fit]
        h = len(chunk) * lh + 2 * pad
        cr.set_source_rgb(*rgb('#f5f7fa')); cr.rectangle(ML, F.y, CW, h); cr.fill()
        cr.set_source_rgb(*rgb('#dde2ea')); cr.set_line_width(0.6); cr.rectangle(ML, F.y, CW, h); cr.stroke()
        cr.select_font_face(MONO, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        cr.set_font_size(size * 0.92)
        cr.set_source_rgb(*rgb('#22304a'))
        for k, l in enumerate(chunk):
            cr.move_to(ML + 8, F.y + pad + k * lh + size * 0.92)
            cr.show_text(l)
        F.y += h
        i += len(chunk)
        if i < len(lines):
            F.new_page()
    F.y += 7


def split_row(line):
    cells = re.split(r'(?<!\\)\|', line.strip())
    if cells and cells[0].strip() == '':
        cells = cells[1:]
    if cells and cells[-1].strip() == '':
        cells = cells[:-1]
    return [c.strip() for c in cells]


def table(rows):
    header, spec, body = split_row(rows[0]), split_row(rows[1]), [split_row(r) for r in rows[2:]]
    n = len(header)
    body = [(r + [''] * n)[:n] for r in body]
    align = ['right' if s.strip().endswith(':') and not s.strip().startswith(':') else
             'center' if s.strip().startswith(':') and s.strip().endswith(':') else 'left' for s in spec]
    align = (align + ['left'] * n)[:n]
    show_header = any(h for h in header)
    pad_x, pad_y = 4.5, 3.0
    for size in (8.0, 7.6, 7.2, 6.8, 6.4):
        cells = [[inline(c) for c in header]] + [[inline(c) for c in r] for r in body]
        nat, minw = [0.0] * n, [0.0] * n
        for ri, r in enumerate(cells):
            for j, c in enumerate(r):
                ls, longest = wrap(c, size, None, bold=(ri == 0))
                nat[j] = max(nat[j], ls[0][1] + 2 * pad_x)
                minw[j] = max(minw[j], longest + 2 * pad_x)
        if sum(minw) <= CW or size == 6.4:
            break
    if sum(nat) <= CW:
        widths = nat if sum(nat) < 0.55 * CW else [w * CW / sum(nat) for w in nat]
    else:
        extra = CW - sum(minw)
        flex = [max(0.0, a - b) for a, b in zip(nat, minw)]
        widths = [m + (extra * f / sum(flex) if sum(flex) else 0) for m, f in zip(minw, flex)]
    tw = sum(widths)
    lh = size * 1.36

    def layout_row(r, bold):
        out = [wrap(c, size, w - 2 * pad_x, bold=bold)[0] for c, w in zip(r, widths)]
        return out, max(len(o) for o in out) * lh + 2 * pad_y

    def draw_row(laid, h, is_header):
        if is_header:
            cr.set_source_rgb(*rgb('#edf0f4')); cr.rectangle(ML, F.y, tw, h); cr.fill()
        x = ML
        for j, ls in enumerate(laid):
            for k, (items, lw) in enumerate(ls):
                draw_line(items, x + pad_x, F.y + pad_y + k * lh, size, align[j], widths[j] - 2 * pad_x, lw)
            x += widths[j]
        F.y += h
        rule(F.y, '#c3cad5' if is_header else '#e3e7ed', 0.6 if is_header else 0.45, ML, ML + tw)

    head = layout_row(cells[0], True) if show_header else None
    first = layout_row(cells[1], False) if len(cells) > 1 else None
    F.need((head[1] if head else 0) + (first[1] if first else 0))
    if head:
        rule(F.y, '#c3cad5', 0.6, ML, ML + tw)
        draw_row(*head, True)
    else:
        rule(F.y, '#c3cad5', 0.6, ML, ML + tw)
    for r in cells[1:]:
        laid, h = layout_row(r, False)
        if h > F.room():
            F.new_page()
            if head:
                rule(F.y, '#c3cad5', 0.6, ML, ML + tw)
                draw_row(*head, True)
        draw_row(laid, h, False)
    F.y += 9


# ------------------------------------------------------------------ block parser
i, N = 0, len(lines_md)
while i < N:
    line = lines_md[i]
    s = line.strip()
    if not s:
        i += 1
    elif s.startswith('```'):
        j = i + 1
        while j < N and not lines_md[j].strip().startswith('```'):
            j += 1
        code_block(lines_md[i + 1:j])
        i = j + 1
    elif re.match(r'^#{1,3} ', s):
        level = len(s) - len(s.lstrip('#'))
        heading(level, s[level:].strip())
        i += 1
    elif s == '---':
        F.y += 4; F.need(12); rule(F.y + 2, RULE, 0.6); F.y += 10
        i += 1
    elif s.startswith('|'):
        j = i
        while j < N and lines_md[j].strip().startswith('|'):
            j += 1
        table(lines_md[i:j])
        i = j
    elif re.match(r'^(- |\d+\. )', s):
        items = []
        while i < N and lines_md[i].strip() and not lines_md[i].strip().startswith(('```', '|', '#')):
            t = lines_md[i].strip()
            m = re.match(r'^(- |(\d+)\. )(.*)', t)
            if m:
                items.append(['•' if m.group(1) == '- ' else f'{m.group(2)}.', m.group(3)])
            elif items:
                items[-1][1] += ' ' + t
            i += 1
        for k, (mk, t) in enumerate(items):
            paragraph(t, indent=20, marker=mk, gap=2.0 if k < len(items) - 1 else 5.5)
    else:
        buf = []
        while i < N and lines_md[i].strip() and not re.match(r'^(```|#{1,3} |\||- |\d+\. |---$)', lines_md[i].strip()):
            buf.append(lines_md[i].strip())
            i += 1
        paragraph(' '.join(buf))

surf.finish()
print(f'{OUT}: {F.page} pages')
