# Day 7 lab figure, redesigned after Edward Tufte.
# Run: python day7_tufte_figure.py
# Every plotted value is read from day7_results.json.

import json
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import ImageFont

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "day7_results.json").read_text())

FONT_DIR = Path.home() / ".local" / "share" / "fonts" / "et-book"
FONT_FILES = {
    "regular": "et-book-roman-line-figures",
    "bold": "et-book-bold-line-figures",
    "italic": "et-book-display-italic-old-style-figures",
    "display": "et-book-roman-old-style-figures",
}
for name in FONT_FILES.values():
    p = FONT_DIR / f"{name}.ttf"
    if not p.exists():
        FONT_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            f"https://raw.githubusercontent.com/edwardtufte/et-book/gh-pages/et-book/{name}/{name}.ttf", p
        )
FONT = {k: font_manager.FontProperties(fname=str(FONT_DIR / f"{v}.ttf")) for k, v in FONT_FILES.items()}

plt.rcParams.update({"text.parse_math": False, "savefig.facecolor": "white"})

W, H = 1536, 2048
DPI = 100
PT = 72 / DPI
BG = "#ffffff"
INK = "#111111"
TEXT = "#333333"
NOTE = "#4a4a4a"
GRAY = "#b5b5b5"
MID = "#8a8a8a"

fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

texts = []

def text(x, y, s, size=30, color=TEXT, font="regular", ha="left", va="baseline", **kw):
    fp = FONT[font].copy()
    fp.set_size(size * PT)
    t = ax.text(x, y, s, fontproperties=fp, color=color, ha=ha, va=va, zorder=5, **kw)
    texts.append(t)
    return t

def line(xs, ys, color=INK, lw=2, zorder=2, cap="butt"):
    ax.plot(xs, ys, color=color, lw=lw * PT, solid_capstyle=cap, zorder=zorder, clip_on=False)

def dot(x, y, r=7, color=INK, filled=True, zorder=4):
    ax.plot([x], [y], marker="o", markersize=2 * r * PT,
            markerfacecolor=color if filled else BG,
            markeredgecolor=color if not filled else "none",
            markeredgewidth=0 if filled else 2.5 * PT,
            linestyle="none", zorder=zorder, clip_on=False)

def fmt(v, digits=2):
    return f"{v:.{digits}f}"

def width(t):
    fp = t.get_fontproperties()
    # Measure typographic advances, including spaces at either end of a fragment.
    px = fp.get_size_in_points() / PT
    f = ImageFont.truetype(fp.get_file(), size=round(px * 10))
    measure = lambda q: f.getlength(q) / 10
    raw = t.get_text()
    core = raw.strip(" ")
    leading = len(raw) - len(raw.lstrip(" "))
    trailing = len(raw) - len(raw.rstrip(" "))
    space = measure(" ")
    if leading:
        t.set_position((t.get_position()[0] + leading * space, t.get_position()[1]))
    t.set_text(core)
    return (leading + trailing) * space + measure(core)

L, R = 96, 1440


def rich(x, y, parts, size=29, color=NOTE):
    """Place differently styled fragments on one baseline."""
    for s, font, col in parts:
        t = text(x, y, s, size=size, color=col or color, font=font)
        x += width(t)
    return x

def section(y, title, desc=None):
    text(L, y, title, size=45, color=INK, font="bold")
    if desc:
        text(L, y + 43, desc, size=29, color=NOTE, font="italic")

# Header
text(L, 148, "Discovering our first neuron", size=90, color=INK, font="display")
text(L, 207, "GPT-2 small, MLP neuron L0.908", size=36, color=NOTE, font="italic")

# 1. Ranking
section(296, "Searching for a math neuron",
        "Selectivity: mean peak activation on math prompts minus look-alike prompts")

A = 480
B = 984
rank_zero = 280
rank_scale = (R - 115 - rank_zero) / max(row["score"] for row in D["ranking"])
rank_top, rank_step = 390, 39.5

for i, row in enumerate(D["ranking"]):
    y = rank_top + i * rank_step
    target = row["neuron"] == "L0.908"
    end = rank_zero + row["score"] * rank_scale
    col = INK if target else GRAY
    text(L, y, row["neuron"], size=30, color=INK if target else TEXT,
         font="bold" if target else "regular", va="center_baseline")
    line([rank_zero, end], [y, y], color=col, lw=5 if target else 3.2)
    dot(end, y, r=8.5 if target else 6.3, color=col)
    text(end + 20, y, fmt(row["score"]), size=30, color=INK if target else TEXT,
         font="bold" if target else "regular", va="center_baseline")

line([rank_zero, rank_zero], [rank_top - 16, rank_top + 9 * rank_step + 16], color=MID, lw=1.5)

# A note in the open area beside the descending ranking.
note_x = 1058
for k, note in enumerate([
    "A high score gives us",
    "a candidate. Real text will",
    "show what it responds to.",
]):
    text(note_x, rank_top + (6 + k) * rank_step - 4, note,
         size=30, color=NOTE, font="italic")

# 2. Token types: small multiples
section(838, "Where do the two neurons fire?",
        f"Mean activation by token type, across {D['corpus_tokens']:,} tokens of real text from pile-10k")

cats = [
    ("digit, leading space", "digit with leading space"),
    ("digit, no leading space", "digit without leading space"),
    ("lone space", "lone space"),
    ("not a digit", "any other token"),
]
panels = [
    ("L0.908", A, INK, "A digit detector, not a math neuron."),
    ("L0.763", B, "#707070", "Responds to digits after a space."),
]
tok_top, tok_step = 1008, 54
tok_scale = 91

for j, (_, label) in enumerate(cats):
    text(L, tok_top + j * tok_step, label, size=30, color=TEXT, va="center_baseline")

for neuron, zero, col, note in panels:
    target = neuron == "L0.908"
    text(zero, 934, neuron, size=34, color=INK, font="bold")
    text(zero, 968, note, size=28, color=NOTE, font="italic")
    line([zero, zero], [tok_top - 20, tok_top + 3 * tok_step + 20], color=MID, lw=1.5)
    for j, (key, _) in enumerate(cats):
        y = tok_top + j * tok_step
        v = D[f"{neuron}_corpus"][key]["mean"]
        end = zero + v * tok_scale
        strong = v > 1
        c = col if strong else GRAY
        line([zero, end], [y, y], color=c, lw=5 if (strong and target) else (4 if strong else 3))
        dot(end, y, r=7.5 if strong else 5.5, color=c)
        label_x = (end if v >= 0 else zero) + 18
        text(label_x, y, fmt(v), size=30, color=INK if strong else TEXT,
             font="bold" if (strong and target) else "regular", va="center_baseline")

controls = {c["label"]: c for c in D["controls_prompts"]}

def control_value(label, token):
    return next(t[1] for t in controls[label]["tokens"] if t[0].strip() == token)

digit_value = control_value("digit in the middle, leading space", "12")
word_value = control_value("number word", "twelve")
cy = 1242

def control_sentence(x, y, label, token, value):
    prompt = controls[label]["prompt"]
    active = value > 1
    t = text(x, y, prompt, size=29, color=INK if active else TEXT)
    before = prompt.split(token)[0]
    fnt = ImageFont.truetype(FONT["regular"].get_file(), size=290)
    left = (fnt.getlength(before.rstrip()) + fnt.getlength(" ")) / 10
    tw = fnt.getlength(token) / 10
    line([x + left, x + left + tw], [y + 8, y + 8],
         color=INK if active else GRAY, lw=3.5 if active else 2.5)
    x += width(t) + 15
    v = text(x, y, fmt(value), size=29, color=INK if active else TEXT,
             font="bold" if active else "regular")
    return x + width(v)

intro = text(L, cy, "Control, L0.908:", size=29, color=NOTE)
first_end = control_sentence(L + width(intro) + 14, cy, "digit in the middle, leading space", "12", digit_value)
second_start = len(texts)
second_lines = len(ax.lines)
second_end = control_sentence(0, cy, "number word", "twelve", word_value)
shift = R - second_end
for t in texts[second_start:]:
    px, py = t.get_position()
    t.set_position((px + shift, py))
for ln in ax.lines[second_lines:]:
    ln.set_xdata([xx + shift for xx in ln.get_xdata()])

# 3. Causal checks
section(1320, "What happens when we change them?")

ab = D["ablation_target"]["kl_next_digit"]
rnd = D["ablation_random"]["kl_next_digit"]
n_rnd = len(D["ablation_random_neurons"])

kl_title_end = rich(L, 1370, [("Turn off L0.908", "bold", INK)], size=34)
text(kl_title_end + 24, 1370, "Change in predictions just before a digit (KL divergence)", size=28, color=NOTE, font="italic")

kl_scale = 600 / ab
for j, (label, v, target) in enumerate([
    ("L0.908", ab, True),
    (f"{n_rnd} random layer 0 neurons", rnd, False),
]):
    y = 1417 + j * 45
    text(L, y, label, size=30, color=INK if target else TEXT,
         font="bold" if target else "regular", va="center_baseline")
    end = A + v * kl_scale
    col = INK if target else GRAY
    line([A, end], [y, y], color=col, lw=5 if target else 3.2)
    dot(end, y, r=8 if target else 6.3, color=col)
    t = text(end + 20, y, fmt(v, 4), size=30, color=INK if target else TEXT,
             font="bold" if target else "regular", va="center_baseline")
    if not target:
        text(end + 20 + width(t) + 10, y, "average", size=28, color=NOTE,
             font="italic", va="center_baseline")
line([A, A], [1398, 1481], color=MID, lw=1.5)

text(R, 1462,
     f"Without L0.908, {D['ablation_target']['top1_unchanged'] * 100:.1f}% of top predictions stay the same",
     size=28, color=NOTE, font="italic", ha="right", va="center_baseline")

# The two interventions, shown as slopegraphs.
C1, C2 = L, 774
top_title = 1558

text(C1, top_title, "Force L0.908 to 7", size=34, color=INK, font="bold")
text(C1, top_title + 40, "Probability of a digit next, on prompts without digits", size=28, color=NOTE, font="italic")

text(C2, top_title, "Turn off L0.763 on counting prompts", size=34, color=INK, font="bold")
text(C2, top_title + 40, "Probability of the next correct number", size=28, color=NOTE, font="italic")

sb, stt = 1924, 1680
hx = 1646

# Clamp slope
x0, x1 = 214, 484
S = D["steering"]
def yc(v):
    return sb - (v / 0.027) * (sb - stt)

text(x0, hx, "before", size=28, color=NOTE, font="italic", ha="center")
text(x1, hx, "after", size=28, color=NOTE, font="italic", ha="center")

line([x0, x1], [yc(S["base"]), yc(S["random neuron clamp 7.0"])], color="#888888", lw=3.5, cap="round")
line([x0, x1], [yc(S["base"]), yc(S["clamp 7.0"])], color=INK, lw=5, cap="round", zorder=3)
dot(x1, yc(S["random neuron clamp 7.0"]), r=7, color="#666666", filled=False)
dot(x0, yc(S["base"]), r=8, color=INK)
dot(x1, yc(S["clamp 7.0"]), r=8.5, color=INK)

text(x0 - 18, yc(S["base"]), fmt(S["base"], 4), size=29, color=INK, ha="right", va="center_baseline")

text(x1 + 20, yc(S["clamp 7.0"]) - 15, fmt(S["clamp 7.0"], 4), size=30, color=INK, font="bold", va="center_baseline")
text(x1 + 20, yc(S["clamp 7.0"]) + 20, "L0.908", size=28, color=INK, va="center_baseline")
text(x1 + 20, yc(S["random neuron clamp 7.0"]) - 30, fmt(S["random neuron clamp 7.0"], 4),
     size=30, color=TEXT, va="center_baseline")
text(x1 + 20, yc(S["random neuron clamp 7.0"]) + 4, "random neuron", size=28, color=NOTE, va="center_baseline")

# Spacing slope
x2, x3 = 864, 1318
SP0 = D["spacing"]["base | counting"]
SP1 = D["spacing"]["ablate L0.763 | counting"]
def ys(v):
    return sb - v * (sb - stt)

text(x2, hx, "before", size=28, color=NOTE, font="italic", ha="center")
text(x3, hx, "after", size=28, color=NOTE, font="italic", ha="center")

SECOND = "#666666"
line([x2, x3], [ys(SP0["unspaced"]), ys(SP1["unspaced"])], color="#777777", lw=3.8, cap="round")
line([x2, x3], [ys(SP0["spaced"]), ys(SP1["spaced"])], color=INK, lw=5, cap="round", zorder=3)
dot(x2, ys(SP0["spaced"]), r=8, color=INK)
dot(x3, ys(SP1["spaced"]), r=8, color=INK)
dot(x2, ys(SP0["unspaced"]), r=7, color=SECOND, filled=False)
dot(x3, ys(SP1["unspaced"]), r=7, color=SECOND, filled=False)

text(x2 - 18, ys(SP0["spaced"]), fmt(SP0["spaced"], 3), size=29, color=INK, ha="right", va="center_baseline")
text(x2 - 18, ys(SP0["unspaced"]), fmt(SP0["unspaced"], 3), size=29, color=TEXT, ha="right", va="center_baseline")

ry = ys(SP1["spaced"])
ly = ys(SP1["unspaced"])

text(x3, ry - 86, "with leading space", size=29, color=INK, ha="right", va="center_baseline")
text(x3, ly + 80, "without leading space", size=29, color=TEXT, ha="right", va="center_baseline")

text(x3 + 20, ry - 17, fmt(SP1["spaced"], 3), size=29, color=INK, font="bold", va="center_baseline")
text(x3 + 20, ly + 17, fmt(SP1["unspaced"], 3), size=29, color=TEXT, va="center_baseline")

text(R, 1990, "@mariodelgado", size=26, color=NOTE, ha="right")

def check_layout():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in texts]
    issues = 0
    for i, (t, box) in enumerate(zip(texts, boxes)):
        if box.x0 < L - 2 or box.x1 > R + 2 or box.y0 < 35 or box.y1 > H - 35:
            issues += 1
            print("OUTSIDE", repr(t.get_text()), [round(v, 1) for v in box.extents])
        if t.get_fontsize() / PT < 25.99:
            issues += 1
            print("SMALL", repr(t.get_text()), t.get_fontsize() / PT)
        for j in range(i + 1, len(texts)):
            c = boxes[j]
            ox = min(box.x1, c.x1) - max(box.x0, c.x0)
            oy = min(box.y1, c.y1) - max(box.y0, c.y0)
            if ox > 1 and oy > 1:
                issues += 1
                print("OVERLAP", repr(t.get_text()), repr(texts[j].get_text()), round(ox, 1), round(oy, 1))
    # Check that plotted lines do not run through text.
    for ln in ax.lines:
        pts = ln.get_xydata()
        if len(pts) < 2:
            continue
        hit = set()
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            steps = max(2, int(max(abs(xb - xa), abs(yb - ya))))
            for k in range(steps + 1):
                u = k / steps
                xx = xa + (xb - xa) * u
                yy = H - (ya + (yb - ya) * u)
                for i, box in enumerate(boxes):
                    if box.x0 + 1 < xx < box.x1 - 1 and box.y0 + 1 < yy < box.y1 - 1:
                        hit.add(i)
        for i in sorted(hit):
            issues += 1
            print("LINE THROUGH TEXT", repr(texts[i].get_text()))
    print("layout issues:", issues)
    if issues:
        raise RuntimeError("Fix layout issues before saving.")


def verify_data():
    """Assert that the displayed measurements are those recorded by the lab."""
    expected = {}
    for row in D["ranking"]:
        expected[f"ranking {row['neuron']}"] = (row["score"], fmt(row["score"]))
    for neuron in ["L0.908", "L0.763"]:
        for key, _ in cats:
            v = D[f"{neuron}_corpus"][key]["mean"]
            expected[f"{neuron} {key}"] = (v, fmt(v))
    expected.update({
        "ablation KL": (ab, fmt(ab, 4)),
        "random ablation KL": (rnd, fmt(rnd, 4)),
        "clamp before": (S["base"], fmt(S["base"], 4)),
        "clamp after": (S["clamp 7.0"], fmt(S["clamp 7.0"], 4)),
        "random clamp": (S["random neuron clamp 7.0"], fmt(S["random neuron clamp 7.0"], 4)),
        "spaced before": (SP0["spaced"], fmt(SP0["spaced"], 3)),
        "spaced after": (SP1["spaced"], fmt(SP1["spaced"], 3)),
        "unspaced before": (SP0["unspaced"], fmt(SP0["unspaced"], 3)),
        "unspaced after": (SP1["unspaced"], fmt(SP1["unspaced"], 3)),
    })
    displayed = [t.get_text() for t in texts]
    for name, (value, label) in expected.items():
        assert label in displayed, (name, value, label)
        print(f"{name}: {value} -> {label}")


if __name__ == "__main__":
    verify_data()
    check_layout()
    fig.savefig(HERE / "day7_first_neuron_tufte.png", dpi=100, facecolor=BG)
    fig.savefig(HERE / "day7_first_neuron_tufte@2x.png", dpi=200, facecolor=BG)
