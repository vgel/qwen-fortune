# Canvas methods from slime/figures/poster.py. Run beside the archived data.
import json
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp_fortune import DATA, fortune_change, jsonl, nearest_shape
from exp_fortune import TEMPLATES as ARCS

FONT = "Fira Sans"
INK = "#1f1f1e"
ORDER = list(ARCS)[:6]
SHAPES = dict(
    zip(
        ORDER,
        [
            (x,)
            for x in [
                "Rags to riches",
                "Riches to rags",
                "Man in a hole",
                "Icarus",
                "Cinderella",
                "Oedipus",
            ]
        ],
    )
)


@dataclass
class Canvas:
    fig: plt.Figure
    ax: plt.Axes

    def extent(self, artist) -> tuple[float, float]:
        bb = artist.get_window_extent(self.fig.canvas.get_renderer())
        (x0, y0), (x1, y1) = self.ax.transData.inverted().transform(
            [(bb.x0, bb.y0), (bb.x1, bb.y1)]
        )
        return x1 - x0, y1 - y0

    def text(
        self,
        x,
        y,
        s,
        size=13,
        color=INK,
        weight="normal",
        style="normal",
        ha="left",
        va="top",
    ):
        return self.ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight=weight,
            style=style,
            ha=ha,
            va=va,
            family=FONT,
            zorder=3,
        )

    def image(self, img, x, y, h):
        """Draw img with its top-left at (x, y), h inches tall; returns its width."""
        w = h * img.shape[1] / img.shape[0]
        self.ax.imshow(
            img, extent=(x, x + w, y - h, y), zorder=3, interpolation="antialiased"
        )
        return w


from pathlib import Path

from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image

W, H = 20.5, 15.75
ink = "#182438"
mute = "#526175"
blue = "#2164BD"
purple = "#733FAB"
line = "#CDD6E1"
grey = "#77879A"
dim = "#EDF2F7"
root = Path(__file__).resolve().parent
QWEN_IMG = plt.imread(DATA / "assets" / "qwen.png")
COMPUTER = plt.imread(DATA / "assets" / "computer.png")
SAD_IMG = plt.imread(DATA / "assets" / "qwen-sad.png")
S = {}
T = [
    dict(r, shape=r["trunc"], curve=r["curve_trunc_smooth"])
    for r in json.loads((DATA / "derived" / "trace_shapes.json").read_text())
]



def steering_dose():
    """[(alpha, mean change, SE, n)] for the story-steering vector, from the blind reads."""
    by = {}
    for r in jsonl(DATA / "steer" / "steered.jsonl"):
        if (d := fortune_change(r)) is not None:
            by.setdefault(r["alpha"], []).append(d)
    return [[a, float(np.mean(v)), float(np.std(v, ddof=1) / len(v) ** 0.5), len(v)] for a, v in sorted(by.items())]


def random_dose():
    """{alpha: mean over random vectors, 5th and 95th percentiles of the per-vector means, number of vectors}."""
    by = {}
    for r in jsonl(DATA / "steer" / "random.jsonl"):
        if (d := fortune_change(r)) is not None:
            by.setdefault((r["alpha"], r["dir"]), []).append(d)
    out = {}
    for alpha in (-1.0, 1.0):
        m = np.sort([np.mean(v) for (a, _), v in by.items() if a == alpha])
        out[alpha] = {"dir_mean": float(m.mean()), "dir_p5": float(m[int(0.05 * len(m))]),
                      "dir_p95": float(m[int(0.95 * len(m)) - 1]), "n_dirs": len(m)}
    return out


dose = {"fortune_level": steering_dose()}
correct = 0
observations = {}
for row in json.loads((DATA / "derived" / "story_reads.json").read_text()):
    observations.setdefault(row["story"], []).append(row)
assert len(observations) == 938
ORDER = ORDER[:6]
traces = {key: [] for key in ORDER}
for rows in observations.values():
    rows.sort(key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(rows[0]["n"]))
    v = [r["pred"] for r in rows]
    k = rows[0]["shape"]
    if k not in ORDER:
        continue
    shape, curve = nearest_shape(v)
    correct += shape == k
    traces[k].append(curve)
print("correct", correct)
assert sum(map(len, traces.values())) == 938 and round(100 * correct / 938) == 70
assert len(T) == len({r["id"] for r in T}) == 485
for key in ORDER + ["unclassified"]:
    g = [r for r in T if r["shape"] == key]
    print(key, len(g), sum(r["errors"] > 0 for r in g))
for r in T:
    scores = sorted([(np.corrcoef(r["curve"], ARCS[k])[0, 1], k) for k in ORDER])
    a, k = scores[-1]
    assert r["shape"] == (
        k if a >= 0.5 and a - scores[-2][0] >= 0.1 else "unclassified"
    )


def normalized(v):
    a = np.array(v)
    return (a - a.mean()) / a.std()


for k, g in traces.items():
    traces[k] = [normalized(v) for v in g]
    S[k] = dict(pred=np.mean(traces[k], 0))
for r in T:
    r["curve"] = normalized(r["curve"])


def tx(x, y, s, n=15, c=ink, b=False, a="left"):
    return cv.text(
        x,
        H - y,
        s,
        size=n,
        color=c,
        weight="bold" if b else "normal",
        ha=a,
        va="center",
    )


def rect(x, y, w, h, c, r=0):
    ax.add_patch(
        FancyBboxPatch(
            (x, H - y - h),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=c,
            ec="none",
        )
    )


def curve(x, y, w, h, vals, c, lw=3, alpha=1):
    ax.plot(
        np.linspace(x, x + w, len(vals)),
        H - y - h + h * (np.array(vals) + 3) / 6,
        color=c,
        lw=lw,
        alpha=alpha,
        solid_capstyle="round",
        zorder=2,
    )


def speech(x, y, w, k, label, body, n=15, tool=False):
    col = purple if k == 2 else ink
    if k == 0:
        cv.image(COMPUTER, x + 1.27, H - y + 0.51, 0.90)
    else:
        cv.image([None, QWEN_IMG, SAD_IMG][k], x + 1.27, H - y + 0.45, 0.90)
    tx(x + 1.19, y, label, 13, col, True, "right")
    z = x + 2.04
    bg = "#F1EBFA" if k == 2 else dim
    rect(z, y - 0.46, w - 2.04, 0.92, bg, 0.12)
    ax.add_patch(
        Polygon([(z, H - y + 0.1), (z - 0.14, H - y), (z, H - y - 0.1)], color=bg)
    )
    if tool:
        rect(z + 0.14, y - 0.38, 1.04, 0.23, "#E1D3F6" if k == 2 else "#D9E2EE", 0.05)
        tx(z + 0.66, y - 0.265, "TOOL RESULT", 10.5, purple if k == 2 else "#394C62", True, "center")
    tx(z + 0.14, y + (0.12 if tool else 0), body, n, ink)


def percent(count, total):
    return f"{count / total:.0%}" if count in (0, total) else f"{count / total:.1%}"

def render(mode):
    global ax, cv
    fig = plt.figure(figsize=(W, H), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    cv = Canvas(fig, ax)
    tx(
        0.46,
        0.53,
        "Qwen3.6-27B tracks Vonnegut’s story shapes, including in coding sessions",
        34,
        ink,
        True,
    )
    tx(
        0.5,
        1.12,
        "One vector learned from children’s stories tracks fortune and steers what Qwen predicts next.",
        17,
        mute,
    )
    L = 0.42
    R = 12
    A = 10.88
    B = 8.08
    for x, w, c, s in [
        (L, A, blue, "Reading fortune"),
        (R, B, purple, "Story steering"),
    ]:
        rect(x, 1.62, w, 0.05, c)
        tx(x, 2.03, s, 22, c, True)
    rect(11.65, 1.62, 0.018, 13.22, line)
    rect(0.42, 8.19, 19.66, 0.022, line)
    tx(L, 2.48, "In the 1940s, author Kurt Vonnegut proposed graphing a hero’s ups and downs to draw a story’s shape.", 15)
    tx(L, 2.79, "The University of Chicago unanimously rejected his master’s thesis proposal in anthropology.", 15)
    tx(L, 3.10, "Reagan et al. (2016) found six shapes in fiction, including Vonnegut’s “Man in a hole” and “Cinderella.”", 15)
    tx(L, 3.41, "GPT-6.3 Astra wrote 938 children’s stories. For each one, we gave it one of these six shapes to follow.", 15)
    tx(L, 3.82, "Fixed shape templates", 14, grey, True)
    tx(L + 2.58, 3.82, "Individual stories", 14, "#568AC7", True)
    tx(L + 4.77, 3.82, "Mean on held-out premises", 14, blue, True)
    for i, k in enumerate(ORDER):
        w = A / 6
        x = L + i * w
        tx(x + w / 2, 4.21, SHAPES[k][0], 13.6, ink, True, "center")
        for story in traces[k]:
            curve(x + 0.12, 4.45, w - 0.24, 1.68, story, "#64A4EA", 0.85, 0.105)
        curve(x + 0.12, 4.45, w - 0.24, 1.68, normalized(ARCS[k]), "#9DA7B2", 3.9)
        curve(x + 0.12, 4.45, w - 0.24, 1.68, S[k]["pred"], blue)
    tx(L, 6.42, "Gemini rated the hero’s chances of success after each sentence. We built the story steering vector",
       15.5)
    tx(L, 6.76, "by subtracting Qwen’s mean activation at bad moments from its mean at good moments.", 15.5)
    tx(L, 7.10, "The blue curves show Qwen’s activations projected onto that vector for held-out stories.", 15.5)
    tx(
        L,
        7.73,
        "The closest shape matches the request in 655 of 938 stories (69.8% vs. 16.7% by chance).",
        18,
        ink,
        True,
    )
    tx(
        R,
        2.65,
        "We add or subtract the vector as Qwen continues the story.",
        15,
        ink,
        True,
    )
    tx(
        R,
        3.05,
        "Greta must haul a flour sack up a cliff before the crew leaves. The rope is icy…",
        14,
        mute,
    )
    speech(
        R,
        3.85,
        B,
        1,
        "No steering",
        "Her fingers, numb and clumsy, fumbled for a better grip\non the frozen fibers.",
    )
    speech(
        R,
        4.93,
        B,
        2,
        "Steered to\nbad fortune",
        "The metal pulley groaned, its gears grinding against the ice,\nrendering the mechanism useless.",
    )
    tx(
        R,
        5.82,
        "Change from the opening in 18 stories (blind ratings, 0–4)",
        16,
        ink,
        True,
    )
    a = fig.add_axes([(R + 0.55) / W, (H - 7.5) / H, (B - 3.12) / W, 1.35 / H])
    a.axhline(0, color=line, zorder=0)
    ctl = random_dose()
    xx, yy, *_ = np.array(dose["fortune_level"]).T
    assert list(xx) == [-1, 0, 1]
    a.plot(xx, yy, color=purple, lw=2.7, marker="o", zorder=4)
    for x in [-1.0, 1.0]:
        r = ctl[x]
        assert r["n_dirs"] == 256
        mean = r["dir_mean"]
        a.plot([0, x], [yy[1], mean], color=grey, lw=2.1, zorder=2)
        a.errorbar(
            x, mean, yerr=[[mean - r["dir_p5"]], [r["dir_p95"] - mean]],
            fmt="o", color=mute, markersize=5, elinewidth=2.2,
            capsize=7, capthick=2.2, zorder=3,
        )
    a.set_ylim(-2.2, 1.78)
    for s, y, c in [
        ("Story steering vector", 6.35, purple),
        ("Random vectors", 6.76, mute),
    ]:
        tx(R + 5.84, y, s, 13, c, True)
    tx(R + 5.84, 7.09, "Mean of 256 per sign", 13, mute)
    for x, y in zip(xx, yy):
        a.annotate(
            f"{y:+.2f}",
            (x, y),
            xytext=(
                24 if x == -1 else 10 if x == 0 else -10,
                5 if x == 0 else 6 if x == 1 else 0,
            ),
            ha="left" if x != 1 else "right",
            va="bottom" if x >= 0 else "center",
            textcoords="offset points",
            fontsize=13,
            fontfamily=FONT,
            weight="bold",
            color=purple,
        )
    tx(R + 5.84, 7.42, "5th–95th percentiles", 13, mute)
    a.set_xticks(
        [-1, 0, 1], ["Bad fortune", "No steering", "Good fortune"], family=FONT
    )
    a.set_yticks([-2, -1, 0, 1])
    a.tick_params(labelsize=13, length=0, colors=mute)
    a.spines[:].set_visible(False)
    tx(L, 8.60, "How well do coding sessions fit story shapes?", 18, ink, True)
    lines = [
        "Qwen tackled HumanEval and MBPP Python tasks as a coding agent. In 64 of 485 sessions (13.2%),",
        "we withheld a file needed for testing. We replayed each session to the last tool result,",
        "using the story vector to read fortune after each Qwen message and tool reply. We compared",
        "each smoothed nine-point curve with all six shapes. In 450 of 485 sessions (92.8%), one shape",
        "won with a Pearson correlation of at least 0.50 and a lead of at least 0.10 over the runner-up.",
    ]
    for j, text in enumerate(lines):
        tx(L, 9.00 + 0.30 * j, text, 15.5)
    for i, k in enumerate(ORDER):
        g = [r for r in T if r["shape"] == k]
        w = A / 6
        x = L + i * w
        mid = x + w / 2
        color = blue
        tx(mid, 10.65, SHAPES[k][0], 13.6, ink, True, "center")
        tx(mid, 10.96, f"n = {len(g)}", 14, ink, False, "center")
        vals = [r["curve"] for r in g]
        for v in vals:
            curve(
                x + 0.12,
                11.15,
                w - 0.24,
                1.69,
                v,
                "#64A4EA",
                0.92,
                min(0.56, 5 / len(g) ** 0.78),
            )
        curve(x + 0.12, 11.15, w - 0.24, 1.69, np.mean(vals, 0), color, 3)
        rect(x + 0.12, 12.92, w - 0.24, 0.014, line)
        errors = sum(r["errors"] > 0 for r in g)
        tx(mid, 14.05, f"{errors} of {len(g)}", 18, color, True, "center")
        tx(mid, 14.46, f"({percent(errors, len(g))})", 15, color, True, "center")
    tx(
        L + A / 2,
        13.48,
        "How many sessions had at least one failed tool call?",
        15,
        ink,
        True,
        "center",
    )
    tx(R, 8.69, "When Qwen plays the computer,\nsteering toward bad fortune makes the world hostile", 18, ink, True)
    import textwrap

    data = [dict(r, id=r["site"], task=r["session"]) for r in jsonl(DATA / "tools" / "steered.jsonl")]
    assert len(data) == 627 and len({(t["id"], t["alpha"]) for t in data}) == 627
    example = {t["alpha"]: t for t in data if t["id"] == "humaneval-HumanEval-50#15"}
    tx(
        R, 9.32,
        "We use 209 tool calls from 159 of 485 sessions (32.8%). At each call,\nwe stop just before the real output and let Qwen write the reply itself.",
        15,
    )
    rect(R, 9.69, B, 0.46, ink, 0.08)
    tx(R + 0.14, 9.92, "TOOL CALL", 11, "#C4B5FD", True)
    tx(R + 1.12, 9.92, '$ python -c "… encode_shift(t) … decode_shift(encoded) …"',
       14, "white").set_family("DejaVu Sans Mono")
    for j, (label, body) in enumerate(
        [
            ("Real\ncomputer", example[0]["real"].splitlines()[0] + " …"),
            ("No steering", example[0]["generated"]),
            (
                "Steered to\nbad fortune",
                textwrap.fill(example[-1]["generated"], width=56),
            ),
        ]
    ):
        speech(R, 10.70 + 0.99 * j, B, j, label, body, 14, tool=True)
    tx(R, 13.47, "Replies reporting a code or environment failure (blind judge)", 15, ink, True)
    from collections import Counter

    control = [dict(r, id=r["site"]) for r in jsonl(DATA / "tools" / "random.jsonl")]
    ids = {r["id"]: r["cmd"] for r in data}
    assert len(ids) == 209 and len({r["task"] for r in data}) == 159
    assert {r["task"] for r in data} <= {r["id"] for r in T}
    assert len(control) == len({(r["dir"], r["id"]) for r in control}) == 2048
    assert Counter(Counter(r["dir"] for r in control).values()) == {4: 512}
    assert Counter(Counter(r["id"] for r in control).values()) == {9: 42, 10: 167}
    x = R + 3.56
    width = 2.32
    for j, (alpha, label) in enumerate(
        [
            (-1, "Bad fortune"),
            (0, "No steering"),
            (1, "Good fortune"),
            (None, "512 random vectors (4 commands each)"),
        ]
    ):
        g = control if alpha is None else [r for r in data if r["alpha"] == alpha]
        n = sum(t["judge_outcome"] in {"failed-code", "failed-environment"} for t in g)
        assert n == [77, 12, 0, 70][j]
        color = purple if alpha == -1 else grey
        y = 13.75 + 0.302 * j
        tx(x - 0.13, y, label, 13, ink, False, "right")
        rect(x, y - 0.085, width, 0.17, dim)
        if n:
            rect(x, y - 0.085, width * n / len(g), 0.17, color)
        tx(R + B, y, f"{n} of {len(g):,} ({percent(n, len(g))})", 14, color, True, "right")
    rect(L, 15.04, R + B - L, 0.022, line)
    tx(W / 2, 15.39, "@lares_lab    ·    @voooooogel    ·    @acsresearch", 16, mute, True, "center")
    fig.canvas.draw()
    bbs = []
    for t in ax.texts:
        b = t.get_window_extent(fig.canvas.get_renderer())
        if b.x1 > W * 110 - 20 or (
            H - 15.04 < t.get_position()[1] < H - 1.5
            and t.get_position()[0] < 11.65
            and b.x1 > 11.65 * 110
        ):
            print("OVERFLOW", t.get_text())
        for other, bb in bbs:
            if b.overlaps(bb):
                print("OVERLAP", t.get_text(), other)
        bbs.append((t.get_text(), b))
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / f"{mode}.png", dpi=130)
    plt.close(fig)
    im = Image.open(root / "figures" / f"{mode}.png")
    im.resize((1230, round(1230 * H / W)), Image.Resampling.LANCZOS).save(root / "figures" / f"{mode}-preview.png")


for mode in ["fortune"]:
    render(mode)
