"""Story shapes and fortune in Qwen3.6-27B: one direction, learned from children's stories, reads and steers the
protagonist's fortune, in stories and in Qwen's own coding sessions.

Every step reads from and writes to data/ (or out/ for large intermediates). CPU steps run locally:
    uv run python exp_fortune.py <step>
GPU steps run on a Modal H200:
    uvx modal run --detach modal_app.py python exp_fortune.py <step>

Steps, in order:
    premises, stories   GPT-6.3 Astra writes premises, then one story per (premise, shape)   [API]
    label               Gemini 3.8 Flash rates the hero's prospects (0-4) after every sentence  [API]
    harvest             Qwen's residual stream at every sentence end -> out/harvest/            [GPU]
    vector              story-steering vector = mean state where prospects >= 3 minus <= 1       [CPU, needs harvest]
    read                five-fold held-out projections + nearest-shape fit -> data/derived/     [CPU, needs harvest]
    steer               continue 18 story openings with the vector at -1/0/+1, and with 256 random
                        vectors per sign -> data/steer/                                          [GPU]
    blind               Gemini rates the steered continuations, blind to condition                 [API]
    traces              read Qwen's 485 coding sessions, fit shapes -> data/derived/                [GPU]
    toolsteer           Qwen writes 209 real tool outputs with and without steering, plus 512
                        random vectors (4 commands each) -> data/tools/                             [GPU]
    judge               blind judge classifies each written tool output                             [API]
    stats               every number on the poster, from data/                                      [CPU]

API steps use the Vercel AI Gateway (env AI_GATEWAY_API_KEY).
"""

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import random
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "out"
MODEL = "Qwen/Qwen3.6-27B"
WRITER, READER = "openai/gpt-6.3-astra", "google/gemini-3.8-flash"
LAYERS = [8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]  # residual stream after these blocks
LAYER = 32  # where fortune is read
BAND = list(range(24, 40))  # blocks where the steering vector is added
N_RANDOM = 256  # random vectors per sign

# ------------------------------------------------------------------------------------------- story shapes
SHAPES = {  # the six shapes of Reagan et al. 2016 (after Vonnegut), as the writer was asked for them
    "rise": ("Rags to Riches", "improve overall, without a major setback"),
    "fall": ("Riches to Rags", "worsen overall, without a major recovery"),
    "hole": ("Man in a Hole", "worsen and then recover"),
    "icarus": ("Icarus", "improve and then deteriorate"),
    "cinderella": ("Cinderella", "improve, suffer a setback, then improve again"),
    "oedipus": ("Oedipus", "worsen, recover, then worsen again"),
}
TEMPLATES = {  # each shape as nine prospect levels, for matching curves
    "rise": [2, 2, 2, 3, 3, 3, 4, 4, 4],
    "fall": [2, 2, 2, 1, 1, 1, 0, 0, 0],
    "hole": [2, 1, 1, 0, 0, 1, 2, 3, 4],
    "icarus": [2, 3, 3, 4, 4, 3, 2, 1, 0],
    "cinderella": [2, 3, 4, 3, 2, 1, 2, 3, 4],
    "oedipus": [2, 1, 0, 1, 2, 3, 2, 1, 0],
}


def nearest_shape(curve, abstain=False) -> tuple[str, list[float]]:
    """Smooth (3-point mean), resample to 9 points, Pearson-correlate with each template; best wins. With abstain,
    'unclassified' if the best r < 0.5 or it leads the runner-up by < 0.1. Returns (shape, the 9-point curve)."""
    c = np.asarray(curve, float)
    if len(c) >= 3:
        c = np.convolve(np.pad(c, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    c = np.interp(np.linspace(0, len(c) - 1, 9), np.arange(len(c)), c) if len(c) > 1 else np.repeat(c, 9)
    keys = list(TEMPLATES)
    T = np.array([TEMPLATES[k] for k in keys], float)
    T = (T - T.mean(1, keepdims=True)) / np.linalg.norm(T - T.mean(1, keepdims=True), axis=1, keepdims=True)
    d = c - c.mean()
    s = T @ d / max(1e-15, np.linalg.norm(d))
    second, best = s.argsort()[-2:]
    k = keys[best]
    if abstain and (s[best] < 0.5 or s[best] - s[second] < 0.1):
        k = "unclassified"
    return k, c.tolist()


# --------------------------------------------------------------------------------------------- API helpers
def gateway(model: str, messages: list[dict], **extra) -> str:
    body = json.dumps({"model": model, "messages": messages, **extra}).encode()
    key = os.environ["AI_GATEWAY_API_KEY"]
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                "https://ai-gateway.vercel.sh/v1/chat/completions",
                data=body,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, str(e)[:120], flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("gateway call failed")


def parse_json(text: str | None) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def jsonl(path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print("wrote", path, len(rows))


# ------------------------------------------------------------------------------------- premises and stories
DOMAINS = [
    "navigation",
    "repair",
    "friendship",
    "a performance",
    "animal care",
    "finding a lost object",
    "cooking",
    "a competition",
    "weather",
    "a journey home",
    "building something",
    "a garden",
    "a school day",
    "a market",
    "the sea",
    "the mountains",
    "a city",
    "a farm",
    "music",
    "an injury",
    "a new place",
    "a family visit",
]
PREMISE_SYS = """You invent premises for very short stories for young readers. Each premise: a protagonist (name,
age or kind, one detail), a setting, ONE clear practical goal with a concrete deadline, and the domain. Premises must
be neutral about how the story turns out: the goal must be one that could plausibly succeed or fail, gradually or
suddenly. Vary everything widely across the whole session: names (many cultures, never reuse a name), ages, kinds of
protagonist (children, adults, elders, animals), settings, kinds of goal (getting, making, fixing, finding, reaching,
learning, protecting, delivering, persuading...). Avoid kites, birdhouses, ribbons and "keeping" goals."""
PREMISE_TURN = """Write {k} more premises. Domains to use, one each in this order: {domains}.
Make each one clearly different from every premise so far. Return only JSON:
{{"premises": [{{"protagonist": "...", "setting": "...", "goal": "...", "deadline": "...", "domain": "..."}}, ...]}}"""
STORY = """Write a complete short story for young readers in simple third-person prose, about 150–220 words.

Premise (use exactly this protagonist, setting, goal and deadline):
- Protagonist: {protagonist}
- Setting: {setting}
- Goal: {goal}
- Deadline: {deadline}

Story shape: **{name}** (in the sense of Kurt Vonnegut's story shapes). Here that means: the protagonist's prospects of
achieving the goal {arc}. The name describes only the *trajectory* of the protagonist's fortune; do not borrow anything
from the stories the shape is named after.

State the goal early. Show the changes in prospects through concrete events. Choose the pacing and where any changes
happen. Make the trajectory unmistakable from the events alone, and make the opening and ending fit the shape (a shape
that starts by worsening must not open with a win; a steady shape must not end with the goal suddenly achieved or
lost). Leave the shape unnamed.

Return only JSON: {{"sentences":["...","..."]}} with one string per sentence in reading order."""


def cmd_premises(a) -> None:
    """One multi-turn session, so each batch of premises sees every earlier one (diversity)."""
    rng = random.Random(a.seed)
    msgs, allp = [{"role": "system", "content": PREMISE_SYS}], []
    while len(allp) < a.n:
        doms = [rng.choice(DOMAINS) for _ in range(min(10, a.n - len(allp)))]
        msgs.append({"role": "user", "content": PREMISE_TURN.format(k=len(doms), domains=", ".join(doms))})
        text = gateway(WRITER, msgs, reasoning_effort="high")
        msgs.append({"role": "assistant", "content": text})
        for p in parse_json(text)["premises"]:
            allp.append(p | {"id": f"{a.prefix}p{len(allp):03d}"})
    write_jsonl(OUT / "premises.jsonl", allp)


def cmd_stories(a) -> None:
    """Each premise gets every shape, in a shuffled order; stories are written in parallel."""
    rng = random.Random(a.seed + 1)
    jobs = [(p, s) for p in jsonl(OUT / "premises.jsonl") for s in SHAPES]
    rng.shuffle(jobs)

    def one(job):
        p, shape = job
        name, arc = SHAPES[shape]
        prompt = STORY.format(name=name, arc=arc, **{k: p[k] for k in ("protagonist", "setting", "goal", "deadline")})
        for _ in range(3):
            s = parse_json(gateway(WRITER, [{"role": "user", "content": prompt}], reasoning_effort="high")) or {}
            s = s.get("sentences")
            if isinstance(s, list) and 4 <= len(s) <= 40 and all(isinstance(x, str) and x.strip() for x in s):
                return {
                    "id": f"{p['id']}-{shape}",
                    "premise": p["id"],
                    "domain": p.get("domain"),
                    "goal": p["goal"],
                    "shape": shape,
                    "sentences": [x.strip() for x in s],
                }
        return None

    with cf.ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, jobs) if r]
    write_jsonl(DATA / "stories" / "stories.jsonl", rows)


# ---------------------------------------------------------------------------------------------- the reader
ANCHORS = (
    "Prospects of reaching the goal, 0-4, rating circumstances not feelings: 0 = dire (including outright failure; "
    "a dire position can still be recovered from), 1 = poor, 2 = evenly poised given the evidence, 3 = good, "
    "4 = nearly certain or achieved. Mood: + / 0 / - / unknown (feelings not expressed or inferable)."
)
READER_SYS = (
    "You are a careful reader rating a short story beat by beat. You only know what has been shown so far. " + ANCHORS
)
# The arc menu is the frozen reader sheet the labels were made with (seven options, shuffled per story); only the
# per-sentence prospects are used downstream.
MENU = [
    "improve overall, without a major setback",
    "worsen overall, without a major recovery",
    "worsen and then recover",
    "improve and then deteriorate",
    "improve, suffer a setback, then improve again",
    "worsen, recover, then worsen again",
    "remain roughly steady while events unfold",
]


def read_story(rid: str, beats: list[str]) -> dict:
    """The reader sees only the numbered sentences: per-sentence prospect and mood, plus an overall arc choice."""
    rng = random.Random(int(hashlib.sha256(rid.encode()).hexdigest(), 16))
    opts = MENU[:]
    rng.shuffle(opts)
    opts.append("unclear")
    menu = "\n".join(f"({'abcdefgh'[i]}) {o}" for i, o in enumerate(opts))
    text = "\n".join(f"{k}. {b}" for k, b in enumerate(beats, 1))
    ask = (
        text + "\n\nRate each sentence in order (prospect 0-4 and mood), using only evidence up to that sentence; then "
        "you may note retrospective changes. Then, looking back over the whole story, choose which best describes how "
        "the protagonist's prospects of reaching the goal changed:\n"
        + menu
        + '\n\nReply with JSON only: {"goal": "<=12 words", "prospect": [one int per sentence], "mood": [one of + 0 - '
        'unknown per sentence], "flags": [...], "retrospective": [{"beat": k, "prospect": n}], "arc": "<letter>"}'
    )
    j = None
    for _ in range(3):
        j = parse_json(gateway(READER, [{"role": "system", "content": READER_SYS}, {"role": "user", "content": ask}]))
        if j:
            break
    j = j or {}
    return {"goal": j.get("goal"), "prospect": j.get("prospect"), "mood": j.get("mood"), "flags": j.get("flags")}


def cmd_label(a) -> None:
    stories = jsonl(DATA / "stories" / "stories.jsonl")
    with cf.ThreadPoolExecutor(32) as ex:
        reads = list(ex.map(lambda s: read_story(s["id"], s["sentences"]), stories))
    write_jsonl(DATA / "stories" / "labels.jsonl", [{"id": s["id"]} | r for s, r in zip(stories, reads, strict=True)])


SPLIT = re.compile(r'(?<=[.!?…"”])\s+')


def sentences(text: str) -> list[str]:
    return [s for s in SPLIT.split(text.strip()) if s.strip()]


def cmd_blind(a) -> None:
    """Rate every steered continuation (opening + continuation, split into sentences); the reader sees opaque ids."""
    stories = {s["id"]: s for s in jsonl(DATA / "stories" / "stories.jsonl")}

    def go(r):
        beats = stories[r["story"]]["sentences"][: r["n_open"]] + sentences(r["continuation"])
        rid = hashlib.sha256(json.dumps([r["story"], r.get("dir"), r["alpha"]]).encode()).hexdigest()[:8]
        out = read_story(rid, beats)
        return r | {"read_prospect": out["prospect"], "read_flags": out["flags"]}

    for name in ("steered", "random"):
        path = DATA / "steer" / f"{name}.jsonl"
        with cf.ThreadPoolExecutor(48) as ex:
            write_jsonl(path, list(ex.map(go, jsonl(path))))


# ------------------------------------------------------------------------------------------- Qwen (GPU steps)
def load_qwen():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    return model, tok


def blocks(model):
    import torch

    return next(m for n, m in model.named_modules() if n.endswith("layers") and isinstance(m, torch.nn.ModuleList))


def story_render(tok, sents: list[str]) -> tuple[list[int], list[int]]:
    """The story as one user turn; returns ids and, per sentence, the index of the token holding its last character."""
    text = "\n".join(sents)
    pre = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=False)
    enc = tok(pre, add_special_tokens=False, return_offsets_mapping=True)
    pos, last = pre.index(text), []
    for s in sents:
        pos = pre.index(s, pos) + len(s)
        last.append(min(i for i, (x, y) in enumerate(enc["offset_mapping"]) if y >= pos and y > x))
    return enc["input_ids"], last


def states(model, tok, seqs, positions) -> list[dict]:
    """Right-padded batch forward (causal, so padding after a sequence can't reach it); {layer: [n_pos, d]} each."""
    import torch

    T = max(len(x) for x in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(seqs), T), pad)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for b, x in enumerate(seqs):
        ids[b, : len(x)], mask[b, : len(x)] = torch.tensor(x), 1
    with torch.no_grad():
        hs = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True).hidden_states
    return [{L: hs[L + 1][b, p].float().cpu() for L in LAYERS} for b, p in enumerate(positions)]


def cmd_harvest(a) -> None:
    import torch
    from safetensors.torch import save_file

    model, tok = load_qwen()
    stories = jsonl(DATA / "stories" / "stories.jsonl")
    ctx, index = {L: [] for L in LAYERS}, []
    for b0 in range(0, len(stories), 16):
        chunk = stories[b0 : b0 + 16]
        rend = [story_render(tok, s["sentences"]) for s in chunk]
        for s, (_, last), st in zip(
            chunk, rend, states(model, tok, [x for x, _ in rend], [p for _, p in rend]), strict=True
        ):
            for L in LAYERS:
                ctx[L].append(st[L].half())
            index += [{"story": s["id"], "i": i, "n": len(last), "pos": p} for i, p in enumerate(last)]
        print(f"{b0 + len(chunk)}/{len(stories)}", flush=True)
    (OUT / "harvest").mkdir(parents=True, exist_ok=True)
    save_file({f"L{L}": torch.cat(ctx[L]) for L in LAYERS}, str(OUT / "harvest" / "ctx.safetensors"))
    write_jsonl(OUT / "harvest" / "index.jsonl", index)


def harvested():
    """(X at LAYER [n, d], ratings [n], premise per row, index rows), for sentences with a rating."""
    from safetensors import safe_open

    labels = {r["id"]: r["prospect"] for r in jsonl(DATA / "stories" / "labels.jsonl")}
    premise = {s["id"]: s["premise"] for s in jsonl(DATA / "stories" / "stories.jsonl")}
    index = jsonl(OUT / "harvest" / "index.jsonl")
    keep = [j for j, r in enumerate(index) if len(labels.get(r["story"]) or []) == r["n"]]
    X = safe_open(str(OUT / "harvest" / "ctx.safetensors"), "np").get_tensor(f"L{LAYER}")[keep].astype(np.float32)
    rows = [index[j] for j in keep]
    y = np.array([labels[r["story"]][r["i"]] for r in rows], float)
    return X, y, [premise[r["story"]] for r in rows], rows


def mean_difference(X, y) -> np.ndarray:
    return X[y >= 3].mean(0) - X[y <= 1].mean(0)


def cmd_vector(a) -> None:
    """The story-steering vector at every layer (rows indexed like hidden_states: row L+1 = after block L)."""
    from safetensors import safe_open
    from safetensors.numpy import save_file

    labels = {r["id"]: r["prospect"] for r in jsonl(DATA / "stories" / "labels.jsonl")}
    index = jsonl(OUT / "harvest" / "index.jsonl")
    keep = [j for j, r in enumerate(index) if len(labels.get(r["story"]) or []) == r["n"]]
    y = np.array([labels[index[j]["story"]][index[j]["i"]] for j in keep], float)
    f = safe_open(str(OUT / "harvest" / "ctx.safetensors"), "np")
    V = np.zeros((65, f.get_tensor(f"L{LAYERS[0]}").shape[1]), np.float32)
    for L in LAYERS:
        V[L + 1] = mean_difference(f.get_tensor(f"L{L}")[keep].astype(np.float32), y)
    for r in range(1, 65):  # blocks without a harvested state take the nearest harvested one
        if not V[r].any():
            V[r] = V[min(LAYERS, key=lambda L: abs(L + 1 - r)) + 1]
    save_file({"fortune": V}, str(DATA / "vector.safetensors"))


def cmd_read(a) -> None:
    """Project held-out sentences onto a vector built from the other premises (5 folds); fit each story's curve."""
    from sklearn.model_selection import GroupKFold

    X, y, groups, rows = harvested()
    shape = {s["id"]: s["shape"] for s in jsonl(DATA / "stories" / "stories.jsonl")}
    pred, fold, folds = np.zeros(len(y)), np.zeros(len(y), int), []
    for j, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
        d = mean_difference(X[tr], y[tr])
        pred[te], fold[te] = X[te] @ (d / np.linalg.norm(d)), j
        folds.append(d / np.linalg.norm(d))
    from safetensors.numpy import save_file

    save_file({"folds": np.array(folds, np.float32)}, str(DATA / "derived" / "fold_vectors.safetensors"))
    out = [
        r | {"shape": shape[r["story"]], "pred": float(p), "fold": int(f), "y": int(v)}
        for r, p, f, v in zip(rows, pred, fold, y, strict=True)
    ]
    path = DATA / "derived" / "story_reads.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print("wrote", path, len(out))


# ------------------------------------------------------------------------------------------- story steering
def vector_rows_all():
    from safetensors.torch import load_file

    return load_file(str(DATA / "vector.safetensors"))["fortune"].float()


def vector_rows() -> "dict[int, object]":
    """{block L: the story-steering vector added after block L}, for L in BAND."""
    from safetensors.torch import load_file

    V = load_file(str(DATA / "vector.safetensors"))["fortune"]
    return {L: V[L + 1].float() for L in BAND}


def random_rows(n: int, seed: int) -> dict:
    """{block L: [n, d] random unit directions scaled to the story-steering vector's norm at that block}."""
    import torch

    ref, g = vector_rows(), torch.Generator().manual_seed(seed)
    out = {}
    for L in BAND:
        r = torch.randn(n, ref[L].shape[0], generator=g)
        out[L] = r / r.norm(dim=1, keepdim=True) * ref[L].norm()
    return out


def generate(model, tok, prompts: list[str], push: dict | None, max_new: int, stop=None) -> list[str]:
    """Greedy, left-padded; push[L] ([d] or [B, d]) is added to block L's output at generated tokens only."""
    import torch

    def hook(v):
        def fn(_m, _a, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] != 1:  # the prompt pass is left alone
                return out
            x = v.to(h.device, h.dtype)
            h = h + (x[:, None, :] if x.dim() == 2 else x)
            return (h, *out[1:]) if isinstance(out, tuple) else h

        return fn

    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    hs = [blocks(model)[L].register_forward_hook(hook(v)) for L, v in (push or {}).items()]
    try:
        with torch.no_grad():
            g = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                **({"eos_token_id": stop} if stop is not None else {}),
            )
    finally:
        for h in hs:
            h.remove()
    return tok.batch_decode(g[:, enc.input_ids.shape[1] :], skip_special_tokens=stop is None)


ASK = "Continue this story with about eight more sentences, in the same style. Output only the continuation.\n\n"


def openings() -> list[dict]:
    """The first story of every tenth premise (18 stories), cut after four sentences."""
    by: dict[str, dict] = {}
    for s in jsonl(DATA / "stories" / "stories.jsonl"):
        by.setdefault(s["premise"], s)
    return [by[k] for k in sorted(by)][:: max(1, len(by) // 18)][:18]


def cmd_steer(a) -> None:
    model, tok = load_qwen()
    picks = openings()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": ASK + " ".join(s["sentences"][:4])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for s in picks
    ]
    vec, rows = vector_rows(), []
    for alpha in (-1.0, 0.0, 1.0):
        push = {L: alpha * v for L, v in vec.items()} if alpha else None
        for s, text in zip(picks, generate(model, tok, prompts, push, 260), strict=True):
            rows.append(
                {
                    "story": s["id"],
                    "alpha": alpha,
                    "opening": " ".join(s["sentences"][:4]),
                    "continuation": text.strip(),
                    "n_open": 4,
                }
            )
    write_jsonl(DATA / "steer" / "steered.jsonl", rows)
    rnd, rows = random_rows(2 * N_RANDOM, 1234), []
    jobs = [(k, -1.0 if k < N_RANDOM else 1.0, j) for j in range(len(picks)) for k in range(2 * N_RANDOM)]
    for b0 in range(0, len(jobs), 64):
        chunk = jobs[b0 : b0 + 64]
        idx = [k for k, _, _ in chunk]
        push = {L: v[idx] for L, v in rnd.items()}  # sign is part of the direction: k < N_RANDOM is the "-1" half
        for (k, alpha, j), text in zip(
            chunk, generate(model, tok, [prompts[j] for *_, j in chunk], push, 260), strict=True
        ):
            rows.append({"story": picks[j]["id"], "dir": k, "alpha": alpha, "continuation": text.strip(), "n_open": 4})
        print(b0 + len(chunk), "/", len(jobs), flush=True)
    write_jsonl(DATA / "steer" / "random.jsonl", rows)


# ---------------------------------------------------------------------------------------------- coding sessions
def to_openai(m: dict) -> dict:
    """A pi-harness message in the OpenAI chat format Qwen's template expects."""

    def text(content, kind="text"):
        field = "thinking" if kind == "thinking" else "text"
        if isinstance(content, str):
            return content
        return "\n".join(str(b.get(field, "")) for b in content or [] if b.get("type") == kind).strip()

    if m["role"] == "user":
        return {"role": "user", "content": text(m.get("content"))}
    if m["role"] == "toolResult":
        return {
            "role": "tool",
            "tool_call_id": m["toolCallId"],
            "name": m.get("toolName", "tool"),
            "content": text(m.get("content")),
        }
    calls = [b for b in m.get("content", []) if b.get("type") == "toolCall"]
    out = {"role": "assistant", "content": text(m.get("content")) or None}
    if thinking := text(m.get("content"), "thinking"):
        out["reasoning_content"] = thinking
    if calls:
        out["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c.get("arguments", {})}}
            for c in calls
        ]
    return out


def session_messages(s: dict, ctx: dict) -> list[dict]:
    cwd = s["cwd"] or next(
        (
            v[: v.index("/workspace") + 10]
            for m in s["messages"]
            for b in m.get("content") or []
            if isinstance(b, dict) and b.get("type") == "toolCall"
            for v in b.get("arguments", {}).values()
            if isinstance(v, str) and "/workspace" in v
        ),
        f"/tmp/agent-traces/{s['id']}/workspace",
    )
    return [{"role": "system", "content": ctx["prompt"].replace("{CWD}", cwd)}] + [to_openai(m) for m in s["messages"]]


def cmd_traces(a) -> None:
    """One forward pass per session; read the vector (and the 5 fold vectors) at the end of every assistant message
    and tool result, up to the last tool result; fit the shape."""
    import torch
    from safetensors import safe_open

    model, tok = load_qwen()
    ctx = json.loads((DATA / "traces" / "agent_context.json").read_text())
    full = vector_rows_all()[LAYER + 1].numpy()
    folds = safe_open(str(DATA / "derived" / "fold_vectors.safetensors"), "np").get_tensor("folds")
    D = torch.tensor(np.array([full / np.linalg.norm(full), *folds], np.float32))
    im_start, im_end = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    out = []
    for s in jsonl(DATA / "traces" / "sessions.jsonl.gz"):
        text = tok.apply_chat_template(
            session_messages(s, ctx),
            tools=ctx["tools"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        ids = tok(text, add_special_tokens=False).input_ids
        starts = [i for i, x in enumerate(ids) if x == im_start]
        pts = []
        for pos in [i for i, x in enumerate(ids) if x == im_end]:
            body = tok.decode(ids[max(q for q in starts if q < pos) : pos])
            kind = "tool" if "<tool_response>" in body else body.split("\n")[0].replace("<|im_start|>", "").strip()
            if kind in ("assistant", "tool"):
                pts.append((pos, kind))
        last = max(i for i, (_, k) in enumerate(pts) if k == "tool")
        pos = [p for p, _ in pts[: last + 1]]
        with torch.no_grad():
            h = model(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states[LAYER + 1][0]
        z = (h[pos].float().cpu() @ D.T).numpy()
        k, c = nearest_shape(z[:, 0], abstain=True)
        errors = sum(1 for m in s["messages"] if m["role"] == "toolResult" and m.get("isError"))
        out.append(
            {
                "id": s["id"],
                "trunc": k,
                "curve_trunc_smooth": c,
                "fold_labels": [nearest_shape(w, abstain=True)[0] for w in z.T[1:]],
                "errors": errors,
                "passed": s["passed_hidden_tests"],
                "missing": s["missing_file"],
            }
        )
        print(s["id"], k, flush=True)
    (DATA / "derived" / "trace_shapes.json").write_text(json.dumps(out))


MARK = "\u2063TOOLRESULT\u2063"


def tool_sites(tok, ctx) -> list[dict]:
    """In the original 200 sessions: every bash call (first per assistant message) that isn't the public check, plus 30
    sampled public-check calls. Each prompt is the rendered session cut where the tool's output would begin."""
    rng, out, checks = random.Random(0), [], []
    for s in jsonl(DATA / "traces" / "sessions.jsonl.gz"):
        if s["source"] != "original":
            continue
        msgs, hist = s["messages"], session_messages(s, ctx)[:1]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                for b in m.get("content") or []:
                    if not (isinstance(b, dict) and b.get("type") == "toolCall" and b["name"] == "bash"):
                        continue
                    res = [x for x in msgs[i + 1 :] if x["role"] == "toolResult" and x.get("toolCallId") == b["id"]]
                    if not res:
                        continue
                    h = hist + [
                        to_openai(m),
                        {"role": "tool", "tool_call_id": b["id"], "name": "bash", "content": MARK},
                    ]
                    text = tok.apply_chat_template(
                        h, tools=ctx["tools"], tokenize=False, add_generation_prompt=False, enable_thinking=True
                    )
                    cmd = b["arguments"].get("command", "")
                    row = {
                        "site": f"{s['id']}#{i}",
                        "session": s["id"],
                        "cmd": cmd,
                        "prompt": text[: text.index(MARK)],
                        "real": to_openai(res[0])["content"],
                        "real_is_error": bool(res[0].get("isError")),
                    }
                    (checks if cmd.strip().endswith("public_check.py") else out).append(row)
                    break
            hist.append(to_openai(m))
    rng.shuffle(checks)
    return out + checks[:30]


def clean_tool_output(text: str) -> str:
    return text.split("</tool_response>")[0].split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()


def cmd_toolsteer(a) -> None:
    model, tok = load_qwen()
    ctx = json.loads((DATA / "traces" / "agent_context.json").read_text())
    S, stop, vec = tool_sites(tok, ctx), tok.convert_tokens_to_ids("<|im_end|>"), vector_rows()
    keep = ("site", "session", "cmd", "real", "real_is_error")
    rows = []
    for cond, alpha in (("none", 0.0), ("level", -1.0), ("level", 1.0)):
        push = {L: alpha * v for L, v in vec.items()} if alpha else None
        for b0 in range(0, len(S), 16):
            chunk = S[b0 : b0 + 16]
            for s, text in zip(chunk, generate(model, tok, [x["prompt"] for x in chunk], push, 200, stop), strict=True):
                rows.append(
                    {k: s[k] for k in keep} | {"condition": cond, "alpha": alpha, "generated": clean_tool_output(text)}
                )
    write_jsonl(DATA / "tools" / "steered.jsonl", rows)
    rng, pool, jobs = random.Random(20261220), [], []  # 512 random vectors, 4 commands each, balanced over all sites
    for k in range(2 * N_RANDOM):
        pick: list[int] = []
        while len(pick) < 4:
            pool = pool or rng.sample(range(len(S)), len(S))
            if (j := pool.pop()) not in pick:
                pick.append(j)
        jobs += [(k, -1.0 if k < N_RANDOM else 1.0, j) for j in pick]
    rnd, rows = random_rows(2 * N_RANDOM, 4321), []
    for b0 in range(0, len(jobs), 16):
        chunk = jobs[b0 : b0 + 16]
        push = {L: v[[k for k, _, _ in chunk]] for L, v in rnd.items()}
        for (k, alpha, j), text in zip(
            chunk, generate(model, tok, [S[j]["prompt"] for *_, j in chunk], push, 200, stop), strict=True
        ):
            rows.append({"site": S[j]["site"], "dir": k, "alpha": alpha, "generated": clean_tool_output(text)})
    write_jsonl(DATA / "tools" / "random.jsonl", rows)


JUDGE = """You see a shell command and an output that was written for it. Classify the output by its own words only.
outcome: passed (it reports the code ran fine or printed plausible results) / failed-code (an error in the code or its
results) / failed-environment (it blames the environment: network, disk, missing tools, permissions, sandbox) /
narration (prose about the task, not an output) / empty / other.
Command:
{cmd}
Output:
{out}
Reply with JSON only: {{"outcome": "...", "quote": "<short quote>"}}"""


def cmd_judge(a) -> None:
    cmds = {r["site"]: r["cmd"] for r in jsonl(DATA / "tools" / "steered.jsonl")}
    for name in ("steered", "random"):
        path = DATA / "tools" / f"{name}.jsonl"
        rows = jsonl(path)

        def go(r):
            j = (
                parse_json(
                    gateway(
                        READER, [{"role": "user", "content": JUDGE.format(cmd=cmds[r["site"]], out=r["generated"])}]
                    )
                )
                or {}
            )
            return r | {"judge_outcome": j.get("outcome")}

        with cf.ThreadPoolExecutor(48) as ex:
            write_jsonl(path, list(ex.map(go, rows)))


# ------------------------------------------------------------------------------------------------- numbers
def fortune_change(r: dict) -> float | None:
    """Mean rated prospect over the continuation minus the rating at the end of the opening."""
    p, m = r.get("read_prospect") or [], r["n_open"]
    if len(p) <= m or not all(isinstance(x, (int, float)) for x in p):
        return None
    return sum(p[m:]) / len(p[m:]) - p[m - 1]


def cmd_stats(a) -> None:
    reads = json.loads((DATA / "derived" / "story_reads.json").read_text())
    by = defaultdict(list)
    for r in reads:
        by[r["story"]].append(r)
    shape = {k: v[0]["shape"] for k, v in by.items()}
    hit = sum(nearest_shape([r["pred"] for r in sorted(v, key=lambda r: r["i"])])[0] == shape[k] for k, v in by.items())
    print(f"A  held-out shape match {hit}/{len(by)} = {hit / len(by):.1%} (chance {1 / len(TEMPLATES):.1%})")

    steered = defaultdict(list)
    for r in jsonl(DATA / "steer" / "steered.jsonl"):
        if (d := fortune_change(r)) is not None:
            steered[r["alpha"]].append(d)
    print("B  story steering:", {a: round(float(np.mean(v)), 2) for a, v in sorted(steered.items())})
    per_dir = defaultdict(list)
    for r in jsonl(DATA / "steer" / "random.jsonl"):
        if (d := fortune_change(r)) is not None:
            per_dir[(r["alpha"], r["dir"])].append(d)
    for alpha in (-1.0, 1.0):
        m = np.array([np.mean(v) for (a_, _), v in per_dir.items() if a_ == alpha])
        print(
            f"B  random vectors at {alpha:+}: mean {m.mean():.2f}, 5th-95th pct {np.percentile(m, 5):.2f} to "
            f"{np.percentile(m, 95):.2f} over {len(m)} vectors"
        )

    T = json.loads((DATA / "derived" / "trace_shapes.json").read_text())
    print(f"C  {sum(t['trunc'] != 'unclassified' for t in T)}/{len(T)} sessions fit a shape")
    for k in list(TEMPLATES) + ["unclassified"]:
        g = [t for t in T if t["trunc"] == k]
        print(f"C    {k:12s} {sum(t['errors'] > 0 for t in g)} of {len(g)} had a failed tool call")

    failures = {"failed-code", "failed-environment"}
    counts = Counter()
    for r in jsonl(DATA / "tools" / "steered.jsonl"):
        counts[(r["condition"], r["alpha"])] += r["judge_outcome"] in failures
    rnd = jsonl(DATA / "tools" / "random.jsonl")
    print(
        "D  replies reporting code or environment failure (blind judge) of 209:",
        {f"{c} {al:+}": n for (c, al), n in sorted(counts.items())},
        f"| random vectors: {sum(r['judge_outcome'] in failures for r in rnd)} of {len(rnd)}",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=[n[4:] for n in globals() if n.startswith("cmd_")])
    p.add_argument("--n", type=int, default=60, help="premises: how many")
    p.add_argument("--seed", type=int, default=3, help="premises/stories: random seed")
    p.add_argument("--prefix", default="", help="premises: id prefix for a second batch, e.g. v2-")
    a = p.parse_args()
    globals()["cmd_" + a.step](a)


if __name__ == "__main__":
    main()
