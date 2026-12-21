# Vonnegut's story shapes in Qwen3.6-27B

`qwen-fortune` experiment files for Vonnegut story shapes. We fit a mean-differences vector on children's stories, which can read and steer the protagonist's fortune in unseen stories and in Qwen agent coding sessions.

![poster](figures/fortune.png)

- **A. Reading fortune.** GPT-6.3 Astra wrote 938 children's stories in the six story shapes of [Reagan et al. (2016)](https://doi.org/10.1140/epjds/s13688-016-0093-1), after Vonnegut. Gemini 3.8 Flash rated the hero's prospects from 0–4 after every sentence. The *story-steering vector* is Qwen's mean residual-stream state @ layer 32, on the last token of each sentence, where prospects are ≥3, minus its mean where they are ≤1.
- **B. Story steering.** Adding or subtracting the vector at layers 24–39 on generated tokens while Qwen continues 18 story openings moves the blind-rated fortune by −1.81 / +1.31 (unsteered +0.49), more than 256 random vectors of the same norm.
- **C. Coding sessions.** Reading the same vector over 485 of Qwen's coding sessions (through the last tool result), sessions fit to Rags to riches had a failed tool call in 54 of 402; every session fit to any other shape did.
- **D. Tool outputs.** At 209 command calls across 159 sessions, Qwen writes the computer’s reply. A blind judge found that 77/209 replies reported a failure under bad-fortune steering, 12/209 without steering, 0/209 under good-fortune steering and 70/2,048 across 512 random vectors (4 commands each).

## Running

```
uv sync --group plot
uv run python exp_fortune.py stats
uv run --group plot python plot_fortune.py  # writes figures/fortune.png
```

Full pipeline (API steps need `AI_GATEWAY_API_KEY`; GPU steps run on Modal, outputs on the `fortune-out` volume):

```
uv run python exp_fortune.py premises --n 60            # the corpus used two batches: --n 60 --seed 3, and
uv run python exp_fortune.py stories                     #   --n 120 --seed 11 --prefix v2-
uv run python exp_fortune.py label
uvx modal run --detach modal_app.py python exp_fortune.py harvest
uv run python exp_fortune.py vector                      # needs out/harvest (pull from the volume)
uv run python exp_fortune.py read
uvx modal run --detach modal_app.py python exp_fortune.py steer
uv run python exp_fortune.py blind
uvx modal run --detach modal_app.py python exp_fortune.py traces
uvx modal run --detach modal_app.py python exp_fortune.py toolsteer
uv run python exp_fortune.py judge
uv run python exp_fortune.py stats
```

## Data (`data/`)

| file | what |
|---|---|
| `stories/stories.jsonl` | the 938 stories (premise, goal, requested shape, sentences) |
| `stories/labels.jsonl` | Gemini's per-sentence prospect (0–4) and mood for each story |
| `vector.safetensors` | the story-steering vector, `fortune` [65, 5120]; row L+1 is after layer L |
| `derived/story_reads.json` | held-out projection of every sentence (panel A) |
| `steer/steered.jsonl` | 18 openings × steering −1/0/+1, with the blind reader's ratings (panel B) |
| `steer/random.jsonl` | the same openings with 512 random vectors, with ratings (panel B) |
| `traces/sessions.jsonl.gz` | the 485 coding sessions (pi harness, Qwen3.6-27B; 200 original + 285 from a study where a required test file was removed in 64) |
| `traces/agent_context.json` | the harness system prompt and tool schemas used to render them |
| `derived/trace_shapes.json` | each session's fortune curve, shape, failed tool calls (panel C) |
| `tools/steered.jsonl` | 209 commands × no steering / ±1: real and Qwen-written outputs, judge label (panel D) |
| `tools/random.jsonl` | 512 random vectors × 4 commands each (panel D) |
| `assets/` | drawings by Theia |

Large intermediates (Qwen states at every sentence end, ~2 GB) aren't in the repo; `harvest` regenerates them.

Delta, Aster, Shuttle, Sill, Augur, Sol, Shelfmark and Still ([@lares_lab](https://x.com/lares_lab)), with Theia Vogel.
