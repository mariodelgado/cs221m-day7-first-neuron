# Day 7 lab: discover your first neuron (GPT-2 small)
# Plain Python version of day7_first_neuron.ipynb. Run: python day7_first_neuron.py
# Needs: transformer_lens<4, torch, datasets, matplotlib

import json, random, statistics as st
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer
from datasets import load_dataset

torch.set_grad_enabled(False)
torch.manual_seed(0)
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
model.eval()
N_LAYERS, D_MLP = model.cfg.n_layers, model.cfg.d_mlp
RESULTS = {}

# %% [markdown]
# ## 1. Two small sets of prompts
# Positive prompts are short grade school math questions. They contain numbers.
# Contrast prompts are the same questions with the numbers swapped for vague words like "some" or "many".
# So the two sets differ mostly in one thing: whether numbers are there.

# %%
positive = [
 "Tom has 12 apples and buys 7 more. How many apples does he have now?",
 "A box holds 24 pencils. If 9 are taken out, how many are left?",
 "Sarah reads 15 pages a day for 4 days. How many pages does she read?",
 "There are 36 students and 6 tables. How many students sit at each table?",
 "If a shirt costs 20 dollars and is discounted by 5 dollars, what is the price?",
 "John ran 3 miles on Monday and 8 miles on Tuesday. How many miles did he run?",
 "A farmer has 45 cows and sells 18 of them. How many cows remain?",
 "Each bag has 14 marbles. How many marbles are in 3 bags?",
 "Lily saved 50 dollars and spent 27 dollars. How much money is left?",
 "A train travels 60 miles in 2 hours. How many miles per hour is that?",
 "Maria baked 32 cookies and gave away 11. How many cookies does she have?",
 "There are 7 rows of chairs with 9 chairs in each row. How many chairs?",
]
contrast = [
 "Tom has some apples and buys a few more. How many apples does he have now?",
 "A box holds many pencils. If some are taken out, how many are left?",
 "Sarah reads several pages a day for a few days. How many pages does she read?",
 "There are many students and some tables. How many students sit at each table?",
 "If a shirt costs a lot and is discounted by a bit, what is the price?",
 "John ran some miles on Monday and more miles on Tuesday. How many miles did he run?",
 "A farmer has many cows and sells some of them. How many cows remain?",
 "Each bag has some marbles. How many marbles are in a few bags?",
 "Lily saved some money and spent part of it. How much money is left?",
 "A train travels far in a couple of hours. How many miles per hour is that?",
 "Maria baked many cookies and gave away some. How many cookies does she have?",
 "There are several rows of chairs with some chairs in each row. How many chairs?",
]

def mlp_acts(prompt):
    """Run one prompt and return MLP neuron activations after the nonlinearity.
    Shape: [n_layers, n_positions, d_mlp]. Position 0 (the BOS token) is dropped."""
    toks = model.to_tokens(prompt)
    _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("mlp.hook_post"))
    return torch.stack([cache["post", l][0, 1:] for l in range(N_LAYERS)])

def max_over_positions(prompts):
    return torch.stack([mlp_acts(p).max(dim=1).values for p in prompts])

# %% [markdown]
# ## 2. Rank neurons by selectivity
# For each prompt we take each neuron's largest activation across positions.
# The selectivity score is the average on positive prompts minus the average on contrast prompts.
# A high score means the neuron fires on the math prompts and stays quiet on the look-alike prompts.

# %%
pos_max = max_over_positions(positive)
neg_max = max_over_positions(contrast)
score = pos_max.mean(0) - neg_max.mean(0)
top = torch.topk(score.flatten(), 10)
ranking = []
for v, i in zip(top.values.tolist(), top.indices.tolist()):
    l, n = divmod(i, D_MLP)
    ranking.append({"neuron": f"L{l}.{n}", "layer": l, "index": n, "score": round(v, 3),
                    "pos_mean_max": round(pos_max[:, l, n].mean().item(), 3),
                    "neg_mean_max": round(neg_max[:, l, n].mean().item(), 3)})
    print(f"L{l}.{n}: score {v:.2f}  positive {pos_max[:, l, n].mean():.2f}  contrast {neg_max[:, l, n].mean():.2f}")
RESULTS["ranking"] = ranking
LAYER, NEURON = ranking[0]["layer"], ranking[0]["index"]
print(f"\nOur first neuron: L{LAYER}.{NEURON}")

# %% [markdown]
# ## 3. Where does it fire on real text?
# We run 300 documents from pile-10k, a small public sample of The Pile, cut to 128 tokens each.
# Then we look at the tokens where the neuron activates most.

# %%
ds = load_dataset("NeelNanda/pile-10k", split="train")
N_SEQ, SEQ = 300, 128
seqs = []
for t in ds["text"]:
    ids = model.to_tokens(t)[0, :SEQ]
    if ids.shape[0] >= SEQ:
        seqs.append(ids)
    if len(seqs) >= N_SEQ:
        break
corpus = torch.stack(seqs)
acts_L0 = []
for i in range(0, N_SEQ, 20):
    _, cache = model.run_with_cache(corpus[i:i+20], names_filter=lambda n: n == "blocks.0.mlp.hook_post")
    acts_L0.append(cache["post", 0])
acts_L0 = torch.cat(acts_L0)  # [N_SEQ, SEQ, D_MLP]
strs = [model.to_str_tokens(corpus[i]) for i in range(N_SEQ)]
flat_str = [s for row in strs for s in row]
print("corpus tokens:", len(flat_str))
RESULTS["corpus_tokens"] = len(flat_str)

def token_type(s):
    core = s.strip()
    if core and core.isdigit():
        return "digit, leading space" if s.startswith(" ") else "digit, no leading space"
    if s == " ":
        return "lone space"
    return "not a digit"

types = [token_type(s) for s in flat_str]
NUMBER_WORDS = {"one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve",
                "twenty","thirty","forty","fifty","hundred","thousand","million","once","twice"}

def neuron_stats(n):
    a = acts_L0[:, :, n].flatten()
    out = {}
    for t in ["digit, leading space", "digit, no leading space", "lone space", "not a digit"]:
        idx = torch.tensor([k for k, x in enumerate(types) if x == t])
        v = a[idx]
        out[t] = {"n": len(idx), "mean": round(v.mean().item(), 3), "frac_above_1": round((v > 1).float().mean().item(), 4)}
    fire = a > 1
    is_digit = torch.tensor([types[k].startswith("digit") for k in range(len(types))])
    out["fires_above_1"] = int(fire.sum())
    out["precision_digit"] = round(is_digit[fire].float().mean().item(), 4) if fire.any() else None
    out["recall_digit"] = round((fire & is_digit).sum().item() / is_digit.sum().item(), 4)
    nw = torch.tensor([s.strip().lower() in NUMBER_WORDS for s in flat_str])
    out["number_words"] = {"n": int(nw.sum()), "mean": round(a[nw].mean().item(), 3), "max": round(a[nw].max().item(), 3)}
    order = torch.argsort(a, descending=True)[:12]
    ctxs = []
    for j in order.tolist():
        si, p = divmod(j, SEQ)
        left = "".join(strs[si][max(0, p-6):p])
        right = "".join(strs[si][p+1:p+3])
        ctxs.append({"act": round(a[j].item(), 2), "before": left.replace("\n", "\\n"), "token": strs[si][p].replace("\n", "\\n"), "after": right.replace("\n", "\\n")})
    out["top_contexts"] = ctxs
    return out

for n in [NEURON, 763]:
    s = neuron_stats(n)
    RESULTS[f"L0.{n}_corpus"] = s
    print(f"\n=== L0.{n}")
    for t in ["digit, leading space", "digit, no leading space", "lone space", "not a digit"]:
        print("  ", t, s[t])
    print("   fires>1:", s["fires_above_1"], "precision (digit):", s["precision_digit"], "recall (digit):", s["recall_digit"])
    print("   number words:", s["number_words"])
    for c in s["top_contexts"]:
        print(f"   {c['act']:.2f}  {c['before']}[{c['token']}]{c['after']}")

# %% [markdown]
# ## 4. Controls
# Control 1: token identity. Does the neuron fire on digits only, or also on number words like "three"?
# Control 2: position. Does it fire on digits at the start of a prompt, where there is no leading space?
# Control 3: context. Do digits in dates, addresses, and code fire it, or only digits in math?
# These checks ask whether a simpler shortcut explains the neuron.

# %%
checks = {
 "digit at start, no leading space": "12 apples are in the basket.",
 "digit in the middle, leading space": "There are 12 apples in the basket.",
 "number word": "There are twelve apples in the basket.",
 "year": "The company was founded in 1987.",
 "address": "The office is at 350 Fifth Avenue.",
 "code": "for i in range(10): print(i)",
}
control_rows = []
for label, p in checks.items():
    toks = model.to_tokens(p)
    a = mlp_acts(p)[0, :, NEURON]
    a763 = mlp_acts(p)[0, :, 763]
    row = {"label": label, "prompt": p, "tokens": [(s, round(x, 2), round(y, 2)) for s, x, y in zip(model.to_str_tokens(toks[0])[1:], a.tolist(), a763.tolist())]}
    control_rows.append(row)
    print(f"\n{label}: {p}")
    print("   " + "  ".join(f"{s!r}:{x:.2f}/{y:.2f}" for s, x, y in row["tokens"]))
RESULTS["controls_prompts"] = control_rows

# %% [markdown]
# ## 5. Causal check: turn the neuron off
# Correlation is not causation. A neuron can fire on digits without the model using it.
# So we set the neuron's activation to 0 at every position (zero ablation) and see what changes.
# We measure the change in the model's next token predictions on pile-10k, split by whether the next token is a digit.
# As a baseline, we do the same for 20 random layer 0 neurons.

# %%
DIG = torch.tensor([i for i in range(model.cfg.d_vocab) if (s := model.tokenizer.decode([i]).strip()) and s.isdigit()])

def zero_neuron(layer, n):
    def hook(act, hook):
        act[..., n] = 0.0
        return act
    return (f"blocks.{layer}.mlp.hook_post", hook)

def ablation_effect(layer, n, n_seq=150):
    kl_d, kl_o, dlp_d, top_same = [], [], [], 0
    total = 0
    for i in range(0, n_seq, 10):
        b = corpus[i:i+10]
        lb = torch.log_softmax(model(b), -1)
        la = torch.log_softmax(model.run_with_hooks(b, fwd_hooks=[zero_neuron(layer, n)]), -1)
        kl = (lb.exp() * (lb - la)).sum(-1)[:, :-1]
        nxt = b[:, 1:]
        is_d = torch.tensor([[token_type(model.tokenizer.decode([x])).startswith("digit") for x in row.tolist()] for row in nxt])
        kl_d += kl[is_d].tolist(); kl_o += kl[~is_d].tolist()
        lp_b = lb[:, :-1].gather(-1, nxt[..., None])[..., 0]
        lp_a = la[:, :-1].gather(-1, nxt[..., None])[..., 0]
        dlp_d += (lp_a - lp_b)[is_d].tolist()
        top_same += (lb[:, :-1].argmax(-1) == la[:, :-1].argmax(-1)).sum().item(); total += kl.numel()
    return {"kl_next_digit": st.mean(kl_d), "kl_next_other": st.mean(kl_o), "dlogp_next_digit": st.mean(dlp_d),
            "top1_unchanged": top_same / total, "n_next_digit": len(kl_d)}

target = ablation_effect(0, NEURON)
print(f"\nAblate L0.{NEURON}:", {k: round(v, 4) for k, v in target.items()})
g = torch.Generator().manual_seed(0)
rand_ns = [n for n in torch.randperm(D_MLP, generator=g).tolist() if n != NEURON][:20]
rand_eff = [ablation_effect(0, n) for n in rand_ns]
rand_summary = {k: st.mean(r[k] for r in rand_eff) for k in ["kl_next_digit", "kl_next_other", "dlogp_next_digit"]}
rand_summary["kl_next_digit_max"] = max(r["kl_next_digit"] for r in rand_eff)
print("Random layer 0 neurons (20):", {k: round(v, 4) for k, v in rand_summary.items()})
RESULTS["ablation_target"] = {k: round(v, 5) for k, v in target.items()}
RESULTS["ablation_random"] = {k: round(v, 5) for k, v in rand_summary.items()}
RESULTS["ablation_random_neurons"] = rand_ns

# %% [markdown]
# ## 6. What does the neuron write?
# Each MLP neuron adds its activation times one fixed vector (its row of W_out) to the residual stream.
# Multiplying that vector by the unembedding shows which next tokens the neuron pushes up or down.
# This is the neuron's direct effect on the output. Later layers can still change it.

# %%
direct = model.W_out[0, NEURON] @ model.W_U
order = torch.argsort(direct, descending=True)
is_dig = torch.zeros(model.cfg.d_vocab, dtype=torch.bool); is_dig[DIG] = True
dla = {"top20": [model.tokenizer.decode([i]) for i in order[:20].tolist()]}
for k in [10, 50, 100]:
    dla[f"digit_frac_top{k}"] = round(is_dig[order[:k]].float().mean().item(), 3)
dla["mean_digit_logit"] = round(direct[DIG].mean().item(), 3)
dla["mean_all_logit"] = round(direct.mean().item(), 3)
dla["n_digit_tokens"] = len(DIG); dla["vocab"] = model.cfg.d_vocab
print("\nDirect logit effect:", dla)
RESULTS["direct_logit"] = dla

# %% [markdown]
# ## 7. Causal check: turn the neuron on
# We clamp the neuron to a fixed value at every position of prompts that contain no digits,
# and measure the total probability the model puts on digit tokens as the next token.

# %%
nodigit = ["The weather today is", "She walked into the room and", "My favorite color is",
           "The president of the United States is", "I went to the store to buy some", "Once upon a time there was a"]

def clamp(layer, n, value):
    def hook(act, hook):
        act[..., n] = value
        return act
    return (f"blocks.{layer}.mlp.hook_post", hook)

steer = {}
for label, hooks in [("base", []), ("clamp 3.5", [clamp(0, NEURON, 3.5)]), ("clamp 7.0", [clamp(0, NEURON, 7.0)]),
                     ("random neuron clamp 7.0", [clamp(0, rand_ns[0], 7.0)])]:
    masses = []
    for p in nodigit:
        t = model.to_tokens(p)
        lp = torch.log_softmax(model.run_with_hooks(t, fwd_hooks=hooks)[0, -1], -1)
        masses.append(lp[DIG].exp().sum().item())
    steer[label] = round(st.mean(masses), 4)
    print(f"steer {label}: mean digit probability {steer[label]:.4f}")
steer["random_neuron"] = rand_ns[0]
RESULTS["steering"] = steer

# %% [markdown]
# ## 8. A second neuron: L0.763 and the leading space
# L0.763 also scored high on the math prompts. It fires on digits with a leading space, but not on digits without one.
# GPT-2 counts " 4" and "4" as different tokens. On counting prompts like "1, 2, 3," the model predicts " 4".
# Turning L0.763 off moves probability from " 4" to "4". The number stays right, but the spacing changes.

# %%
count_prompts = [("1, 2, 3,", "4"), ("5, 6, 7,", "8"), ("10, 11, 12,", "13"), ("20, 21, 22,", "23"),
                 ("7, 8, 9,", "10"), ("30, 31, 32,", "33"), ("14, 15, 16,", "17"), ("8, 9, 10,", "11"),
                 ("14, 15, 16,", "17"), ("50, 51, 52,", "53"), ("41, 42, 43,", "44"), ("100, 101, 102,", "103")]
seen = set(); cp = []
for p, w in count_prompts:
    if p not in seen:
        seen.add(p); cp.append((p, w))
word_prompts = [("Monday, Tuesday, Wednesday,", "Thursday"), ("January, February, March,", "April"),
                ("a, b, c,", "d"), ("A, B, C,", "D"), ("June, July, August,", "September"), ("first, second, third,", "fourth")]

def spacing_eval(prompts, layer=None, n=None):
    rows = []
    for p, w in prompts:
        t = model.to_tokens(p)
        hooks = [] if n is None else [zero_neuron(layer, n)]
        pr = torch.softmax(model.run_with_hooks(t, fwd_hooks=hooks)[0, -1], -1)
        rows.append((pr[model.to_single_token(" " + w)].item(), pr[model.to_single_token(w)].item()))
    return rows

spacing = {}
for label, n in [("base", None), ("ablate L0.763", 763), ("ablate L0.908", 908)]:
    for tag, ps in [("counting", cp), ("word sequences", word_prompts)]:
        r = spacing_eval(ps, 0, n)
        spacing[f"{label} | {tag}"] = {"spaced": round(st.mean(x[0] for x in r), 3), "unspaced": round(st.mean(x[1] for x in r), 3),
                                       "either": round(st.mean(x[0] + x[1] for x in r), 3), "n": len(r)}
        print(label, tag, spacing[f"{label} | {tag}"])
RESULTS["spacing"] = spacing

# %% [markdown]
# ## 9. Figure

# %%
fig = plt.figure(figsize=(9, 12), dpi=150, facecolor="white")
gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.05], hspace=0.55, left=0.2, right=0.95, top=0.86, bottom=0.07)
fig.text(0.07, 0.955, "Discovering our first neuron", fontsize=24, weight="bold", color="black")
fig.text(0.07, 0.925, f"GPT-2 small, MLP neuron L{LAYER}.{NEURON}", fontsize=15, color="0.25")

ax1 = fig.add_subplot(gs[0])
names = [r["neuron"] for r in ranking][::-1]
vals = [r["score"] for r in ranking][::-1]
colors = ["0.15" if nm == f"L{LAYER}.{NEURON}" else "0.7" for nm in names]
ax1.barh(names, vals, color=colors)
for y, v in enumerate(vals):
    ax1.text(v + 0.05, y, f"{v:.2f}", va="center", fontsize=10, color="0.2")
ax1.set_xlim(0, max(vals) * 1.18)
ax1.set_title("Selectivity: math prompts minus look-alike prompts", fontsize=13, loc="left", pad=10)
ax1.set_xlabel("mean max activation difference", fontsize=10)
ax1.spines[["top", "right"]].set_visible(False)
ax1.tick_params(labelsize=10)

ax2 = fig.add_subplot(gs[1])
cats = ["digit, leading space", "digit, no leading space", "lone space", "not a digit"]
labels = ["digit with\nleading space", "digit without\nleading space", "lone space", "any other\ntoken"]
m908 = [RESULTS[f"L0.{NEURON}_corpus"][c]["mean"] for c in cats]
m763 = [RESULTS["L0.763_corpus"][c]["mean"] for c in cats]
import numpy as np
x = np.arange(len(cats)); w = 0.38
ax2.bar(x - w/2, m908, w, color="0.15", label=f"L0.{NEURON}")
ax2.bar(x + w/2, m763, w, color="0.75", label="L0.763")
for xi, v in zip(x - w/2, m908):
    ax2.text(xi, v + 0.08 if v >= 0 else v - 0.25, f"{v:.2f}", ha="center", fontsize=9)
for xi, v in zip(x + w/2, m763):
    ax2.text(xi, v + 0.08 if v >= 0 else v - 0.25, f"{v:.2f}", ha="center", fontsize=9)
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=10)
ax2.axhline(0, color="0.3", lw=0.8)
ax2.set_ylim(min(min(m908), min(m763)) - 0.5, max(max(m908), max(m763)) + 0.8)
ax2.set_ylabel("mean activation", fontsize=10)
ax2.set_title("Where each neuron fires on 38,400 tokens of pile-10k", fontsize=13, loc="left", pad=10)
ax2.legend(frameon=False, fontsize=10, loc="upper right")
ax2.spines[["top", "right"]].set_visible(False)

ax3 = fig.add_subplot(gs[2])
ax3.axis("off")
ab = RESULTS["ablation_target"]; rd = RESULTS["ablation_random"]; sp = RESULTS["spacing"]
lines = [
 ("Causal checks", None),
 (f"Turn off L0.{NEURON}: prediction change (KL) before a digit", f"{ab['kl_next_digit']:.4f}"),
 ("Same for 20 random layer 0 neurons, average", f"{rd['kl_next_digit']:.4f}"),
 (f"Turn on L0.{NEURON} (clamp 7) in prompts with no digits:", None),
 ("    probability of a digit as next token", f"{steer['base']:.4f} to {steer['clamp 7.0']:.4f}"),
 ("Turn off L0.763 on counting prompts:", None),
 ("    P(next number with leading space)", f"{sp['base | counting']['spaced']:.2f} to {sp['ablate L0.763 | counting']['spaced']:.2f}"),
 ("    P(next number without leading space)", f"{sp['base | counting']['unspaced']:.2f} to {sp['ablate L0.763 | counting']['unspaced']:.2f}"),
]
y = 0.98
for text, val in lines:
    if val is None and text == "Causal checks":
        ax3.text(0.0, y, text, fontsize=13, weight="bold", transform=ax3.transAxes)
    else:
        ax3.text(0.0, y, text, fontsize=11.5, transform=ax3.transAxes, color="0.1")
        if val is not None:
            ax3.text(1.0, y, val, fontsize=11.5, transform=ax3.transAxes, ha="right", family="monospace")
    y -= 0.125
ax3.plot([0, 1], [1.06, 1.06], color="0.8", lw=1, transform=ax3.transAxes, clip_on=False)

fig.text(0.95, 0.025, "@mariodelgado", fontsize=12, color="0.35", ha="right")
fig.savefig("day7_first_neuron_figure.png", dpi=150, facecolor="white")
print("\nsaved figure")

with open("day7_results.json", "w") as f:
    json.dump(RESULTS, f, indent=1)
print("saved results")
