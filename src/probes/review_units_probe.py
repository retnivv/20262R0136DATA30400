# (1) Real bert-base-uncased token counts of the review queries (how much a 384/512 cut loses).
# (2) Do reviews copy sentences from the item text?
# (3) Attribute units (number+unit, pack/set counts, colours, materials): how often do they agree between
#     reviews and the gold item, and does an attribute-match score help on top of the final pipeline?
# usage: python src/probes/review_units_probe.py [repo_dir] [dir with cands/st_final_val_scores.npz]
import re
import sys

import numpy as np

REPO = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else REPO + "/outputs"
sys.path.insert(0, REPO + "/src")
from utils import load_data, train_val_split, item_text  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cat, train, _ = load_data(REPO + "/data")
_, va = train_val_split(train)
pos = {c["item_id"]: i for i, c in enumerate(cat)}
gold = np.array([pos[q["item_id"]] for q in va])

# ---- (1) token counts
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
per_rev = np.array([[len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in q["reviews"]] for q in va])
per_q = per_rev.sum(1)
item_len = np.array([len(tok(item_text(cat[g]), add_special_tokens=False)["input_ids"]) for g in gold])
print("[tokens] query (5 reviews): median %d, p90 %d; > 384: %.2f, > 512: %.2f, > 1024: %.2f"
      % (np.median(per_q), np.percentile(per_q, 90), (per_q > 384).mean(), (per_q > 512).mean(), (per_q > 1024).mean()))
print("[tokens] single review: median %d, p90 %d, p99 %d; > 128: %.2f, > 256: %.2f"
      % (np.median(per_rev), np.percentile(per_rev, 90), np.percentile(per_rev, 99),
         (per_rev > 128).mean(), (per_rev > 256).mean()))
print("[tokens] gold item text: median %d, p90 %d; > 256: %.2f" % (np.median(item_len), np.percentile(item_len, 90),
                                                                 (item_len > 256).mean()))
print("[tokens] share of query tokens lost: cut 384 %.2f, cut 512 %.2f"
      % (np.maximum(per_q - 384, 0).sum() / per_q.sum(), np.maximum(per_q - 512, 0).sum() / per_q.sum()))

# ---- (2) copied sentences
W = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in on for with is it this that was are be as at by from my i you they".split())


def words(s):
    return [w for w in W.findall(s.lower()) if w not in STOP]


def sents(s):
    return [x for x in re.split(r"(?<=[.!?])\s+|\n", s) if len(words(x)) >= 4]


cover = []
for q, g in zip(va, gold):
    iw = set(words(item_text(cat[g])))
    for r in q["reviews"]:
        for s in sents(r["text"]):
            ws = words(s)
            cover.append(np.mean([w in iw for w in ws]))
cover = np.array(cover)
print("\n[sentences] review sentences: %d; share of their words found in the gold item text: median %.2f; "
      "sentences with >= 80%% of words in item text: %.3f, = 100%%: %.3f"
      % (len(cover), np.median(cover), (cover >= 0.8).mean(), (cover == 1).mean()))

# ---- (3) attribute units
UNIT = {"oz": "oz", "ounce": "oz", "ounces": "oz", "fl": "oz", "inch": "in", "inches": "in", "in": "in", '"': "in",
        "qt": "qt", "quart": "qt", "quarts": "qt", "cup": "cup", "cups": "cup", "lb": "lb", "lbs": "lb",
        "pound": "lb", "pounds": "lb", "ft": "ft", "feet": "ft", "foot": "ft", "cm": "cm", "mm": "mm", "ml": "ml",
        "l": "l", "liter": "l", "liters": "l", "litre": "l", "gallon": "gal", "gallons": "gal", "gal": "gal",
        "pack": "pc", "pcs": "pc", "pc": "pc", "piece": "pc", "pieces": "pc", "count": "pc", "ct": "pc",
        "watt": "w", "watts": "w", "w": "w", "volt": "v", "v": "v", "quart": "qt", "tier": "tier", "tiers": "tier",
        "slice": "slice", "slices": "slice", "drawer": "drawer", "drawers": "drawer", "shelf": "shelf",
        "shelves": "shelf", "burner": "burner", "speed": "speed", "speeds": "speed"}
NUM = r"(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve)"
WORDNUM = dict(one="1", two="2", three="3", four="4", five="5", six="6", seven="7", eight="8", nine="9", ten="10",
               twelve="12")
RX1 = re.compile(NUM + r"\s*-?\s*(" + "|".join(sorted(map(re.escape, UNIT), key=len, reverse=True)) + r")\b")
RX2 = re.compile(r"(?:set|pack|box) of\s+" + NUM)
COLORS = set("black white red blue green yellow pink purple orange gray grey silver gold brown beige ivory navy teal "
             "turquoise copper bronze cream clear".split())
MATS = set("stainless steel cast iron ceramic porcelain glass bamboo wood wooden plastic silicone copper aluminum "
           "cotton linen velvet leather marble stoneware acacia nonstick enamel granite polyester microfiber".split())


def units(text):
    t = text.lower()
    out = {f"{WORDNUM.get(n, n).rstrip('0').rstrip('.') if '.' in n else WORDNUM.get(n, n)}{UNIT[u]}"
           for n, u in RX1.findall(t)}
    out |= {f"{WORDNUM.get(n, n)}pc" for n in RX2.findall(t)}
    ws = set(W.findall(t))
    return out, ws & COLORS, ws & MATS


qa = [units(" ".join(r["text"] for r in q["reviews"])) for q in va]
ia = {}


def item_units(i):
    if i not in ia:
        ia[i] = units(item_text(cat[i]))
    return ia[i]


for k, name in enumerate(["number+unit", "colour", "material"]):
    has_q = np.mean([len(a[k]) > 0 for a in qa])
    agree = np.mean([len(a[k] & item_units(g)[k]) > 0 for a, g in zip(qa, gold) if a[k]])
    print(f"[units] {name:12s}: queries mentioning one {has_q:.2f}; of those, gold item shares one {agree:.2f}")

# attribute-match score on the final pipeline's top-100 (val), w tuned on one half, scored on the other half
V = np.load(OUT + "/cands/st_final_val_scores.npz")
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
base = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
idx = V["idx"]
att = np.zeros(idx.shape, np.float32)
for r in range(len(va)):
    for c, i in enumerate(idx[r]):
        iu = item_units(i)
        att[r, c] = len(qa[r][0] & iu[0]) + 0.5 * len(qa[r][1] & iu[1]) + 0.5 * len(qa[r][2] & iu[2])


def r10(s, rows):
    top = np.take_along_axis(idx[rows], np.argsort(-s[rows], 1)[:, :10], 1)
    return (top == gold[rows, None]).any(1).mean()


rng = np.random.RandomState(42)
perm = rng.permutation(len(va))
A, B = perm[:1000], perm[1000:]
print(f"\n[attr] base val R@10 {r10(base, np.arange(len(va))):.4f}")
for w in [0.1, 0.25, 0.5, 1.0]:
    s = base + w * att
    print(f"[attr] + {w} * attribute matches: half A {r10(s, A):.4f} (base {r10(base, A):.4f}), "
          f"half B {r10(s, B):.4f} (base {r10(base, B):.4f})")
