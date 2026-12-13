"""Room on the non-memory side (val, m5a setting, no hubness unless stated). CPU, about 2 min with the feature cache.
1. where the gold item is, and what sits above it
2. recall by length of the gold item's catalog text (the CE sees about 190 item tokens) and by query length
3. how many confident predictions there are (pseudo labels): precision on val, count on test
4. removing items that another query claims with high confidence (hard version of hubness reduction)
usage (repo root): python src/probes/nonmemory_room_probe.py outputs/cache/feat26.pkl"""
import pickle, sys
import numpy as np
sys.path.insert(0, "src")
from final_fuse import inv_softmax, top10, z
from two_case import Gate, lsm, two_case
from utils import item_text, load_data, train_val_split, write_submission

cat, full, test = load_data("data"); tr, va = train_val_split(full); n = len(cat)
ids = np.array([c["item_id"] for c in cat]); pos = {c["item_id"]: i for i, c in enumerate(cat)}
gv = np.array([pos[q["item_id"]] for q in va]); qids = [q["query_id"] for q in test]
mem = np.zeros(n, bool); mem[[pos[q["item_id"]] for q in tr]] = True
OUT = "outputs/aws_results/results_1212_0853/outputs"
T, V = np.load(f"{OUT}/cands/final_ce_test_scores.npz"), np.load(f"{OUT}/cands/final_ce_val_scores.npz")
it, iv = T["idx"], V["idx"]; gin = iv == gv[:, None]
mv, mt = z(V["ce"]) + float(V["w"]) * z(V["hyb"]), z(T["ce"]) + float(T["w"]) * z(T["hyb"])
Fv, Ft, F18, lcv, lct, lct18 = pickle.load(open(sys.argv[1], "rb"))
rho = 1 - float(gin.any(1).mean()); t = 1.2
kw = dict(t=t, w={"zr": .5, "zd": 1.0, "time": .5, "help": .5, "len": .5, "ver": .5}, cat_w=1.0, outside=5, rho=rho)
sv, ev, dv, prv = two_case(mv, iv, Fv, p=.5, lcat=lcv, **kw); st, et, dt, prt = two_case(mt, it, Ft, p=.5, lcat=lct, **kw)
s18, e18, d18, pr18 = two_case(mt, it, F18, p=.5, lcat=lct18, **kw); gate = Gate(dv, d18, float(Fv["mem"].mean()))
pv, pt = gate.posterior(dv, prv), gate.posterior(dt, prt)
sv = two_case(mv, iv, Fv, p=pv, lcat=lcv, **kw)[0]; st = two_case(mt, it, Ft, p=pt, lcat=lct, **kw)[0]
s18 = two_case(mt, it, F18, p=gate.posterior(d18, pr18), lcat=lct18, **kw)[0]
rec = lambda s, e=ev: float((top10(s, e) == gv[:, None]).any(1).mean())

print("== 1. where is the gold item (val, two-case + gate, no hubness)")
o = np.argsort(-sv, 1); ranked = np.take_along_axis(ev, o, 1); hit = ranked == gv[:, None]
rk = np.where(hit.any(1), hit.argmax(1) + 1, 9999)
for lo, hi in ((1, 1), (2, 3), (4, 10), (11, 15), (16, 20), (21, 30), (31, 9998), (9999, 9999)):
    print(f"   gold rank {lo}-{hi if hi < 9998 else ''}: {np.mean((rk >= lo) & (rk <= hi)):.4f}")
print(f"   R@10 {np.mean(rk <= 10):.4f}, R@15 {np.mean(rk <= 15):.4f}, R@20 {np.mean(rk <= 20):.4f}, R@30 {np.mean(rk <= 30):.4f}, in the list {np.mean(rk < 9999):.4f}")
sb = np.where(mem[iv], -np.inf, mv + t * lcv); ob = np.take_along_axis(iv, np.argsort(-sb, 1), 1); rb = np.where((ob == gv[:, None]).any(1), (ob == gv[:, None]).argmax(1) + 1, 9999)
print(f"   without any train item (perfect gate): R@10 {np.mean(rb <= 10):.4f}, R@15 {np.mean(rb <= 15):.4f}, R@20 {np.mean(rb <= 20):.4f}, R@5 {np.mean(rb <= 5):.4f}, R@1 {np.mean(rb == 1):.4f}")
near = (rk > 10) & (rk <= 20)
memr = Fv["mem"][ranked]
print(f"   gold at 11-20 ({near.sum()} queries): train items in the top ten {memr[near, :10].sum(1).mean():.2f} (all queries {memr[:, :10].sum(1).mean():.2f}); "
      f"mean p_q {pv[near].mean():.3f} (all {pv.mean():.3f})")
store = lambda i: (cat[i].get("store") or "").strip().lower()
same = [np.mean([store(j) == store(gv[i]) and store(j) != "" for j in ranked[i, :rk[i] - 1] if not Fv["mem"][j]] or [0]) for i in np.where((rk > 10) & (rk < 9999))[0]]
print(f"   gold at 11+: share of the non-train items above it that have the gold item's store name {np.mean(same):.3f}")

print("\n== 2. by length of the gold item's catalog text (words) and of the query")
il = np.array([len(item_text(cat[g]).split()) for g in gv]); ql = np.array([sum(len(x["text"].split()) for x in q["reviews"]) for q in va])
for name, x in (("item words", il), ("query words", ql)):
    qs = np.quantile(x, [0, .25, .5, .75, 1])
    print(f"   {name}: " + "  ".join(f"{int(qs[i])}-{int(qs[i + 1])}: R@10 {np.mean(rb[(x >= qs[i]) & (x <= qs[i + 1])] <= 10):.3f} (in list {np.mean(rb[(x >= qs[i]) & (x <= qs[i + 1])] < 9999):.3f})" for i in range(4)))
print("   both: rows item-length half, columns query-length half (R@10 without train items)")
for a, an in ((il <= np.median(il), "short item"), (il > np.median(il), "long item")):
    print(f"      {an}: " + "  ".join(f"{bn} {np.mean(rb[a & b] <= 10):.3f}" for b, bn in ((ql <= np.median(ql), "short query"), (ql > np.median(ql), "long query"))))

print("\n== 3. confident predictions: rank-1 posterior (exp(score / t)) -> precision on val, count on test")
p1v = np.exp(np.sort(sv, 1)[:, -1] / t); p1t = np.exp(np.sort(st, 1)[:, -1] / t); top_t = top10(st, et)[:, 0]
for th in (.5, .7, .8, .9, .95, .99):
    m = p1v >= th
    mt_ = p1t >= th
    print(f"   posterior >= {th}: val {m.mean():.3f} of the queries, rank-1 correct {np.mean(rk[m] == 1):.3f} | test {mt_.mean():.3f} of the queries = {mt_.sum()} "
          f"({(mt_ & Ft['mem'][top_t]).sum()} train items, {(mt_ & ~Ft['mem'][top_t]).sum()} other items)")

print("\n== 4. remove from every other query the items a test query claims with high confidence")
print("   val: claims come from the test queries scored against the 18k memory (val items are non-memory for every query)")
p18 = np.exp(np.sort(s18, 1)[:, -1] / t); top18 = top10(s18, e18)[:, 0]
for th in (.5, .7, .8, .9, .95):
    claimed = np.zeros(n, bool); claimed[top18[p18 >= th]] = True
    s2 = np.where(claimed[ev], -np.inf, sv)
    print(f"   threshold {th}: {claimed.sum()} items claimed, val gold items removed by mistake {claimed[gv].mean():.4f}, val R@10 {rec(sv):.4f} -> {rec(s2):.4f}; "
          f"only non-train claims: {rec(np.where((claimed & ~mem)[ev], -np.inf, sv)):.4f}; only train claims: {rec(np.where((claimed & mem)[ev], -np.inf, sv)):.4f}")
print("   test files: claims and removal inside the test set, then hubness tau 2 lam 0.5")
base = top10(inv_softmax(st, et, n, 2.0, 0.5), et)
for tag, th in (("m10a", .95), ("m10b", .9), ("m10c", .8), ("m10d", .7)):
    own = p1t >= th; claimed = np.zeros(n, bool); claimed[top_t[own]] = True
    cnt = np.bincount(top_t[own], minlength=n)                       # an item claimed by two queries is kept for both
    rm = claimed[et] & ~((et == top_t[:, None]) & own[:, None]) & (cnt[et] == 1)
    s2 = np.where(rm, -np.inf, st); tt = top10(inv_softmax(s2, et, n, 2.0, 0.5), et)
    write_submission(f"{OUT}/submissions/2021190616_{tag}.csv", qids, ids[tt].tolist())
    print(f"   {tag} threshold {th}: {own.sum()} claiming queries, {claimed.sum()} items ({(cnt > 1).sum()} claimed twice or more), removed entries per query {rm.sum(1).mean():.2f}, "
          f"of them in the old top ten {np.mean([len(set(a) - set(b)) for a, b in zip(base, tt)]):.2f} changed per query")
