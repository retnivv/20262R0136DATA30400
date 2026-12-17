"""Last step of run_final.sh: fuse the final scores and write the Kaggle files.

Over the candidates the cross-encoder scored (outputs/cands/<scores>_test_scores.npz):
  1. meta = z(CE) + w z(hybrid), w = the hybrid weight rerank.py picked on val.
  2. the train reviews as a memory (train items can be test answers, TA 11-15). --rule:
     two_case (default; src/two_case.py): the candidates are split into train items and the rest. Train candidates
        get the evidence of the query's reviews against their own 5 train reviews: review-to-review BM25 (--zr_w), the
        set-to-set score of the review-to-review bi-encoder (--zd_w with --dense: the chunk vectors written by
        review_match.py --emb) and the likelihood ratio of the review timestamps (--time_w; optionally helpful
        votes, review length, verified purchase). Each side is turned
        into probabilities (softmax, temperature fitted on val) and the two lists are merged with the share p of
        queries whose answer is a train item (--p, or per query with --gate). Optional: --cat_w (time prior from the
        catalog text for the other side), --outside (train items outside the candidate list).
     aug (the rule before 2026-12-12, kept for the ablation): one list, meta + rev_w z(BM25 over store + features +
        description with the 5 train reviews appended to each train item).
     Val gold is never a train-split item, so val shows only what a query WITHOUT memory gets; the settings of the
     memory side (p, zr_w, time_w, rev_w) were picked on the Kaggle public board.
  3. hubness reduction (inverted softmax over the test pool):
        s' = s / tau - lam * log( sum over test queries whose candidates include the item of exp(s / tau) )
     An item that many test queries rank high is pushed down. Train gold items are all distinct; if test was
     built the same way, an item answers at most one test query (assumption, not checkable without labels).
     Uses the test reviews and model scores only, never a test label.
Val check (printed): the same rule with the train split as the memory; hubness pool = val + test.

Writes outputs/submissions/<id>_<tag>.csv (the --primary setting), <id>_<tag>_nohub.csv and
<id>_<tag>_t<tau>_l<lam>.csv for every --hub setting, plus top-10 JSON files for the case studies.

  python src/final_fuse.py --scores final_teacher --tag teacher --hub 2:0.5 4:0.5 --primary 2:0.5   (Kaggle 0.82888)
  python src/final_fuse.py --scores final_ce --tag best --time_model mix --help_w 0.5 --len_w 0.5 --ver_w 0.5 \
         --cat_w 1.0 --gate mass --outside 5 --zd_w 1.0 --dense outputs/cands/rm_base_emb.npz   (Kaggle 0.86927)
  python src/final_fuse.py --scores final_teacher --tag clean --hub --primary none   (no test-pool step)
  python src/final_fuse.py --scores final_ce --tag old --rule aug --rev_w 1.0 --hub 4:0.5 2:0.5 --primary 4:0.5
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from bm25 import BM25
from two_case import CatalogTime, FieldModel, Gate, TimeModel, lsm, memory_features, review_times, two_case
from utils import item_text, load_data, query_text, save_predictions, set_seed, train_val_split, write_submission


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def inv_softmax(s, idx, n_items, tau, lam):
    e = np.exp(s / tau - (s / tau).max())   # -inf (a column a query does not use) gives 0
    col = np.bincount(idx.ravel(), weights=e.ravel(), minlength=n_items)
    return s / tau - lam * np.log(col[idx] + 1e-30)


def top10(s, idx):
    return np.take_along_axis(idx, np.argsort(-s, 1)[:, :10], 1)


def main(args):
    set_seed()  # nothing below draws from the global generators; fixed anyway (course rule)
    out = Path(args.out_dir)
    sub = out / "submissions"
    sub.mkdir(parents=True, exist_ok=True)
    catalog, full_train, test = load_data(args.data_dir)  # every train query (incl. the val split) gives reviews
    tr, val = train_val_split(full_train)
    ids = np.array([c["item_id"] for c in catalog])
    pos = {c["item_id"]: i for i, c in enumerate(catalog)}
    gv = np.array([pos[q["item_id"]] for q in val])
    T = np.load(out / "cands" / f"{args.scores}_test_scores.npz")
    V = np.load(out / "cands" / f"{args.scores}_val_scores.npz")
    idx_t, idx_v, w = T["idx"], V["idx"], float(T["w"])
    pair_t = z(T["ce"]) + w * z(T["hyb"])
    meta_v = z(V["ce"]) + float(V["w"]) * z(V["hyb"])
    rv = {q["item_id"]: query_text(q) for q in full_train}
    report = {"tag": args.tag, "scores": args.scores, "depth": int(idx_t.shape[1]), "w": w, "rule": args.rule, "runs": []}

    if args.rule == "aug":
        print(f"{args.scores}: depth {idx_t.shape[1]}, hybrid weight w={w} (picked on val), review BM25 weight {args.rev_w}")
        # review-augmented BM25 over the test candidates
        b = BM25(3.0, 1.0).fit([item_text(it, ["store", "features", "description"]) + " " + rv.get(it["item_id"], "")
                                for it in catalog])
        qm = b.query_matrix([query_text(x) for x in test], "log")
        rs = np.zeros(idx_t.shape, np.float32)
        for s in range(0, len(test), 1000):
            rs[s:s + 1000] = np.take_along_axis((qm[s:s + 1000] @ b.W).toarray(), idx_t[s:s + 1000], 1)
        base_t, base_v, pool_t = pair_t + args.rev_w * z(rs), meta_v, pair_t   # val pool: test without the review term
        ext_t, ext_v = idx_t, idx_v
        report["rev_w"] = args.rev_w
    else:
        n = len(catalog)
        wts = {"zr": args.zr_w, "zd": args.zd_w, "time": args.time_w, "help": args.help_w, "len": args.len_w,
               "ver": args.ver_w, "rate": args.rate_w}
        tm = TimeModel(review_times(full_train), review_times(tr), args.time_model)
        fms = {f: FieldModel(f, tr) for f in ("help", "len", "ver", "rate") if wts[f]}
        mem_tr = np.isin(ids, [q["item_id"] for q in tr])
        gin = idx_v == gv[:, None]
        t = round(float(max(np.arange(0.3, 3.01, 0.1), key=lambda t: lsm(meta_v, ~mem_tr[idx_v], t)[gin].mean())), 1)
        rho = 1 - float(gin.any(1).mean())
        print(f"{args.scores}: depth {idx_t.shape[1]}, hybrid weight w={w} (picked on val) | two-case rule: temperature {t} "
              f"(val), weights {({k: v for k, v in wts.items() if v})}, p {args.p if args.gate == 'none' else 'gate ' + args.gate}, "
              f"catalog time prior {args.cat_w}, outside {args.outside} (prior mass outside the candidates {rho:.4f})")
        print(f"time model ({args.time_model}): {tm.describe()}")
        for m in fms.values():
            print(m.describe())
        short = 100 if args.outside else 0
        # review bi-encoders (--dense): chunk vectors of the val / test / all train review sets; the train split's
        # rows are cut out of the latter for the val check
        if bool(args.zd_w) != bool(args.dense):
            raise SystemExit("--zd_w and --dense go together")
        E = []
        row = {q["query_id"]: i for i, q in enumerate(full_train)}
        keep = np.array([row[q["query_id"]] for q in tr])
        for f in args.dense:
            Z = np.load(f)
            e = {k: (Z[k + "_emb"], Z[k + "_own"]) for k in ("val", "test", "full")}
            cnt = np.bincount(e["full"][1])
            start = np.cumsum(cnt) - cnt
            e["tr"] = (e["full"][0][np.concatenate([np.arange(start[r], start[r] + cnt[r]) for r in keep])],
                       np.repeat(np.arange(len(keep)), cnt[keep]))
            E.append(e)
        dn = lambda q, m: [(*e[q], *e[m]) for e in E] or None
        Fv = memory_features(val, tr, idx_v, pos, n, tm, fms, short, dn("val", "tr"))            # val: memory = the train split
        Ft = memory_features(test, full_train, idx_t, pos, n, tm, fms, short, dn("test", "full"))   # test: memory = all train queries
        lcv = lct = lct18 = None
        if args.cat_w:
            ct = CatalogTime(catalog)
            for tag, src in (("tr", tr), ("full", full_train)):
                r2, sd = ct.fit(tag, src, pos)
                print(f"catalog text -> review time ({tag}): out-of-fold R2 {r2:.3f}, residual std {sd:.2f} y")
            lcv, lct, lct18 = ct.llr("tr", val, idx_v), ct.llr("full", test, idx_t), ct.llr("tr", test, idx_t)
        kw = dict(t=t, w=wts, cat_w=args.cat_w, outside=args.outside, rho=rho)
        base_v, ext_v, d_v, pr_v = two_case(meta_v, idx_v, Fv, p=args.p, lcat=lcv, **kw)
        base_t, ext_t, d_t, pr_t = two_case(pair_t, idx_t, Ft, p=args.p, lcat=lct, **kw)
        if args.gate != "none":
            # the gate's reference sample: the test queries against the same memory as val (the train split)
            F18 = memory_features(test, tr, idx_t, pos, n, tm, fms, short, dn("test", "tr"))
            d_18, pr_18 = two_case(pair_t, idx_t, F18, lcat=lct18, **kw)[2:]
            gate = Gate(d_v, d_18, float(Fv["mem"].mean()))
            prior = (lambda pr, F: pr) if args.gate == "mass" else (lambda pr, F: np.full(len(pr), F["mem"].mean()))
            p_v, p_t, p_18 = (gate.posterior(d, prior(pr, F)) for d, pr, F in ((d_v, pr_v, Fv), (d_t, pr_t, Ft), (d_18, pr_18, F18)))
            qs = np.quantile(d_18, [.01, .1, .3, .5, .7, .9, .99])
            print("gate: density ratio test / val at the 1/10/30/50/70/90/99% points of test: "
                  + " ".join(f"{x:.2f}" for x in gate.ratio(qs)) + f" (a mixture cannot go below {1 - gate.pi:.2f})")
            print(f"gate: mean p_q val {p_v.mean():.3f} | test, train-split memory {p_18.mean():.3f} (share of memory "
                  f"items {F18['mem'].mean():.2f}) | test, full memory {p_t.mean():.3f} ({Ft['mem'].mean():.2f})")
            base_v = two_case(meta_v, idx_v, Fv, p=p_v, lcat=lcv, **kw)[0]
            base_t = two_case(pair_t, idx_t, Ft, p=p_t, lcat=lct, **kw)[0]
            report["gate_mean_p"] = {"val": float(p_v.mean()), "test_train_split": float(p_18.mean()), "test": float(p_t.mean())}
        pool_t = base_t
        report.update({"temperature": t, "weights": wts, "p": args.p, "gate": args.gate, "cat_w": args.cat_w,
                       "outside": args.outside, "time_model": args.time_model, "dense": [str(f) for f in args.dense]})

    is_train = np.isin(ids, list(rv))
    qids = [q["query_id"] for q in test]

    def describe(name, top, val_r10):
        c = np.bincount(top[:, 0], minlength=len(catalog))
        row = {"name": name, "val_R@10": round(float(val_r10), 4),
               "test_rank1_shared": round(float((c[top[:, 0]] > 1).mean()), 3),
               "test_rank1_train_item": round(float(is_train[top[:, 0]].mean()), 3)}
        report["runs"].append(row)
        print(f"{name:18s} val R@10 {row['val_R@10']:.4f} | test rank-1 shared by >1 query "
              f"{row['test_rank1_shared']:.3f}, rank-1 is a train item {row['test_rank1_train_item']:.3f}")

    files = {}
    tb = top10(base_t, ext_t)
    describe("no hubness", tb, (top10(base_v, ext_v) == gv[:, None]).any(1).mean())
    files["none"] = sub / f"{args.student_id}_{args.tag}_nohub.csv"
    write_submission(files["none"], qids, ids[tb].tolist())
    save_predictions(out / f"{args.tag}_nohub_test_top10.json", qids, ids[tb].tolist())
    save_predictions(out / f"{args.tag}_val_top10.json", [q["query_id"] for q in val], ids[top10(base_v, ext_v)].tolist())

    pool_idx = np.vstack([ext_v, ext_t])
    pool_s = np.vstack([base_v, pool_t])
    tops = {}
    for tau, lam in args.hub:
        key = f"{tau:g}:{lam:g}"
        sv = inv_softmax(pool_s, pool_idx, len(catalog), tau, lam)[:len(val)]
        tt = top10(inv_softmax(base_t, ext_t, len(catalog), tau, lam), ext_t)
        describe(f"tau {tau:g} lam {lam:g}", tt, (top10(sv, ext_v) == gv[:, None]).any(1).mean())
        files[key] = sub / f"{args.student_id}_{args.tag}_t{tau:g}_l{lam:g}.csv"
        write_submission(files[key], qids, ids[tt].tolist())
        tops[key] = tt

    if args.primary not in files:
        raise SystemExit(f"--primary {args.primary} is not one of: none, " + ", ".join(k for k in files if k != "none"))
    shutil.copyfile(files[args.primary], sub / f"{args.student_id}_{args.tag}.csv")
    if args.primary != "none":
        save_predictions(out / f"{args.tag}_test_top10.json", qids, ids[tops[args.primary]].tolist())
    report["primary"] = args.primary
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{args.tag}_fuse.json").write_text(json.dumps(report, indent=2))
    print(f"{args.student_id}_{args.tag}.csv = {files[args.primary].name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--student_id", default="2021190616")
    p.add_argument("--scores", default="final_ce", help="rerank.py --name of the final cross-encoder")
    p.add_argument("--tag", default="final", help="output names: <student_id>_<tag>*.csv")
    p.add_argument("--rule", default="two_case", choices=["two_case", "aug"], help="how the train reviews are used")
    p.add_argument("--p", type=float, default=0.5, help="two_case: share of queries whose answer is a train item")
    p.add_argument("--zr_w", type=float, default=0.5, help="two_case: weight of the review-to-review BM25 z-score")
    p.add_argument("--zd_w", type=float, default=0.0, help="two_case: weight of the review bi-encoder z-score (needs --dense)")
    p.add_argument("--dense", nargs="*", default=[],
                   help="two_case: chunk-vector files of review bi-encoders (review_match.py --emb); several are averaged")
    p.add_argument("--time_w", type=float, default=0.5, help="two_case: weight of the timestamp likelihood ratio")
    p.add_argument("--time_model", default="single", choices=["single", "mix"], help="two_case: time density")
    p.add_argument("--help_w", type=float, default=0.0, help="two_case: weight of the helpful_vote likelihood ratio")
    p.add_argument("--len_w", type=float, default=0.0, help="two_case: review length likelihood ratio")
    p.add_argument("--ver_w", type=float, default=0.0, help="two_case: verified_purchase likelihood ratio")
    p.add_argument("--rate_w", type=float, default=0.0, help="two_case: rating likelihood ratio")
    p.add_argument("--cat_w", type=float, default=0.0, help="two_case: weight of the catalog-text time prior (other side)")
    p.add_argument("--gate", default="none", choices=["none", "const", "mass"],
                   help="two_case: per-query p from the label-free gate; prior = catalog share (const) or model mass (mass)")
    p.add_argument("--outside", type=int, default=0, help="two_case: train items outside the candidates added per query")
    p.add_argument("--rev_w", type=float, default=1.0, help="aug: weight of the review-augmented BM25 (test only)")
    p.add_argument("--hub", nargs="*", default=["2:0.5", "4:0.5"], help="tau:lam settings of the hubness reduction")
    p.add_argument("--primary", default="2:0.5", help="setting copied to <id>_<tag>.csv ('none' = no hubness)")
    a = p.parse_args()
    a.hub = [tuple(map(float, h.split(":"))) for h in a.hub]
    main(a)
