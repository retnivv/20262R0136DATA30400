# Synthetic buyer-style reviews for catalog items with GPT-4o mini.
#
# Course rules this script enforces:
#   * input is catalog metadata only (title, store, features, description). No review text, no
#     review-derived statistics, no query information is ever put in a prompt.
#   * every call (prompt, raw output, usage, time) is written to llm_logs/calls/ and counted in
#     llm_logs/call_count.json BEFORE the request is sent, so failed calls are counted too.
#   * a hard cap (default 1000 total calls) is checked before every call.
# Re-running never re-calls finished items: results are rebuilt from the logs, so the logs alone
# reproduce the synthetic reviews (graders do not need an API key).
#
# Usage:
#   python src/gpt_synth_reviews.py --data_dir data --items items.json --dry_run     # show prompt, no call
#   OPENAI_API_KEY=... python src/gpt_synth_reviews.py --data_dir data --items items.json --max_calls 60
#   python src/gpt_synth_reviews.py --data_dir data --items items.json --rebuild_only  # logs -> json
import argparse
import datetime as dt
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_json, SEED

MODEL = "gpt-4o-mini"
URL = "https://api.openai.com/v1/chat/completions"

SYSTEM = ("You write realistic customer reviews for products sold in an online store. "
          "You only know the product information the store shows.")

# v1: pilot 1 (short reviews). v2: longer reviews, no fixed positive/negative pattern.
INSTRUCTIONS = {}
INSTRUCTIONS["v1"] = """For each product below, write 3 short reviews that different buyers might post after using it.
Guidelines:
- First person, casual everyday wording, like ordinary shoppers (not marketing copy).
- Each review 15-60 words; make the three differ in length and focus.
- Mostly positive, but one review may be mixed or negative.
- Talk about what a buyer would notice: why or for whom they bought it, how they use it, fit/size, quality, durability, ease of use, value, or a comparison - whatever suits this kind of product.
- Use the words a buyer would use; do not copy the title or feature list. Mentioning the brand or product type naturally is fine.
- Do not invent specs that contradict the product information.
Return only JSON: {"items": [{"id": "<id>", "reviews": ["...", "...", "..."]}, ...]} with one entry per product, same ids.

Products:
"""
INSTRUCTIONS["v2"] = """For each product below, write 3 reviews that different buyers might post after using it.
Guidelines:
- First person, casual everyday wording, like ordinary shoppers (not marketing copy).
- Each review 30-80 words; make the three differ in length, focus and opinion.
- Opinions can be positive, mixed or negative in any order; do not follow a fixed pattern.
- Talk about what a buyer would notice: why or for whom they bought it, how they use it, fit/size, quality, durability, ease of use, value, or a comparison - whatever suits this kind of product.
- Use the words a buyer would use; do not copy the title or feature list. Mentioning the brand or product type naturally is fine.
- Do not invent specs that contradict the product information.
Return only JSON: {"items": [{"id": "<id>", "reviews": ["...", "...", "..."]}, ...]} with one entry per product, same ids.

Products:
"""


def clip(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def product_block(pid, it):
    lines = [f"[{pid}] title: {clip(it.get('title'), 300)}"]
    for f, n in (("store", 80), ("features", 600), ("description", 600)):
        if it.get(f):
            lines.append(f"  {f}: {clip(it[f], n)}")
    return "\n".join(lines)


def build_messages(items, version="v1"):
    # items: list of catalog dicts; short local ids keep the output small and easy to map back
    body = "\n".join(product_block(f"p{i + 1}", it) for i, it in enumerate(items))
    if version != "v1":  # v1 calls sometimes stopped early (10 of 60 items); state the count explicitly
        body = f"There are {len(items)} products (p1-p{len(items)}); return all {len(items)} entries.\n" + body
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTIONS[version] + body}]


def read_count(log_dir):
    p = log_dir / "call_count.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"total_calls": 0, "model": MODEL}


def write_count(log_dir, cnt):
    (log_dir / "call_count.json").write_text(json.dumps(cnt, indent=1), encoding="utf-8")


def parse_output(text, id_map):
    # -> {item_id: [review, ...]} for entries that parsed cleanly
    out = {}
    try:
        rows = json.loads(text).get("items", [])
    except (json.JSONDecodeError, AttributeError):
        rows = salvage(text)  # output cut at max_tokens: keep the entries that are complete
    for r in rows:
        iid = id_map.get(str(r.get("id")))
        revs = [x.strip() for x in r.get("reviews", []) if isinstance(x, str) and x.strip()]
        if iid and revs:
            out[iid] = revs
    return out


def salvage(text):
    dec, rows, i = json.JSONDecoder(), [], text.find('{"id"')
    while i >= 0:
        try:
            obj, end = dec.raw_decode(text, i)
            rows.append(obj)
            i = text.find('{"id"', end)
        except json.JSONDecodeError:
            i = text.find('{"id"', i + 1)
    return [r for r in rows if isinstance(r, dict)]


def rebuild(log_dir, version):
    done = {}
    for p in sorted((log_dir / "calls").glob("call_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("output") and rec.get("prompt_version", "v1") == version:
            done.update(parse_output(rec["output"], rec["id_map"]))
    return done


def call_api(messages, key, max_tokens):
    body = {"model": MODEL, "messages": messages, "temperature": 0.7, "seed": SEED,
            "max_tokens": max_tokens, "response_format": {"type": "json_object"}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return body, json.loads(r.read().decode())


def main(a):
    log_dir = Path(a.log_dir)
    (log_dir / "calls").mkdir(parents=True, exist_ok=True)
    catalog = {it["item_id"]: it for it in load_json(Path(a.data_dir) / "catalog.json")}
    want = [i for i in load_json(a.items) if i in catalog]
    done = rebuild(log_dir, a.prompt_version)
    todo = [i for i in want if i not in done]
    random.Random(SEED).shuffle(todo)  # mix items so one batch is not one query's candidate list
    batches = [todo[s:s + a.batch] for s in range(0, len(todo), a.batch)]
    print(f"items wanted {len(want)}, already done {len(want) - len(todo)}, batches to send {len(batches)}")

    if a.dry_run:
        msgs = build_messages([catalog[i] for i in batches[0]], a.prompt_version) if batches else []
        prev = Path(a.out).with_suffix(".dryrun.txt")
        prev.parent.mkdir(parents=True, exist_ok=True)
        prev.write_text("\n\n".join(f"### {m['role']}\n{m['content']}" for m in msgs), encoding="utf-8")
        print(f"dry run: first prompt written to {prev} ({sum(len(m['content']) for m in msgs)} chars)")
        return
    if not a.rebuild_only and batches:
        key = os.environ.get("OPENAI_API_KEY")
        if not key and sys.stdin.isatty():
            import getpass
            key = getpass.getpass("OpenAI API key (not echoed, not saved): ").strip()
        if not key:
            sys.exit("OPENAI_API_KEY is not set")
        if os.name == "nt":  # keep Windows from sleeping while this process runs (released when it exits)
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        sent, fails, stop, pass_no = 0, 0, False, 0
        while batches and not stop:
            pass_no += 1
            before = len(rebuild(log_dir, a.prompt_version))
            for b in batches:
                cnt = read_count(log_dir)
                if sent >= a.max_calls or cnt["total_calls"] >= a.total_cap:
                    print(f"stop: run budget {a.max_calls} or total cap {a.total_cap} reached")
                    stop = True
                    break
                n = cnt["total_calls"] + 1
                cnt["total_calls"] = n
                write_count(log_dir, cnt)  # count first, then send
                sent += 1
                msgs = build_messages([catalog[i] for i in b], a.prompt_version)
                rec = {"call": n, "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                       "purpose": a.purpose, "prompt_version": a.prompt_version, "id_map": {f"p{k + 1}": iid for k, iid in enumerate(b)},
                       "request": None, "output": None, "usage": None, "error": None}
                try:
                    rec["request"], resp = call_api(msgs, key, a.max_tokens)
                    rec["output"] = resp["choices"][0]["message"]["content"]
                    rec["finish_reason"] = resp["choices"][0].get("finish_reason")
                    rec["usage"] = resp.get("usage")
                    rec["response_model"] = resp.get("model")
                except (urllib.error.URLError, KeyError, TimeoutError) as e:
                    rec["request"] = rec["request"] or {"model": MODEL, "messages": msgs}
                    rec["error"] = repr(e)[:500]
                    rec["http_code"] = getattr(e, "code", None)
                    if isinstance(e, urllib.error.HTTPError):
                        rec["error_body"] = e.read().decode(errors="replace")[:1000]  # OpenAI error message, no key inside
                except KeyboardInterrupt:
                    # Ctrl+C while waiting: the request may already have been served, so log it as an attempt
                    rec["request"] = rec["request"] or {"model": MODEL, "messages": msgs}
                    rec["error"] = "interrupted by user (Ctrl+C) before the response arrived"
                    (log_dir / "calls" / f"call_{n:04d}.json").write_text(
                        json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
                    print(f"call {n}: interrupted, logged as an attempt")
                    raise
                (log_dir / "calls" / f"call_{n:04d}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False),
                                                                      encoding="utf-8")
                got = len(parse_output(rec["output"], rec["id_map"])) if rec["output"] else 0
                print(f"call {n}: {got}/{len(b)} items, finish={rec.get('finish_reason')}, "
                      f"usage={rec['usage'] and {k: rec['usage'][k] for k in ('prompt_tokens', 'completion_tokens')}}, "
                      f"error={rec['error']}", flush=True)
                if rec["error"]:
                    fails += 1
                    code = rec["http_code"]
                    no_credit = code == 429 and "insufficient_quota" in rec.get("error_body", "")
                    if code in (400, 401, 403, 404) or no_credit or fails >= 3:
                        # bad key / no credit / bad request: retrying only burns counted calls
                        print(f"stop: HTTP {code} (401 = wrong key, 429 insufficient_quota = no credit); "
                              f"{fails} failed call(s) in a row")
                        stop = True
                        break
                    time.sleep(20)
                else:
                    fails = 0
            done = rebuild(log_dir, a.prompt_version)
            todo = [i for i in want if i not in done]
            if stop or not todo or len(done) == before:  # stopped, finished, or a whole pass added nothing
                break
            # some calls stopped early (e.g. 10 of 60 items): refill the rest in smaller batches
            random.Random(SEED + pass_no).shuffle(todo)
            batches = [todo[s:s + a.refill_batch] for s in range(0, len(todo), a.refill_batch)]
            print(f"refill pass {pass_no + 1}: {len(todo)} items missing, {len(batches)} batches", flush=True)
        done = rebuild(log_dir, a.prompt_version)

    res = {i: done[i] for i in want if i in done}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(res)}/{len(want)} items to {a.out}; total calls so far {read_count(log_dir)['total_calls']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--items", required=True, help="json list of item_ids to cover")
    p.add_argument("--log_dir", default="llm_logs")
    p.add_argument("--out", default="outputs/synth/synth_reviews.json")
    p.add_argument("--purpose", default="synthetic reviews from catalog metadata")
    p.add_argument("--prompt_version", default="v1", choices=["v1", "v2"])
    p.add_argument("--batch", type=int, default=60, help="products per call")
    p.add_argument("--refill_batch", type=int, default=20, help="products per call when refilling missed items")
    p.add_argument("--max_calls", type=int, default=0, help="calls allowed in this run")
    p.add_argument("--total_cap", type=int, default=1000, help="hard cap on all calls ever made")
    p.add_argument("--max_tokens", type=int, default=16000)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--rebuild_only", action="store_true")
    main(p.parse_args())
