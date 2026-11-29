# Paste this whole file into ONE cell of a SageMaker notebook (kernel: conda_pytorch) and run.
# Before running: put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt
# into /home/ec2-user/SageMaker/data/ (drag & drop in the JupyterLab file browser).
# At the end the results zip is downloaded by the browser and the notebook stops itself.
# Keep the browser tab open until then, and check "Stopped" in the console afterwards.

RUN_DENSE = False                 # e5 zero-shot, mean + concat (done 11-27)
FT_LOSSES = []                    # listwise / pairwise / pointwise, 4 epochs: done 11-27
FT_INBATCH_ONLY = False           # ablation: listwise without hard negatives (done 11-27)
FT_EPOCHS = 4                     # 2-epoch runs (11-27) keep their own files; these get an _ep4 suffix
EVAL_EVERY_EPOCH = True           # val R@10 after each epoch (~2-3 min extra per epoch)
RUN_HYBRID = False                # BM25 + fine-tuned e5 -> outputs/cands/ (done 11-28, files kept on disk)
HYBRID_CKPT = "outputs/ckpt/ft_listwise_neg3_ep4"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"   # reranker trained on MS MARCO only (model card)
RERANK_RUNS = [                   # (name, extra args) for src/rerank.py over the hybrid top-30
    ("rerank_minilm_zs", f"--init {CE_MODEL} --zero_shot"),                              # as downloaded
    ("rerank_minilm_ft", f"--init {CE_MODEL} --epochs 2 --eval_every_epoch --qbs 8"),     # + our train set
]   # e5 + new [CLS] head (rerank_ce, 11-28) did not learn; not rerun
STUDENT_ID = "2021190616"
AUTO_DOWNLOAD = True              # let the browser download the zip at the end
AUTO_STOP = True                  # stop this notebook at the end (results stay in SageMaker/)
STOP_DELAY = 90                   # seconds between the download and the stop

import os, subprocess, sys, time, zipfile, glob
from getpass import getpass
from pathlib import Path

ROOT = Path("/home/ec2-user/SageMaker")
REPO = ROOT / "20262R0136DATA30400"
DATA = ROOT / "data"
URL = "github.com/retnivv/20262R0136DATA30400.git"
os.environ["HF_HOME"] = str(ROOT / "hf")          # keep model downloads after stop
os.environ["GIT_TERMINAL_PROMPT"] = "0"           # fail instead of hanging on a password prompt


def sh(cmd, log=None, show=True):
    print(f"\n$ {cmd if show else '(command hidden)'}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=REPO if REPO.exists() else ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = open(log, "w") if log else None
    try:
        for line in p.stdout:
            if f:
                f.write(line)
            # progress bars flood the cell; keep the useful lines only
            if "it/s" not in line and "s/it" not in line:
                print(line, end="", flush=True)
    except KeyboardInterrupt:
        # the stop button only interrupts this cell; kill the training process too
        p.kill()
        raise
    p.wait()
    if f:
        f.close()
    print(f"[{(time.time() - t0) / 60:.1f} min, exit {p.returncode}]", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"failed: {cmd if show else 'hidden command'}")


# 1) GPU
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

# 2) code: clone once, pull afterwards (private repo -> token, never written to disk)
if not REPO.exists():
    try:
        sh(f"git clone https://{URL} {REPO}")
    except RuntimeError:
        token = getpass("private repo -> GitHub token (not saved): ")
        sh(f"git clone -q https://{token}@{URL} {REPO}", show=False)
        sh(f"git -C {REPO} remote set-url origin https://{URL}")   # drop token from config
else:
    try:
        sh("git pull --ff-only")
    except RuntimeError:
        token = getpass("GitHub token to update the code (Enter = keep the code already here): ")
        if token.strip():
            try:
                sh(f"git pull -q --ff-only https://{token.strip()}@{URL} main", show=False)
            except RuntimeError:
                print("pull with token failed -> using the code already here")
        else:
            print("skipped -> using the code already here")
sh("git log --oneline -1")

# 3) data
need = ["catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt"]
missing = [n for n in need if not (DATA / n).exists()]
if missing:
    raise SystemExit(f"put these files in {DATA} first: {missing}")

# 4) packages (wiped on every stop). torch already comes with conda_pytorch.
sh(f"{sys.executable} -m pip install -q transformers sentence-transformers scikit-learn")
sh(f"{sys.executable} -c \"import torch, transformers, sentence_transformers as st, numpy; "
   f"print('torch', torch.__version__, '| transformers', transformers.__version__, "
   f"'| sentence-transformers', st.__version__, '| numpy', numpy.__version__)\"")

# 5) experiments
os.makedirs(REPO / "outputs" / "logs", exist_ok=True)
py = f"{sys.executable} src"
common = f"--data_dir {DATA} --student_id {STUDENT_ID}"
jobs = []
if RUN_DENSE:
    jobs += [("dense_e5_mean", f"{py}/dense.py {common} --name dense_e5_mean --query_mode mean"),
             ("dense_e5_concat", f"{py}/dense.py {common} --name dense_e5_concat --query_mode concat")]
ft = f"{py}/finetune.py {common} --epochs {FT_EPOCHS}" + (" --eval_every_epoch" if EVAL_EVERY_EPOCH else "")
runs = [(loss, 3) for loss in FT_LOSSES] + ([("listwise", 0)] if FT_INBATCH_ONLY else [])
for loss, n_neg in runs:
    name = f"ft_{loss}_neg{n_neg}" + ("" if FT_EPOCHS == 2 else f"_ep{FT_EPOCHS}")
    jobs.append((name, f"{ft} --loss {loss} --n_neg {n_neg} --name {name}"))
if RUN_HYBRID:
    jobs.append(("hybrid", f"{py}/hybrid.py {common} --ckpt {HYBRID_CKPT}"))
for name, extra in RERANK_RUNS:
    jobs.append((name, f"{py}/rerank.py {common} --name {name} {extra}"))

# stop here (not 2 hours later) if the code on this machine is too old for these jobs
scripts = {cmd.split()[1] for _, cmd in jobs}
old = [s for s in scripts if not (REPO / s).exists()]
if old:
    raise SystemExit(f"{old} not found -> rerun and paste the GitHub token so the code gets updated")
if RERANK_RUNS and "--zero_shot" not in (REPO / "src/rerank.py").read_text():
    raise SystemExit("src/rerank.py is the old version -> rerun and paste the GitHub token")
cands = [REPO / "outputs" / "cands" / f"hybrid_{s}.npz" for s in ("train", "val", "test")]
if RERANK_RUNS and not RUN_HYBRID and not all(c.exists() for c in cands):
    raise SystemExit("hybrid candidates missing -> set RUN_HYBRID = True")

for name, cmd in jobs:
    try:
        sh(cmd, log=REPO / "outputs" / "logs" / f"{name}.log")
    except RuntimeError as e:
        print(f"!! {name} failed, moving on: {e}")

# 6) summary + zip (all runs so far; checkpoints are too big, left out)
print("\n===== validation results =====")
for log in sorted(glob.glob(str(REPO / "outputs" / "logs" / "*.log"))):
    for line in open(log):
        if "[val]" in line:
            print(Path(log).stem, "|", line.strip())

zip_path = ROOT / f"results_{time.strftime('%m%d_%H%M')}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for pattern in ["outputs/submissions/*.csv", "outputs/*_top10.json", "outputs/logs/*",
                    "outputs/cands/*.npz"]:
        for f in glob.glob(str(REPO / pattern)):
            z.write(f, Path(f).relative_to(REPO))
print(f"\nsaved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

# 7) download: the browser fetches /files/<zip> from this Jupyter server.
# Works only while this tab is open; the link below is the manual fallback.
if AUTO_DOWNLOAD:
    from IPython.display import HTML, Javascript, display
    rel = zip_path.relative_to(ROOT).as_posix()
    display(HTML(f'<a href="/files/{rel}" download>click here if the download did not start: {rel}</a>'))
    display(Javascript(f"""
        let base = '/';
        try {{ base = JSON.parse(document.getElementById('jupyter-config-data').textContent).baseUrl || '/'; }} catch (e) {{}}
        const a = document.createElement('a');
        a.href = base + 'files/{rel}';
        a.download = '{zip_path.name}';
        document.body.appendChild(a); a.click(); a.remove();
    """))
    if AUTO_STOP:
        print(f"waiting {STOP_DELAY}s so the download can finish before the stop ...", flush=True)
        time.sleep(STOP_DELAY)

# 8) stop the instance so it doesn't bill while nobody is looking.
# If this fails, the 60-min idle auto-stop is the fallback.
if AUTO_STOP:
    try:
        import json
        import boto3
        meta = json.load(open("/opt/ml/metadata/resource-metadata.json"))
        name = meta["ResourceName"]
        region = meta["ResourceArn"].split(":")[3]
        print(f"stopping notebook '{name}' ({region}) ... files under SageMaker/ are kept")
        boto3.client("sagemaker", region_name=region).stop_notebook_instance(NotebookInstanceName=name)
    except Exception as e:
        print(f"auto-stop didn't work ({type(e).__name__}: {e})")
        print("-> stop it yourself in the console (otherwise it stops after 60 idle minutes)")
