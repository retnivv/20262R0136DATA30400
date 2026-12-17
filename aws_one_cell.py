# Paste this whole file into ONE cell of a SageMaker notebook (kernel: conda_pytorch) and run.
# The data comes with the repo (data/*.json.gz); nothing to upload.
# At the end the results zip is downloaded by the browser and the notebook stops itself.
# Keep the browser tab open until then, and check "Stopped" in the console afterwards.

# 11-29: e5-base-v2 is not allowed (TA: training data undocumented); MS MARCO-trained models are
# on hold until the TA answers. Everything below starts from plain BERT.
MODEL = "bert-base-uncased"       # BookCorpus + English Wikipedia, MLM + NSP only (model card)
TAG = "bert"                      # goes into every output name: dense_bert_*, ft_bert_*, hybrid_bert, rerank_bert
# 12-11: cross-encoder pilots only (run_pilots.sh: one change at a time vs the same baseline, ~5 h),
# then a second zip with the checkpoints + candidate files needed later (another account, README link).
# 12-11 evening: bi-encoder that reads every review (chunks <= 510 tokens) on the full train set, new hybrid
# candidates, 2-epoch CE pilots on them (run_bi_c510.sh, ~4-5 h). Laptop comparison: experiments.md.
# 12-11 night: FINAL pipeline (run_final.sh, the submitted script): bi-encoder ft_bert_c510 -> hybrid_c510 top-100
# -> teacher CE (train only) = clean version (2021190616_clean.csv: no pseudo labels, no hubness)
# -> pseudo labels -> final CE (train + pseudo) -> fusion + hubness -> 2021190616_final.csv.
# Steps whose output is already on this disk are skipped (bi + hyb are there on the account of run 3; on a new
# account upload hybrid_c510_{train,val,test}.npz into SageMaker/ (next to the notebook) first, or the
# bi-encoder is retrained, ~1.5 h).
RUN_FINAL = False                 # (12-11 night run, done) ~10-16 h on one L4 (two cross-encoders, 3 epochs each)
# 12-12: test-time augmentation for the final submission (run_tta.sh, after run_final.sh on this disk): the CE
# scores val + test again with the reviews in a second order and the two are averaged; ~4.5 h per CE at depth 100
RUN_TTA = True
TTA_CES = "final_teacher"         # "final_teacher final_ce" = both (~9 h); tags teacher_tta / final_tta
TTA_K = 2                         # review orders averaged (pass 0 = run_final.sh's scores, so 1 extra pass)
FINAL_STEPS = "bi hyb teacher pseudo final fuse"
CE_EPOCHS = 3                     # both cross-encoders, fixed (same schedule for clean and final; pilots used 2)
DEPTHS = "30 50 100"              # val picks the rerank depth; test is scored at that depth only (30: ~1.3 h,
                                  # 50: ~2.2 h, 100: ~4.3 h per model). "30" fixes it (val: within noise)
HUB = "2:0.5 4:0.5"               # hubness settings written as separate files (tau:lam)
PRIMARY = "2:0.5"                 # copied to 2021190616_teacher.csv / _final.csv ("none" = no hubness reduction)
RUN_BI_C510 = False               # run 3 (done, results_1211_1335.zip): runs run_bi_c510.sh with the settings below
BI_SHUF = False                   # True: also shuffle the review order in bi-encoder training (RUN_FINAL too:
                                  # -> ft_bert_c510s / hybrid_c510s, retrained ~1.5 h)
C510_STAGES = "bi hyb ce"         # "bi hyb" = stop after the new candidates (CE pilots on the laptop instead)
CE_ARMS = "c510_b2 old_b2 c510_shuf2 c510_hn3f2"   # 2-epoch CE pilots, ~35 min each
RUN_PILOTS = False                # runs run_pilots.sh -> outputs/pilot/ (needs outputs/cands/hybrid_bert_*.npz)
# 12-11 run 1 (results_1211_0258.zip, ckpt_1211_0258.zip): 5 bert arms done; both DeBERTa arms failed at once
# (sentencepiece's model file needs protobuf runtime >= 7.36.1, the env had 6.33.6; now upgraded and the
# DeBERTa tokenizer is loaded once before the jobs) -> run 2 = DeBERTa only
PILOT_ARMS = "pilot_deb pilot_debL"   # "" = all 7 in priority order; or e.g. "pilot_b pilot_hn4"
DOWNLOAD_CKPT = RUN_FINAL         # also zip + download the checkpoints / candidates listed in CKPT_FILES (done in run 1)
CKPT_DL_MBPS = 5                  # assumed download speed (MB/s): sets how long to wait before the auto-stop
# 12-05: self-training run (results_1209_*.zip) -> done, off now
RUN_SELF_TRAIN = False            # runs run_self_train.sh (the submitted script) -> its settings are the ones used:
                                  # 3 rounds, 90% val precision, final rerank depth 30/50/100 picked on val (<= ~10.5 h)
# needs from the 11-29 run, still on this disk: outputs/ckpt/ft_bert_listwise_neg3_ep8 (round-0 bi-encoder)
# and outputs/ckpt/rerank_bert/model.pt (cross-encoder that scores every round)
RUN_DENSE = False                 # zero-shot dense baseline, mean + concat (~5 min each)
FT_EPOCHS = 8                     # upper limit; plain BERT starts with no retrieval skill, so more than e5's 4
PATIENCE = 2                      # early stopping: stop after 2 epochs without val R@10 gain, keep the best epoch
EVAL_EVERY_EPOCH = True           # val R@10 after each epoch (~2-3 min extra per epoch; forced on by PATIENCE)
FT_MAIN = False                   # listwise + 3 BM25 hard negatives (<= ~100 min) -> used by hybrid / rerank
RUN_HYBRID = False                # BM25 + the FT_MAIN model -> outputs/cands/hybrid_bert_*.npz (~5 min)
RUN_RERANK = False                # BERT cross-encoder over the hybrid top-30, 2 epochs (~2 h)
FT_ABLATIONS = []                 # ["pairwise", "pointwise", "inbatch"]: <= ~100 / 100 / 60 min
STUDENT_ID = "2021190616"
AUTO_DOWNLOAD = True              # let the browser download the zip at the end
AUTO_STOP = True                  # stop this notebook at the end (results stay in SageMaker/)
STOP_DELAY = 90                   # seconds between the download and the stop

import os, subprocess, sys, time, zipfile, glob
RUN_START = time.time()           # the results zip takes only files written after this
from getpass import getpass
from pathlib import Path

ROOT = Path("/home/ec2-user/SageMaker")
REPO = ROOT / "20262R0136DATA30400"
DATA = ROOT / "data"
URL = "github.com/retnivv/20262R0136DATA30400.git"
os.environ["HF_HOME"] = str(ROOT / "hf")          # keep model downloads after stop
os.environ["GIT_TERMINAL_PROMPT"] = "0"           # fail instead of hanging on a password prompt
os.environ["PYTHONUNBUFFERED"] = "1"              # child scripts print every line right away


def sh(cmd, log=None, show=True):
    print(f"\n$ {cmd if show else '(command hidden)'}", flush=True)
    t0 = time.time()
    # own process group, so the stop button can kill the whole job (shell + python), not only the shell
    p = subprocess.Popen(cmd, shell=True, cwd=REPO if REPO.exists() else ROOT, start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = open(log, "w", buffering=1) if log else None   # line-buffered: `tail` shows progress live
    try:
        for line in p.stdout:
            if f:
                f.write(line)
            # progress bars flood the cell; keep the useful lines only
            if "it/s" not in line and "s/it" not in line:
                print(line, end="", flush=True)
    except KeyboardInterrupt:
        # the stop button only interrupts this cell; kill the training process too
        import signal
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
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
    # files of the repo edited on this server (e.g. this cell saved into the repo folder) block the pull:
    # set them aside instead of losing them (`git stash list` / `git stash pop` brings them back)
    dirty = subprocess.run("git status --porcelain --untracked-files=no", shell=True, cwd=REPO,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("local edits on this server:\n" + dirty)
        sh("git stash")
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
# the repo ships the data as data/*.json.gz (read directly by src/utils.py); raw files in
# SageMaker/data/ are used instead if they are there
need = ["catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt"]
if any(not (DATA / n).exists() for n in need):
    DATA = REPO / "data"
missing = [n for n in need if not (DATA / n).exists() and not (DATA / f"{n}.gz").exists()]
if missing:
    raise SystemExit(f"data files missing in {DATA}: {missing}")
print("data:", DATA)

# 4) packages (wiped on every stop). torch already comes with conda_pytorch.
sh(f"{sys.executable} -m pip install -q transformers sentence-transformers scikit-learn sentencepiece 'protobuf>=7.36.1'")
sh(f"{sys.executable} -c \"import torch, transformers, sentence_transformers as st, numpy; "
   f"print('torch', torch.__version__, '| transformers', transformers.__version__, "
   f"'| sentence-transformers', st.__version__, '| numpy', numpy.__version__)\"")

# 5) experiments
os.makedirs(REPO / "outputs" / "logs", exist_ok=True)
py = f"{sys.executable} src"
common = f"--data_dir {DATA} --student_id {STUDENT_ID}"
jobs = []
if RUN_DENSE:
    for mode in ("mean", "concat"):
        name = f"dense_{TAG}_{mode}"
        jobs.append((name, f"{py}/dense.py {common} --model {MODEL} --name {name} --query_mode {mode}"))
ft = (f"{py}/finetune.py {common} --model {MODEL} --epochs {FT_EPOCHS} --neg_source bm25 --patience {PATIENCE}"
      + (" --eval_every_epoch" if EVAL_EVERY_EPOCH else ""))
main_name = f"ft_{TAG}_listwise_neg3_ep{FT_EPOCHS}"
if FT_MAIN:
    jobs.append((main_name, f"{ft} --loss listwise --n_neg 3 --name {main_name}"))
if RUN_HYBRID:
    jobs.append((f"hybrid_{TAG}", f"{py}/hybrid.py {common} --ckpt outputs/ckpt/{main_name} --name hybrid_{TAG}"))
if RUN_RERANK:
    jobs.append((f"rerank_{TAG}", f"{py}/rerank.py {common} --init {MODEL} --cands hybrid_{TAG} "
                                  f"--name rerank_{TAG} --epochs 2 --eval_every_epoch"))
for abl in FT_ABLATIONS:
    loss, n_neg = ("listwise", 0) if abl == "inbatch" else (abl, 3)
    name = f"ft_{TAG}_{loss}_neg{n_neg}_ep{FT_EPOCHS}"
    jobs.append((name, f"{ft} --loss {loss} --n_neg {n_neg} --name {name}"))
if RUN_PILOTS:
    jobs.append(("run_pilots", f"PYTHON={sys.executable} bash run_pilots.sh {DATA} {PILOT_ARMS}"))
if RUN_BI_C510:
    jobs.append(("run_bi_c510", f"PYTHON={sys.executable} BI_SHUF={int(BI_SHUF)} CE_ARMS='{CE_ARMS}' "
                                f"bash run_bi_c510.sh {DATA} '{C510_STAGES}'"))
if RUN_FINAL:
    # this cell is the 12-11 run from bert-base-uncased; run_final.sh's defaults are now the e5 + dapt run
    # (aws_final_cell.py), so the BERT path is named here
    jobs.append(("run_final", f"PYTHON={sys.executable} RETRIEVER=bert CE_INIT=bert TEACHER_DEPTHS='{DEPTHS}' "
                              f"BI_SHUF={int(BI_SHUF)} CE_EPOCHS={CE_EPOCHS} HUB='{HUB}' "
                              f"PRIMARY={PRIMARY} DEPTHS='{DEPTHS}' bash run_final.sh {DATA} {STUDENT_ID} '{FINAL_STEPS}'"))
if RUN_TTA:
    jobs.append(("run_tta", f"PYTHON={sys.executable} CES='{TTA_CES}' K={TTA_K} HUB='2:0.5 4:0.5' PRIMARY=2:0.5 "
                            f"bash run_tta.sh {DATA} {STUDENT_ID}"))
if RUN_SELF_TRAIN:
    # the same script graders run, so this run and the submitted code cannot drift apart
    jobs.append(("run_self_train", f"PYTHON={sys.executable} bash run_self_train.sh {DATA} {STUDENT_ID}"))

# stop here (not 2 hours later) if the code on this machine is too old or an input is missing
scripts = {t for _, cmd in jobs for t in cmd.split() if t.endswith((".py", ".sh"))}
old = [s for s in scripts if not (REPO / s).exists()]
if old:
    raise SystemExit(f"{old} not found -> rerun and paste the GitHub token so the code gets updated")
if "--pseudo" not in (REPO / "src/finetune.py").read_text():
    raise SystemExit("src/finetune.py is the old version -> rerun and paste the GitHub token")
if RUN_SELF_TRAIN:
    for need_ckpt in ("outputs/ckpt/ft_bert_listwise_neg3_ep8/config.json", "outputs/ckpt/rerank_bert/model.pt"):
        if not (REPO / need_ckpt).exists():
            # run_self_train.sh would train it first (~4-5 h); stop instead of spending that by surprise
            raise SystemExit(f"{need_ckpt} missing (made by the 11-29 run) -> self-training would retrain it first")
if RUN_HYBRID and not FT_MAIN and not (REPO / "outputs" / "ckpt" / main_name).exists():
    raise SystemExit(f"outputs/ckpt/{main_name} missing -> set FT_MAIN = True")
cands = [REPO / "outputs" / "cands" / f"hybrid_{TAG}_{s}.npz" for s in ("train", "val", "test")]
if RUN_RERANK and not RUN_HYBRID and not all(c.exists() for c in cands):
    raise SystemExit(f"hybrid_{TAG} candidates missing -> set RUN_HYBRID = True")
if RUN_PILOTS and (not PILOT_ARMS or "deb" in PILOT_ARMS):
    # DeBERTa-v3 ships only a sentencepiece model; building its fast tokenizer needs sentencepiece + protobuf,
    # and without them transformers ends in a misleading "tiktoken is required" error. Check before the jobs.
    sh(f"{sys.executable} -c \"from transformers import AutoTokenizer; "
       f"print(type(AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')).__name__)\"")
if RUN_BI_C510:
    if "RETRIEVER_KEYS" not in (REPO / "src/finetune.py").read_text():
        raise SystemExit("src/finetune.py is the old version (no retriever.json) -> rerun and paste the GitHub token")
    if "ce" in C510_STAGES and "old_" in CE_ARMS and not (REPO / "outputs/cands/hybrid_bert_val.npz").exists():
        raise SystemExit("outputs/cands/hybrid_bert_*.npz missing -> the old_b2 arm needs the current candidates")
if RUN_FINAL:
    # new account: candidate files uploaded next to this notebook (SageMaker/hybrid_c510_*.npz) are moved into place
    import shutil
    (REPO / "outputs/cands").mkdir(parents=True, exist_ok=True)
    for f in sorted(ROOT.glob("hybrid_c510*_*.npz")):
        if not (REPO / "outputs/cands" / f.name).exists():
            shutil.copy2(f, REPO / "outputs/cands" / f.name)
            print(f"copied uploaded {f.name} -> outputs/cands/")
    for f in ("src/pick_pseudo.py", "src/final_fuse.py", "src/two_case.py"):
        if not (REPO / f).exists():
            raise SystemExit(f"{f} not found -> rerun and paste the GitHub token so the code gets updated")
    if "train_done" not in (REPO / "src/rerank.py").read_text() or "ce_step" not in (REPO / "run_final.sh").read_text():
        raise SystemExit("src/rerank.py or run_final.sh is the old version -> rerun and paste the GitHub token")
    hyb = "hybrid_c510s" if BI_SHUF else "hybrid_c510"
    if not all((REPO / "outputs/cands" / f"{hyb}_{s}.npz").exists() for s in ("train", "val", "test")):
        print(f"!! outputs/cands/{hyb}_*.npz not on this disk -> the bi-encoder and the hybrid are trained first (~1.5 h)")
if RUN_PILOTS:
    for s in ("train", "val"):
        if not (REPO / "outputs" / "cands" / f"hybrid_bert_{s}.npz").exists():
            raise SystemExit(f"outputs/cands/hybrid_bert_{s}.npz missing -> pilots need the hybrid candidates")
    if "--clean_text" not in (REPO / "src/rerank.py").read_text():
        raise SystemExit("src/rerank.py is the old version -> rerun and paste the GitHub token")
if RUN_TTA:
    for ce in TTA_CES.split():
        for f in (f"outputs/ckpt/{ce}/model.pt", f"outputs/cands/{ce}_val_scores.npz", f"outputs/cands/{ce}_test_scores.npz"):
            if not (REPO / f).exists():
                raise SystemExit(f"{f} missing -> run_tta.sh needs the finished run_final.sh outputs on this disk")
print("jobs:", ", ".join(n for n, _ in jobs))

for name, cmd in jobs:
    try:
        sh(cmd, log=REPO / "outputs" / "logs" / f"{name}.log")
    except RuntimeError as e:
        print(f"!! {name} failed, moving on: {e}")

# 6) summary + zips
print("\n===== validation results =====")
for flag, summary in ((RUN_PILOTS, REPO / "outputs" / "pilot" / "summary.txt"),
                      (RUN_BI_C510, REPO / "outputs" / "ep2" / "summary.txt"),
                      (RUN_BI_C510, REPO / "outputs" / "logs" / "cands_compare_c510.txt"),
                      (RUN_FINAL, REPO / "outputs" / "logs" / "clean_fuse.log"),
                      (RUN_FINAL, REPO / "outputs" / "logs" / "final_fuse.log"),
                      (RUN_TTA, REPO / "outputs" / "logs" / "teacher_tta_fuse.log"),
                      (RUN_TTA, REPO / "outputs" / "logs" / "final_tta_fuse.log")):
    if flag and summary.exists() and summary.stat().st_mtime >= RUN_START:
        print(summary.read_text())
for log in sorted(glob.glob(str(REPO / "outputs" / "logs" / "*.log"))):
    if os.path.getmtime(log) < RUN_START:
        continue
    for line in open(log):
        if ("[val]" in line or "[val-recall]" in line or "[self-train]" in line
                or line.startswith("pseudo labels")):
            print(Path(log).stem, "|", line.strip())

# results of THIS run only: files under outputs/ written after the cell started, without model weights
# and without the hybrid candidates copied into outputs/pilot/ or outputs/ep2/ (copies of outputs/cands/)
stamp = time.strftime('%m%d_%H%M')
zip_path = ROOT / f"results_{stamp}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((REPO / "outputs").rglob("*")):
        rel = f.relative_to(REPO)
        if (f.is_file() and f.stat().st_mtime >= RUN_START and "ckpt" not in rel.parts
                and f.suffix not in (".pt", ".bin", ".safetensors")
                and not (rel.parts[-2] == "cands" and rel.parts[:2] != ("outputs", "cands")
                         and f.name.startswith("hybrid_"))):
            z.write(f, rel)
    if RUN_PILOTS:
        z.write(REPO / "run_pilots.sh", "run_pilots.sh")   # the exact settings of this run
    if RUN_FINAL:
        z.write(REPO / "run_final.sh", "run_final.sh")
    if RUN_TTA:
        z.write(REPO / "run_tta.sh", "run_tta.sh")
    if RUN_BI_C510:
        z.write(REPO / "run_bi_c510.sh", "run_bi_c510.sh")
        ret = REPO / "outputs/ckpt/ft_bert_c510/retriever.json"
        if ret.exists():
            z.write(ret, ret.relative_to(REPO))
print(f"\nsaved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

# checkpoints + candidates for later (final run on another account, Google Drive link in the README).
# Stored without compression: weights do not shrink and deflate would take minutes.
CKPT_FILES = ["outputs/ckpt/ft_bert_listwise_neg3_ep8",    # round-0 bi-encoder (hybrid retrieval)
              "outputs/ckpt/rerank_bert",                  # cross-encoder of the 11-29 run
              "outputs/ckpt/st_final",                     # self-training final cross-encoder (Kaggle 0.73270)
              "outputs/cands/hybrid_bert_train.npz", "outputs/cands/hybrid_bert_val.npz",
              "outputs/cands/hybrid_bert_test.npz",
              "outputs/cands/st_final_val_scores.npz", "outputs/cands/st_final_test_scores.npz",
              "outputs/pseudo",
              "outputs/ckpt/ft_bert_c510",                 # 12-11 bi-encoder, review chunks <= 510 (if trained)
              "outputs/cands/hybrid_c510_train.npz", "outputs/cands/hybrid_c510_val.npz",
              "outputs/cands/hybrid_c510_test.npz"]
if RUN_FINAL:   # what the README's quick reproduction needs (Google Drive), not the older runs
    CKPT_FILES = ["outputs/ckpt/ft_bert_c510", "outputs/ckpt/final_teacher", "outputs/ckpt/final_ce",
                  "outputs/cands/hybrid_c510_train.npz", "outputs/cands/hybrid_c510_val.npz",
                  "outputs/cands/hybrid_c510_test.npz", "outputs/pseudo/final_teacher.json"]
    # (the *_scores.npz files are in the results zip; left out here so that run_final.sh re-scores from the weights)
ckpt_zip = None
if DOWNLOAD_CKPT:
    print("checkpoints on this disk:")
    for d in sorted((REPO / "outputs" / "ckpt").glob("*")):
        mb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e6
        print(f"  {d.name:40s} {mb:8.0f} MB{'  (zipped)' if f'outputs/ckpt/{d.name}' in CKPT_FILES else ''}")
    ckpt_zip = ROOT / f"ckpt_{stamp}.zip"
    with zipfile.ZipFile(ckpt_zip, "w", zipfile.ZIP_STORED) as z:
        for item in CKPT_FILES:
            src = REPO / item
            if not src.exists():
                print(f"!! not on this disk, skipped: {item}")
                continue
            for f in ([src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())):
                z.write(f, f.relative_to(REPO))
    print(f"saved {ckpt_zip} ({ckpt_zip.stat().st_size / 1e6:.1f} MB)")

# 7) download: the browser fetches /files/<zip> from this Jupyter server.
# Works only while this tab is open; the link below is the manual fallback.
if AUTO_DOWNLOAD:
    from IPython.display import HTML, Javascript, display
    wait = STOP_DELAY
    for zp in [zip_path] + ([ckpt_zip] if ckpt_zip else []):
        rel = zp.relative_to(ROOT).as_posix()
        display(HTML(f'<a href="/files/{rel}" download>click here if the download did not start: {rel}</a>'))
        display(Javascript(f"""
            let base = '/';
            try {{ base = JSON.parse(document.getElementById('jupyter-config-data').textContent).baseUrl || '/'; }} catch (e) {{}}
            const a = document.createElement('a');
            a.href = base + 'files/{rel}';
            a.download = '{zp.name}';
            document.body.appendChild(a); a.click(); a.remove();
        """))
        wait += zp.stat().st_size / 1e6 / CKPT_DL_MBPS
    # the browser may ask once to "allow multiple downloads": allow it
    if AUTO_STOP:
        print(f"waiting {wait / 60:.0f} min so the downloads can finish before the stop "
              f"(assumes {CKPT_DL_MBPS} MB/s; the zips stay in SageMaker/ either way) ...", flush=True)
        time.sleep(wait)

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
