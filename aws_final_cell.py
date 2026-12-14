# Paste this whole file into ONE cell of a SageMaker notebook (kernel: conda_pytorch) and run it.
# It only sets the options below and calls run_final.sh, one step at a time; every setting of the run is in
# run_final.sh (the script the README describes), not here.
#
# Stopped notebook, used-up budget, closed tab: start the notebook again and run this cell again. Finished steps
# are skipped and a stopped step continues from its last saved state (run_final.sh, "Resuming").
# Another account: upload the newest state_*.zip that this cell made (it is downloaded by the browser after every
# step and also stays in SageMaker/) into SageMaker/ of the other notebook, then run this cell there.
#   state_<names>_after_<step>.zip   small (candidates, scores, pseudo labels, logs): finished steps are skipped,
#                                    a step that was running starts over
#   state_<names>_full.zip           also the checkpoints (made at the end; or by hand at any time, see below)
# By hand, in a terminal in SageMaker/20262R0136DATA30400, to move a training that is still running:
#   RETRIEVER=e5 CE_INIT=dapt PACK_OUT=../state_manual_full.zip bash run_final.sh data 2021190616 pack_full
RETRIEVER = "e5"                  # bi-encoder start: "e5" = intfloat/e5-base, "bert" = bert-base-uncased
CE_INIT = "dapt"                  # cross-encoder start: "dapt" = bert-base-uncased + 1 epoch on the provided text
                                  # (step dapt, ~40 min; skipped if state_dapt_bert.zip was uploaded), "bert" = as is
REVIEW_ENC = "e5"                 # review-to-review encoder of the best version (step rm): "e5" or "bert"
STEPS = ["dapt", "bi", "hyb", "teacher", "pseudo", "final", "rm", "fuse"]
CE_EPOCHS = 3
DEPTHS = "30 50 100"              # final cross-encoder: val picks the rerank depth, test is scored at that depth
TEACHER_DEPTHS = "30"             # teacher: its test scores only make the pseudo labels (rank 1 and 2)
STUDENT_ID = "2021190616"
AUTO_DOWNLOAD = True              # the browser downloads the state zip after every step (keep the tab open)
AUTO_STOP = True                  # stop this notebook at the end (files under SageMaker/ are kept)
FULL_ZIP_AT_END = True            # also zip the checkpoints at the end (~2 GB, for Google Drive / the README)
DL_MBPS = 5                       # assumed download speed (MB/s): how long to wait for the last downloads

import os, subprocess, sys, time
from getpass import getpass
from pathlib import Path

ROOT = Path("/home/ec2-user/SageMaker")
REPO = ROOT / "20262R0136DATA30400"
URL = "github.com/retnivv/20262R0136DATA30400.git"
os.environ["HF_HOME"] = str(ROOT / "hf")          # keep model downloads after a stop
os.environ["GIT_TERMINAL_PROMPT"] = "0"           # fail instead of hanging on a password prompt
os.environ["PYTHONUNBUFFERED"] = "1"


def sh(cmd, log=None, show=True, check=True):
    print(f"\n$ {cmd if show else '(command hidden)'}", flush=True)
    t0 = time.time()
    # own process group, so the stop button kills the whole job (shell + python)
    p = subprocess.Popen(cmd, shell=True, cwd=REPO if REPO.exists() else ROOT, start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = open(log, "a", buffering=1) if log else None
    try:
        for line in p.stdout:
            if f:
                f.write(line)
            if "it/s" not in line and "s/it" not in line:   # progress bars flood the cell
                print(line, end="", flush=True)
    except KeyboardInterrupt:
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
    if check and p.returncode != 0:
        raise RuntimeError(f"failed: {cmd if show else 'hidden command'}")
    return p.returncode


def download(path):
    from IPython.display import HTML, Javascript, display
    rel = path.relative_to(ROOT).as_posix()
    display(HTML(f'<a href="/files/{rel}" download>click here if the download did not start: {rel}</a>'))
    display(Javascript(f"""
        let base = '/';
        try {{ base = JSON.parse(document.getElementById('jupyter-config-data').textContent).baseUrl || '/'; }} catch (e) {{}}
        const a = document.createElement('a');
        a.href = base + 'files/{rel}';
        a.download = '{path.name}';
        document.body.appendChild(a); a.click(); a.remove();
    """))


# 1) GPU
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

# 2) code: clone once, pull afterwards (private repo -> token, never written to disk)
if not REPO.exists():
    try:
        sh(f"git clone https://{URL} {REPO}")
    except RuntimeError:
        token = getpass("private repo -> GitHub token (not saved): ")
        sh(f"git clone -q https://{token}@{URL} {REPO}", show=False)
        sh(f"git -C {REPO} remote set-url origin https://{URL}")   # drop the token from the config
else:
    dirty = subprocess.run("git status --porcelain --untracked-files=no", shell=True, cwd=REPO,
                           capture_output=True, text=True).stdout.strip()
    if dirty:   # edits on this server would block the pull: set them aside (`git stash pop` brings them back)
        print("local edits on this server:\n" + dirty)
        sh("git stash")
    try:
        sh("git pull --ff-only")
    except RuntimeError:
        token = getpass("GitHub token to update the code (Enter = keep the code already here): ")
        if token.strip():
            sh(f"git pull -q --ff-only https://{token.strip()}@{URL} main", show=False)
        else:
            print("skipped -> using the code already here")
sh("git log --oneline -1")
for f in ("src/pack_state.py", "src/dapt_pretrain.py"):
    if not (REPO / f).exists():
        raise SystemExit(f"{f} not found: the code here is older than this cell -> run again and paste the GitHub token")

# 3) data: the repo ships data/*.json.gz (read directly by src/utils.py)
DATA = REPO / "data"

# 4) packages (as in the earlier runs of this project)
sh(f"{sys.executable} -m pip install -q transformers sentence-transformers scikit-learn sentencepiece 'protobuf>=7.36.1'")
sh(f"{sys.executable} -c \"import torch, transformers, numpy; "
   f"print('torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__)\"")

# 5) state uploaded from another machine (files that are already here are kept)
for z in sorted(ROOT.glob("state*.zip"), key=lambda p: p.stat().st_mtime):
    sh(f"{sys.executable} src/pack_state.py unpack {z}")

# 6) the pipeline, one step per call; after every step the small state zip is written and downloaded
env = (f"PYTHON={sys.executable} RETRIEVER={RETRIEVER} CE_INIT={CE_INIT} CE_EPOCHS={CE_EPOCHS} REVIEW_ENC={REVIEW_ENC} "
       f"DEPTHS='{DEPTHS}' TEACHER_DEPTHS='{TEACHER_DEPTHS}'")
names = ("_e5" if RETRIEVER == "e5" else "") + ("_dapt" if CE_INIT == "dapt" else "")
(REPO / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
failed, last_zip = None, None
for step in STEPS:
    if sh(f"{env} bash run_final.sh {DATA} {STUDENT_ID} {step}", log=REPO / "outputs/logs/run_final_cell.log", check=False):
        failed = step
        print(f"!! step {step} failed -> the later steps are not started (run this cell again to continue)")
        break
    last_zip = ROOT / f"state{names}_after_{step}.zip"
    sh(f"{env} PACK_OUT={last_zip} bash run_final.sh {DATA} {STUDENT_ID} pack", check=False)
    if AUTO_DOWNLOAD and last_zip.exists():
        download(last_zip)

print("\n===== validation results =====")
for log in sorted((REPO / "outputs" / "logs").glob("*.log")):
    for line in open(log, errors="replace"):
        if line.startswith(("[val]", "[val-recall]", "pseudo labels", "chosen")) or "val R@10" in line:
            print(log.stem, "|", line.strip())

wait = 90
if FULL_ZIP_AT_END and not failed:
    full = ROOT / f"state{names}_full.zip"
    sh(f"{env} PACK_OUT={full} bash run_final.sh {DATA} {STUDENT_ID} pack_full", check=False)
    if AUTO_DOWNLOAD and full.exists():
        download(full)
        wait += full.stat().st_size / 1e6 / DL_MBPS
if AUTO_STOP:
    print(f"waiting {wait / 60:.0f} min so the downloads can finish before the stop (the zips stay in SageMaker/) ...", flush=True)
    time.sleep(wait)
    try:
        import json
        import boto3
        meta = json.load(open("/opt/ml/metadata/resource-metadata.json"))
        name, region = meta["ResourceName"], meta["ResourceArn"].split(":")[3]
        print(f"stopping notebook '{name}' ({region}) ... files under SageMaker/ are kept")
        boto3.client("sagemaker", region_name=region).stop_notebook_instance(NotebookInstanceName=name)
    except Exception as e:
        print(f"auto-stop didn't work ({type(e).__name__}: {e})")
        print("-> stop it yourself in the console (otherwise it stops after 60 idle minutes)")
