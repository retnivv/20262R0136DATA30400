"""Move a run of run_final.sh to another machine: pack what the remaining steps need into one zip, unpack it there.

  python src/pack_state.py pack --out state.zip --names ft_e5_c510 hybrid_e5 final_teacher_e5 ...   [--full]
  python src/pack_state.py unpack state.zip

(run_final.sh passes its own names: `bash run_final.sh data <id> pack` or `... pack_full`.)

pack, for every name:
  outputs/cands/<name>_*.npz      candidates (hybrid_*) and finished val / test scores (<ce>_*_scores.npz)
  outputs/pseudo/<name>.json      pseudo labels
  outputs/logs/<name>*            logs and result files
  outputs/submissions/*_<name>*.csv, outputs/<name>*_top10.json
--full adds what a step that is still running, or a later reuse of the models, needs (large: 0.4-2 GB per model):
  outputs/ckpt/<name>/            checkpoint folder, with resume.pt / in_progress of a stopped training
  outputs/cands/<name>_*_partial.npz   scores of a stopped scoring pass
Without --full a finished step is skipped on the other machine and a stopped one starts over there.

unpack: files that are already there are left alone (listed); modification times are restored from the
manifest inside the zip, because run_final.sh compares them (an output older than its input is redone).
"""
import argparse
import json
import os
import zipfile
from pathlib import Path

MANIFEST = "state_manifest.json"


def collect(names, full):
    out, files = Path("outputs"), []
    for n in names:
        files += [f for f in out.glob(f"cands/{n}_*.npz") if full or "_partial" not in f.name]
        files += [out / "pseudo" / f"{n}.json"]
        files += list(out.glob(f"logs/{n}*")) + list(out.glob(f"submissions/*_{n}*.csv")) + list(out.glob(f"{n}*_top10.json"))
        if full:
            files += [f for f in (out / "ckpt" / n).rglob("*") if f.suffix != ".tmp"]
    return sorted({f for f in files if f.is_file()})


def pack(args):
    files = collect(args.names, args.full)
    if not files:
        print("nothing to pack yet for these names (no zip written)")
        return
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # .npz / .pt do not compress; stored is fast
        z.writestr(MANIFEST, json.dumps({f.as_posix(): f.stat().st_mtime for f in files}, indent=1))
        for f in files:
            z.write(f, f.as_posix())
    os.replace(tmp, dst)
    mb = sum(f.stat().st_size for f in files) / 1e6
    print(f"packed {len(files)} files, {mb:.0f} MB -> {dst}" + ("" if args.full else "  (no checkpoints; --full adds them)"))
    for f in files:
        print(f"  {f.as_posix()}  ({f.stat().st_size / 1e6:.1f} MB)")


def unpack(args):
    with zipfile.ZipFile(args.zip) as z:
        mtimes = json.loads(z.read(MANIFEST))
        for name in z.namelist():
            if name == MANIFEST:
                continue
            dst = Path(name)
            if dst.is_absolute() or ".." in dst.parts or dst.parts[0] != "outputs":
                raise SystemExit(f"unexpected path in {args.zip}: {name}")
            if dst.exists():
                print(f"  kept (already here): {name}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            with z.open(name) as src, open(tmp, "wb") as f:
                while chunk := src.read(1 << 24):
                    f.write(chunk)
            os.replace(tmp, dst)
            os.utime(dst, (mtimes[name], mtimes[name]))
            print(f"  unpacked: {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--out", required=True)
    a.add_argument("--names", nargs="+", required=True)
    a.add_argument("--full", action="store_true")
    b = sub.add_parser("unpack")
    b.add_argument("zip")
    args = p.parse_args()
    pack(args) if args.cmd == "pack" else unpack(args)
