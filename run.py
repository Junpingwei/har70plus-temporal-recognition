"""Run the entire HAR70+ study in a new directory or check the supplied results."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "development", "full"))
    parser.add_argument("--archive", type=Path, help="Path to the original HAR70+ ZIP. Download if absent.")
    parser.add_argument("--out", type=Path, help="New directory for development or full reproduction.")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 10))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Please run with assertions enabled.")
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update({k:"1" for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS")})
    env["MPLBACKEND"]="Agg"
    dest = SRC
    def run(*cmd):
        print("\n>>", *cmd, flush=True)
        subprocess.run([sys.executable, "-u", *map(str,cmd)], env=env, cwd=dest, check=True)
    if args.mode=="verify":
        if args.out or args.archive:
            parser.error("verify uses only the files next to run.py.")
        run("checks.py","final")
        run("check_diagnostics.py")
        run("checkpoint/check_transfer.py","--out","checkpoint/results")
        run("check_cnn.py")
        return
    dest=(args.out or Path("replay-"+args.mode)).resolve()
    if dest.exists():
        parser.error("Choose a new --out directory to preserve the supplied results and prior runs.")
    dest.mkdir(parents=True)
    (dest/"checkpoint").mkdir()
    for folder in (SRC,SRC/"checkpoint"):
        for p in folder.iterdir():
            if p.is_file() and p.suffix in (".py",".md",".txt",".json"):
                shutil.copy2(p,dest/p.relative_to(SRC))
    archive = args.archive.resolve() if args.archive else dest/"data"/"har70.zip"
    workers = str(args.workers)
    run("checkpoint/run.py","--archive",archive,"--out","checkpoint/results")
    run("data.py","--archive",archive)
    run("classic.py","development")
    run("checks.py","baseline")
    run("check_raw.py",archive,"--development")
    run("transfer_cnn.py",archive,workers)
    run("check_cnn.py")
    run("nets.py","tune",workers)
    run("nets.py","validation",workers)
    run("stages.py","validation","--workers",workers)
    run("checks.py","validation")
    run("plots.py",archive)
    if args.mode=="development":
        print("Completed development. Final participants were not scored.",dest)
        return
    run("stages.py","freeze")
    run("classic.py","refit")
    run("nets.py","refit",workers)
    run("stages.py","test","--workers",workers,"--archive",archive)
    run("analyze.py")
    run("paper_tables.py")
    run("decompose.py")
    run("check_raw.py",archive)
    run("checks.py","final")
    run("check_diagnostics.py")
    run("plots.py")
    print("Completed full reproduction.",dest)

if __name__=="__main__":
    main()
