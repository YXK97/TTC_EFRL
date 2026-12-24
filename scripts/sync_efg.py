"""Pull remote training results on the main machine, once or periodically (Python 3.8+)."""
import argparse
import datetime
import fcntl
import json
import os
import pickletools
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


LOGS = Path(__file__).resolve().parents[1] / "logs"
PARTS = ("actor.pkl", "critic.pkl", "Vh.pkl")
HOST_GROUP = {"E": "EF", "F": "EF", "G": "G", "L": "EF", "M": "EF", "N": "G",
              "Q": "EF", "R": "EF"}


def remote(arm, hosts):
    machine = hosts[HOST_GROUP[arm]]
    host = machine["host"]
    root = machine["repo"].rstrip("/")
    # A relative rsync path starts at the SSH user's home, even with -s.
    if root.startswith("~/"):
        root = root[2:]
    if not host or host.startswith("-") or not root:
        raise ValueError("Invalid host or repo in logs/efg_hosts.json")
    return f"{host}:{root}/logs/exp_{arm}/"


def complete(path):
    """Check for a complete pickle stream without executing model code."""
    if not path.is_file():
        return False
    try:
        with path.open("rb") as stream:
            for op, _, _ in pickletools.genops(stream):
                if op.name == "STOP":
                    return not stream.read(1)
    except (ValueError, EOFError):
        return False
    return False


def publish(cache, target):
    # rsync replaces files in the private cache by rename. Never use --inplace
    # or --append here: the last published snapshot shares those inodes.
    target.mkdir(parents=True, exist_ok=True)
    added, waiting = 0, 0
    for src in sorted(cache.rglob("*")):
        rel = src.relative_to(cache)
        if any(p.startswith(".") for p in rel.parts) or src.is_symlink():
            continue
        dst = target / rel
        if "models" in rel.parts:
            if src.parent.name != "models" or not src.name.isdigit() or dst.exists():
                continue
            if not all(complete(src / name) for name in PARTS):
                waiting += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            # test.py can only discover a numeric directory after all three files are ready.
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                ready = Path(tmp) / src.name
                ready.mkdir()
                for name in PARTS:
                    os.link(src / name, ready / name)
                ready.rename(dst)
            added += 1
        elif src.is_file() and not (dst.exists() and dst.samefile(src)):
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                link = Path(tmp) / "new"
                os.link(src, link)
                link.replace(dst)
    return added, waiting


def pull(source, target, login=False):
    cache = target.parent / ".efg-cache" / target.name
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ssh = "ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
        if login:
            # OpenSSH handles prompts on the terminal and reuses a per-host socket.
            ssh += " -o ControlMaster=auto -o ControlPersist=15m -o ControlPath=~/.ssh/efg-%C"
        else:
            ssh += " -o BatchMode=yes"
        subprocess.run([
            "rsync", "-rts", "--timeout=120", "--partial-dir=.partial",
            "--exclude=latest-run", "--exclude=*.mp4", "--exclude=*.tmp",
            "-e", ssh,
            "--", source, str(cache) + "/",
        ], check=True)
        return publish(cache, target)


def main(defaults="EFG", allowed="EFGLMN", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("arms", nargs="*",
                        help=f"Remote arms: {' '.join(allowed)}. Default: {' '.join(defaults)}")
    parser.add_argument("--watch", type=int, metavar="SECONDS", help="Repeat after this delay")
    parser.add_argument("--login", action="store_true", help="Allow interactive SSH login and reuse connections")
    args = parser.parse_args()
    arms = args.arms or list(defaults)
    if not set(arms).issubset(allowed) or (args.watch is not None and args.watch < 1):
        parser.error(f"Expected letters from {' '.join(allowed)} and a positive --watch interval")
    if not shutil.which("rsync") or not shutil.which("ssh"):
        parser.error("Install rsync and SSH first")
    try:
        hosts = json.loads((LOGS / "efg_hosts.json").read_text())
        sources = {arm: remote(arm, hosts) for arm in arms}
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(f"Check logs/efg_hosts.json: {exc}")
    while True:
        failed = False
        for arm, src in sources.items():
            print(datetime.datetime.now().isoformat(timespec="seconds"), arm, src, flush=True)
            try:
                target = LOGS / ("exp_" + arm)
                added, waiting = pull(src, target, args.login)
                latest = max((int(p.name) for p in target.glob("*/defmarl/*/models/*")
                              if p.name.isdigit()), default=None)
                print(f"{arm}: latest={latest}, new={added}, pending={waiting}", flush=True)
                failed |= bool(waiting)
            except (subprocess.CalledProcessError, OSError) as exc:
                failed = True
                print(f"{arm}: {exc}", flush=True)
        if args.watch is None:
            return int(failed)
        time.sleep(args.watch)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
