"""TimeCore AI, package TC-1 (RQT-26-050263)."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha256(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def supervise(command, attempts=4):
    """Recover killed workers. Exit 75 denotes a transient resource/cooldown failure."""
    for i in range(attempts):
        code = subprocess.call(command)
        if code >= 0 and code != 75:
            return code
        if i + 1 < attempts:
            time.sleep(2**i if code == 75 or i else 0)
    return 128 - code if code < 0 else code


def run_cli(module, parser, worker):
    import fcntl

    parser.add_argument("--worker", action="store_true", help="internal supervised worker")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(supervise([sys.executable, "-m", module, "--worker", *sys.argv[1:]]))
    finally:
        os.close(fd)
