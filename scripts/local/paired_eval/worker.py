"""Runs once, inside the jail. Only a small JSON verdict goes to the parent."""

import json
import os
import resource
import sys

assert os.getuid() == os.getgid() == 65534 and os.getgroups() == [65534]
assert not os.access("/", os.W_OK) and not os.path.exists("/proc")
for limit, n in [
    (resource.RLIMIT_CPU, 90),
    (resource.RLIMIT_STACK, 128 << 20),
    (resource.RLIMIT_AS, 4 << 30),
    (resource.RLIMIT_FSIZE, 1024),
    (resource.RLIMIT_CORE, 0),
    (resource.RLIMIT_NPROC, 1),
    (resource.RLIMIT_NOFILE, 32),
]:
    resource.setrlimit(limit, (n, n))
sys.path.insert(0, "/")
from testing_util import run_test  # noqa: E402

payload = json.load(sys.stdin)
fd = os.dup(1)
os.dup2(2, 1)
try:
    results, info = run_test(
        {"input_output": json.dumps(payload["cases"])}, test=payload["code"], timeout=6
    )
except SystemExit:
    # The judge already handles normal stdin exits. An exit that escapes
    # run_test (e.g. at import time) never completed the test suite.
    results, info = [], {"error_code": "system_exit"}
ok = len(results) == len(payload["cases"]["inputs"]) and all(x > 0 for x in results)
verdict = dict(
    score=int(ok),
    checked=len(results),
    status="pass" if ok else str(info.get("error_code", "wrong")),
)
os.write(fd, json.dumps(verdict).encode())
