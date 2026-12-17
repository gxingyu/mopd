"""LiveCodeBench evaluation, using a fresh isolated process for every candidate."""

import base64
import io
import json
import pickle
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(".cache/p2/LiveCodeBench").resolve()))
from lcb_runner.lm_styles import LMStyle
from lcb_runner.utils.extraction_utils import extract_code


class StringsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("unexpected object in private tests")


def cases_for(meta):
    private = meta["private_test_cases"]
    try:
        tests = json.loads(private)
    except json.JSONDecodeError:
        data = zlib.decompress(base64.b64decode(private))
        tests = json.loads(StringsOnly(io.BytesIO(data)).load())
    assert tests
    tests = json.loads(meta["public_test_cases"]) + tests
    fn = json.loads(meta["metadata"]).get("func_name")
    assert all(t["testtype"] == ("functional" if fn else "stdin") for t in tests)
    return dict(
        inputs=[t["input"] for t in tests],
        outputs=[t["output"] for t in tests],
        fn_name=fn,
    )


def run(root, cases, code):
    args = [
        "unshare",
        "--mount",
        "--net",
        "--pid",
        "--ipc",
        "--uts",
        "--fork",
        "--kill-child=KILL",
        "setpriv",
        "--no-new-privs",
        "--bounding-set=-all,+sys_chroot,+setuid,+setgid",
        "--inh-caps=-all",
        "--ambient-caps=-all",
        "chroot",
        "--userspec=65534:65534",
        "--groups=65534",
        root,
        "/usr/local/bin/python3.11",
        "-IB",
        "/worker.py",
    ]
    env = dict(
        PATH="/usr/bin:/usr/sbin",
        OPENBLAS_NUM_THREADS="1",
        LD_LIBRARY_PATH="/usr/local/lib",
    )
    payload = json.dumps(dict(cases=cases, code=code)).encode()
    with tempfile.TemporaryFile() as file:
        try:
            subprocess.run(
                args,
                input=payload,
                env=env,
                timeout=105,
                check=True,
                stdout=file,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as e:
            if e.returncode not in {-11, -9, -24}:
                raise
            return dict(score=0, checked=None, status=f"signal{-e.returncode}")
        except subprocess.TimeoutExpired:
            return dict(score=0, checked=None, status="timeout")
        file.seek(0)
        return json.loads(file.read(1024))


def controls(root):
    for fn, solution in [
        (None, "print(int(input())+1)"),
        ("plus", "class Solution:\n def plus(self, x): return x+1"),
    ]:
        for expected in (3, 4):
            res = run(
                root, dict(inputs=["2"], outputs=[str(expected)], fn_name=fn), solution
            )
            assert res["score"] == int(expected == 3), res


def score_code(codes, root):
    controls(root)

    def score(item):
        meta, row = item
        code = extract_code(row["completion"], LMStyle.CodeQwenInstruct)
        cases = cases_for(meta)
        row["tests"] = len(cases["inputs"])
        result = (
            run(root, cases, code)
            if code.strip()
            else dict(score=0, checked=0, status="no_code")
        )
        row.update(result)
        return row

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(score, codes))
    print(Counter(row["status"] for row in rows))
    return rows


if __name__ == "__main__":
    controls(sys.argv[1])
