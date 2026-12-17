"""Audit all B48 checkpoints and summarize each independent evaluation as it completes."""
import argparse
import json
from audit import BASE, audit
from prepare import SETS, OUT

EVAL_UPDATES = (64, 128, 160)


def prepare(tag):
    r = int(tag[1])
    report = audit(tag)
    assert report["updates"] == 160 and sum(report["loss_tokens"].values()) > 0
    (BASE / tag / "audit.json").write_text(json.dumps(report, indent=2))
    for u in EVAL_UPDATES:
        name = f"{tag}_u{u}"
        folder = BASE / name
        folder.mkdir(exist_ok=True)
        meta = dict(tag=name, updates=u, rollouts=u // r, mask_truncated=True)
        (folder / "audit.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(report, indent=2))


def summarize(tag, u):
    from summary import read_rows, metrics
    from stage2_summary import paired

    name = f"{tag}_u{u}"
    ev = BASE / name / "evaluation"
    assert int((ev / "status").read_text()) == 0
    roots = {"student": OUT / "stage1/student", "r1": BASE / "r1/evaluation/student", name: ev / "student"}
    frames = {key: {s: read_rows(path / s, *sizes) for s, sizes in SETS.items()} for key, path in roots.items()}
    stats = paired(frames, list(roots))[name]
    starts = list(ev.glob("*.start"))
    assert len(starts) == 4 and all(int(f.with_suffix(".status").read_text()) == 0 for f in starts)
    seconds = sum(int(f.with_suffix(".end").read_text()) - int(f.read_text()) for f in starts)
    result = dict(tag=name, updates=u, scores_vs_historical_r1=stats, generation_gpu_h=seconds / 3600,
                  datasets={s: metrics(f) for s, f in frames[name].items()})
    (ev / "summary.json").write_text(json.dumps(result, indent=2))
    curve = []
    for step in EVAL_UPDATES:
        src = BASE / f"{tag}_u{step}/evaluation/summary.json"
        if src.exists():
            scores = json.loads(src.read_text())["scores_vs_historical_r1"]
            curve.append(dict(updates=step, **{k: scores[k]["score"] for k in ("aime","livecodebench_v6","if","macro")}))
    report = dict(curve=curve, best_observed=max(curve, key=lambda x: x["macro"]))
    (BASE / tag / "curve.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=("r1_b48", "r2_b48"))
    parser.add_argument("--summarize", type=int, choices=EVAL_UPDATES)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.tag, args.summarize)
    else:
        prepare(args.tag)
