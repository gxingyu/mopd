"""Build and verify clean copies, compatible model views, and sampled-token alignment."""

import argparse
import hashlib
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from download import DIR, MODELS, ROOT

SOURCE = ROOT / "datasets/Open-MOPD-Data"
CLEAN = ROOT / "datasets/qwen3_clean"
OUT = ROOT / "logs/qwen3"
ROLES = ("student", "math", "code", "if")
RAW = {role: DIR / repo.split("/")[1] for role, repo in zip(ROLES, MODELS, strict=True)}
VIEW = ROOT / ".cache/qwen3"
STOPS = [151645, 151643]
PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# Source relative to eval/, number of questions and responses per question.
SETS = {
    "math/aime24": (30, 8),
    "math/aime25": (30, 8),
    "code/livecodebench_v6": (175, 4),
    "code/livecodebench_v5": (167, 4),
    "if/ifeval_aligned": (541, 1),
    "if/ifbench_test_aligned": (300, 1),
}
SYSTEM = {
    "math": "2e0ca0a9a257065b78c44baedc188fb7556ea244947a01cb5f27659142e14ee3",
    "code": "ba5716579a931de35a6b1249f5c8d70d7ee76357d5c5ee162ed1fede69be1ccf",
    "if": "ac0a0613257af4dd02b520bf90632459aff8f79c11415f1d94057c75345c783d",
}


def clean(prompt, domain):
    if [x["role"] for x in prompt] != ["system", "user"]:
        raise ValueError("Unexpected message sequence")
    if hashlib.sha256(prompt[0]["content"].encode()).hexdigest() != SYSTEM[domain]:
        raise ValueError("Unknown system prompt")
    if re.search(
        r"/(?:no_)?think|/system_override|</?think>", prompt[1]["content"], re.I
    ):
        raise ValueError("Inspect user text before altering it")
    return prompt[1:]


def datasets():
    yield "rl_prompt_mix/train.parquet", 86931, None
    for source, (n, _) in SETS.items():
        yield f"eval/{source}.parquet", n, source.split("/")[0]


def prepare_data():
    for name, n, domain in datasets():
        src, dest = SOURCE / name, CLEAN / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        original = pq.ParquetFile(src)
        assert original.metadata.num_rows == n
        tmp = dest.with_suffix(".tmp")
        field = original.schema_arrow.field("prompt")
        with pq.ParquetWriter(tmp, original.schema_arrow, compression="zstd") as writer:
            for batch in original.iter_batches(
                batch_size=1024 if domain != "code" else 8
            ):
                domains = (
                    [domain] * len(batch) if domain else batch["domain"].to_pylist()
                )
                prompts = [
                    clean(p, d)
                    for p, d in zip(batch["prompt"].to_pylist(), domains, strict=True)
                ]
                table = pa.Table.from_batches([batch])
                writer.write_table(
                    table.set_column(
                        table.schema.get_field_index("prompt"),
                        field,
                        pa.array(prompts, type=field.type),
                    )
                )
        verify_data(original, tmp, domain)
        tmp.replace(dest)
        print(name, n, "verified", flush=True)


def verify_data(original, path, domain):
    new = pq.ParquetFile(path)
    assert new.schema_arrow.equals(original.schema_arrow)
    size = 8 if domain == "code" else 1024
    for a, b in zip(original.iter_batches(size), new.iter_batches(size), strict=True):
        for k in a.schema.names:
            if k != "prompt":
                assert a[k].equals(b[k]), k
        domains = [domain] * len(a) if domain else a["domain"].to_pylist()
        for before, after, d in zip(
            a["prompt"].to_pylist(), b["prompt"].to_pylist(), domains, strict=True
        ):
            assert clean(before, d) == after


def render(tok, prompt):
    text = tok.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not text.endswith(PREFIX):
        raise ValueError("Non-thinking prefix missing")
    return text


def read(path):
    return json.loads(path.read_text())


def compatibility_view(role):
    # Specialist exports use Transformers 5 keys. 4.57 otherwise silently falls
    # back to RoPE theta 10000, and expects a dict under extra_special_tokens.
    raw, view = RAW[role], VIEW / role
    view.mkdir(parents=True, exist_ok=True)
    config = read(raw / "config.json")
    rope = config.pop("rope_parameters")
    assert rope == {"rope_type": "default", "rope_theta": 1000000}
    config["rope_theta"] = rope["rope_theta"]
    tc = read(raw / "tokenizer_config.json")
    tc["additional_special_tokens"] = tc.pop("extra_special_tokens")
    for name, obj in [("config.json", config), ("tokenizer_config.json", tc)]:
        (view / name).write_text(json.dumps(obj, indent=2) + "\n")
    index = read(raw / "model.safetensors.index.json")
    for name in [
        "tokenizer.json",
        "generation_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
        *set(index["weight_map"].values()),
    ]:
        target = view / name
        if not target.is_symlink():
            target.symlink_to(raw / name)
        assert target.resolve() == raw / name
    return view


def model_path(role):
    return RAW[role] if role == "student" else VIEW / role


def audit():
    from transformers import AutoConfig, AutoTokenizer

    tokenizers = {}
    for role, raw in RAW.items():
        if role != "student":
            for src in ("training/training_config.json", "evaluation/protocol.json"):
                assert read(raw / src)["enable_thinking"] is False
            assert "thinking disabled" in (raw / "README.md").read_text()
            compatibility_view(role)
        path = model_path(role)
        cfg = AutoConfig.from_pretrained(path)
        tok = AutoTokenizer.from_pretrained(path)
        assert cfg.vocab_size == 151936 and cfg.rope_theta == 1000000
        assert (
            cfg.eos_token_id == tok.eos_token_id == STOPS[0]
            and tok.pad_token_id == STOPS[1]
        )
        assert read(path / "generation_config.json")["eos_token_id"] == STOPS
        tokenizers[role] = tok
        base = tokenizers["student"]
        assert (
            tok.get_vocab() == base.get_vocab()
            and tok.all_special_ids == base.all_special_ids
        )
        assert (
            tok.chat_template.removeprefix(
                "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}"
            )
            == base.chat_template
        )
        print(
            role,
            path,
            cfg.vocab_size,
            len(tok),
            STOPS,
            cfg.rope_theta,
            "template identical",
            tok.chat_template == base.chat_template,
            flush=True,
        )

    examples = {}
    for name, n, domain in datasets():
        table = pq.read_table(
            CLEAN / name, columns=["prompt"] if domain else ["prompt", "domain"]
        )
        assert len(table) == n
        prompts = table["prompt"].to_pylist()
        domains = [domain] * n if domain else table["domain"].to_pylist()
        lengths = []
        for i in range(0, n, 512):
            texts = [render(base, p) for p in prompts[i : i + 512]]
            ids = base(texts, add_special_tokens=False)["input_ids"]
            # Teacher tokenizer files and templates are identical to each other.
            other = tokenizers["math"]
            assert texts == [render(other, p) for p in prompts[i : i + 512]]
            assert ids == other(texts, add_special_tokens=False)["input_ids"]
            lengths.extend(map(len, ids))
            for j, text in enumerate(texts):
                examples.setdefault(domains[i + j], text)
        print(
            name,
            n,
            "max",
            max(lengths),
            "over 1024",
            sum(x > 1024 for x in lengths),
            flush=True,
        )
        if domain:
            assert max(lengths) + 16384 <= 32768
    for role in ROLES[2:]:
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            assert (RAW[role] / name).read_bytes() == (RAW["math"] / name).read_bytes()
    (OUT / "examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2)
    )
    for domain, text in examples.items():
        print(domain, repr(text[:200]), "...", repr(text[-200:]))


def align():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from verl.utils.torch_functional import (
        logprobs_from_logits_naive,
        logprobs_from_logits_v2,
    )
    from verl.workers.actor.mt_opd import route_sampled_scores

    torch.manual_seed(42)
    path = RAW["student"]
    tok = AutoTokenizer.from_pretrained(path)
    dialogs = [
        [dict(role="user", content=q)]
        for q in ("What is 2+2?", "Say hello.", "Print 7 in Python.")
    ]
    tok.padding_side = "left"
    prompt = tok(
        [render(tok, d) for d in dialogs],
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    answers = [
        tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        for a in ("4", "Hello!", "print(7)")
    ]
    width = max(map(len, answers))
    labels = torch.tensor([a + [tok.pad_token_id] * (width - len(a)) for a in answers])
    mask = torch.arange(width)[None, :] < torch.tensor(list(map(len, answers)))[:, None]
    ids = torch.cat([prompt.input_ids, labels], dim=1)
    attention = torch.cat([prompt.attention_mask, mask], dim=1)
    position = (attention.cumsum(-1) - 1).clamp_min(0)

    def forward():
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        with torch.inference_mode():
            return model(
                input_ids=ids,
                attention_mask=attention,
                position_ids=position,
                use_cache=False,
                logits_to_keep=width + 1,
            ).logits.float()

    old = logprobs_from_logits_v2(forward()[:, :-1], labels)
    teacher = logprobs_from_logits_naive(forward()[:, :-1], ids[:, -width:])
    delta = route_sampled_scores([teacher - old], ["self"] * len(ids), ["self"], mask)
    error = delta[mask].abs().max().item()
    print(
        "shape", list(delta.shape), "valid", mask.sum().item(), "max_abs_error", error
    )
    assert (
        mask.any()
        and error < 1e-5
        and torch.isfinite(old[mask]).all()
        and not delta[~mask].any()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["clean", "audit", "align"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "clean":
        prepare_data()
    elif args.step == "audit":
        audit()
    else:
        align()
