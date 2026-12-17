"""Run the stage-one protocol on a merged, audited checkpoint."""

import argparse
import json
import os
from prepare import RAW, VIEW, OUT, STOPS


def verify(model):
    from safetensors import safe_open
    from transformers import AutoTokenizer, AutoConfig

    def shapes(folder):
        result = {}
        for path in folder.glob("*.safetensors"):
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    assert key not in result
                    result[key] = f.get_slice(key).get_shape()
        return result

    expected = shapes(RAW["student"])
    actual = shapes(model)
    assert expected and expected == actual
    assert AutoConfig.from_pretrained(model).rope_theta == 1000000
    tok = AutoTokenizer.from_pretrained(model)
    student = AutoTokenizer.from_pretrained(RAW["student"])
    assert (
        tok.get_vocab() == student.get_vocab()
        and tok.chat_template == student.chat_template
    )
    assert [tok.eos_token_id, tok.pad_token_id] == STOPS
    print(model, len(actual), "tensors, tokenizer and RoPE verified")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("action", choices=["verify", "generate", "grade"])
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    folder = OUT / "stage2" / args.tag
    model = VIEW / "stage2" / args.tag
    run = folder / "evaluation"
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["tag"] == args.tag
    if "_b48_u" in args.tag:
        parent, updates = args.tag.split("_u")
        assert parent in ("r1_b48", "r2_b48") and int(updates) in (64, 128, 160)
        assert audit["updates"] == int(updates) == audit["rollouts"] * int(parent[1])
        assert audit["mask_truncated"] is True
    if args.action == "verify":
        verify(model)
        return
    if "_b48_u" not in args.tag:
        assert audit["updates"] == 256 and "_smoke" not in args.tag
    if args.action == "generate":
        from generate import generate

        assert args.rank in range(4)
        generate("student", args.rank, 4, model=model, run=run)
    else:
        from transformers import AutoTokenizer
        from grade import grade

        assert not os.environ.get("CUDA_VISIBLE_DEVICES")
        grade("student", AutoTokenizer.from_pretrained(RAW["student"]), run=run)


if __name__ == "__main__":
    main()
