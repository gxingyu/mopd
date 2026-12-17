"""Score unpadded trajectories and cache frozen final states before each sampled action."""

import argparse
import os
import time

from prepare import ROLES, model_path
from state_data import BASE, records


def score(model, head, row, device="cuda"):
    import torch

    p, y = row["prompt_ids"], row["response_ids"]
    ids = torch.tensor(p + y, device=device)
    h = (
        model.model(input_ids=ids[:-1][None], use_cache=False)
        .last_hidden_state[0, len(p) - 1 :]
        .contiguous()
    )
    assert h.shape[0] == len(y)
    stats = []
    for part, actions in zip(h.split(512), ids[len(p) :].split(512), strict=True):
        logits = part.float() @ head.T
        z = logits.logsumexp(-1)
        lp = logits.gather(1, actions[:, None]).squeeze(1) - z
        stats.append(torch.stack([lp, z], dim=1))
    lp, z = torch.cat(stats).T.cpu()
    assert torch.isfinite(lp).all() and lp.max() <= 1e-4
    return dict(h=h.cpu().clone(), lp=lp, z=z, sha256=row["sha256"])


def main(rank):
    import torch
    from transformers import AutoModelForCausalLM

    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    jobs = records()[rank::8]
    with torch.inference_mode():
        for role in ROLES:
            dest = BASE / "hidden" / role
            dest.mkdir(exist_ok=True, parents=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path(role),
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map={"": "cuda:0"},
            ).eval()
            assert model.config.rope_theta == 1000000 and model.lm_head.bias is None
            head = model.lm_head.weight.float()
            for x in jobs:
                if x["idx"] >= 128 and role not in ("student", x["domain"]):
                    continue
                path = dest / f"{x['idx']}.pt"
                if path.exists():
                    assert torch.load(path, weights_only=True)["sha256"] == x["sha256"]
                    continue
                data = score(model, head, x)
                torch.save(data, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                print(role, x["idx"], data["h"].shape, time.time())
            del head, model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    print(BASE, {k: str(model_path(k)) for k in ROLES})
    if not a.dry_run:
        main(a.rank)
