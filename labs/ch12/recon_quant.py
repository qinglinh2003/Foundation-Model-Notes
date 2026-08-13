#!/usr/bin/env python
"""Exp3 optional arm: NF4 vs FP4 reconstruction error on frozen base weights.

Validates Chapter 12 §12.4: at equal bit-width, NF4 (normal-float, information-
theoretically matched to a Gaussian) reconstructs near-Gaussian weight tensors
with lower error than FP4. We quantize->dequantize a sample of the base model's
linear weights with each 4-bit scheme and report per-tensor and aggregate MSE.

Single base model, deterministic; this is a direct numerical check, not a trend.
"""
import argparse
import json
from pathlib import Path

import torch
import bitsandbytes.functional as bnbF
from transformers import AutoModelForCausalLM

CH12 = Path(__file__).resolve().parent


def roundtrip_mse(w: torch.Tensor, quant_type: str, blocksize: int = 64) -> float:
    # bnb 4-bit quantize expects contiguous cuda tensor; work in fp32 for a fair
    # reconstruction-error measure independent of compute dtype.
    wc = w.detach().to("cuda", torch.float32).contiguous()
    q, state = bnbF.quantize_4bit(wc, blocksize=blocksize, quant_type=quant_type)
    deq = bnbF.dequantize_4bit(q, state, blocksize=blocksize, quant_type=quant_type)
    return torch.mean((wc - deq.to(torch.float32)) ** 2).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--max-tensors", type=int, default=24,
                    help="number of large 2-D weight tensors to sample")
    ap.add_argument("--json-out", type=Path, default=CH12 / "results" / "exp3_recon.json")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)

    rows = []
    seen = 0
    for name, p in model.named_parameters():
        if p.ndim != 2 or min(p.shape) < 256:
            continue  # only sizeable linear weight matrices
        nf4 = roundtrip_mse(p, "nf4")
        fp4 = roundtrip_mse(p, "fp4")
        rows.append({"tensor": name, "shape": list(p.shape),
                     "mse_nf4": nf4, "mse_fp4": fp4, "nf4_better": nf4 < fp4})
        seen += 1
        if seen >= args.max_tensors:
            break

    agg = {
        "n_tensors": len(rows),
        "mean_mse_nf4": sum(r["mse_nf4"] for r in rows) / len(rows),
        "mean_mse_fp4": sum(r["mse_fp4"] for r in rows) / len(rows),
        "nf4_better_count": sum(r["nf4_better"] for r in rows),
    }
    agg["nf4_better_frac"] = agg["nf4_better_count"] / agg["n_tensors"]
    out = {"model": args.model, "aggregate": agg, "per_tensor": rows}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2))

    print(f"[recon] tensors={agg['n_tensors']}  "
          f"mean MSE  NF4={agg['mean_mse_nf4']:.3e}  FP4={agg['mean_mse_fp4']:.3e}  "
          f"NF4<FP4 on {agg['nf4_better_count']}/{agg['n_tensors']}")


if __name__ == "__main__":
    main()
