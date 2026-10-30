"""Weight-only fake quantization via upstream code (scripts/quantization/{awq,gptq}.sh with tp=1).

Saves dequantized BF16 Qwen2ForCausalLM checkpoints to
  outputs/modelzoo/<method>/<model>-<method>-w<bits>g128-tp1
which stock vLLM loads directly. Upstream writes into <out>.tmp, which is renamed to <out>
only after the save completes, so an interrupted run never leaves a half-written <out>.
"""
import argparse
import os
import shutil
import sys

import _upstream


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["awq", "gptq"])
    p.add_argument("--bits", type=int, required=True)
    p.add_argument("--model", default="modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B")
    args = p.parse_args()

    _upstream.setup()
    name = os.path.basename(os.path.normpath(args.model))
    out = f"outputs/modelzoo/{args.method}/{name}-{args.method}-w{args.bits}g128-tp1"
    if os.path.exists(os.path.join(out, "config.json")):
        print(f"{out} exists, skipping")
        return

    if args.method == "awq":
        from methods.awq.run_awq import main as upstream_main
        argv = ["--w_bits", str(args.bits), "--w_groupsize", "128", "--w_asym"]
    else:
        from methods.quarot_gptq.save_fake_quant import main as upstream_main
        argv = ["--w_bits", str(args.bits), "--w_clip", "--w_asym", "--w_groupsize", "128", "--act_order",
                "--tp", "1", "--cal_dataset", "reasoning-numina-math-1.5"]
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    sys.argv = ["upstream", "--model", args.model, *argv, "--save_qmodel_path", tmp]
    print("upstream args:", " ".join(sys.argv[1:]))
    upstream_main()
    shutil.rmtree(out, ignore_errors=True)   # stale dir from an older, non-atomic run
    os.replace(tmp, out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
