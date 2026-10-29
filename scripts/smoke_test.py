"""Environment smoke test: GPU arch, vLLM BF16 generation, math-verify, upstream imports."""
import importlib

import _upstream


def main():
    import torch
    from math_verify import parse, verify
    from vllm import LLM, SamplingParams

    print("device:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))
    assert "sm_120" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()

    llm = LLM("modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B", dtype="bfloat16",
              max_model_len=4096, gpu_memory_utilization=0.85, enforce_eager=True)
    out = llm.chat([{"role": "user", "content": "What is 2+3? Put the final answer in \\boxed{}."}],
                   SamplingParams(temperature=0.6, top_p=0.95, max_tokens=512, seed=42))[0].outputs[0]
    print("generated tokens:", len(out.token_ids))
    assert verify(parse("$5$"), parse(out.text)), out.text

    _upstream.setup()
    for mod in ["methods.awq.run_awq", "methods.quarot_gptq.save_fake_quant"]:
        importlib.import_module(mod)
        print("import ok:", mod)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
