"""Run an LLM baseline on the EFFORT-Bench legal test prompts and write predictions in the release format.

Usage examples:
  # one of the paper's models, with the paper's decoding settings (see PRESETS)
  python code/run_llm_baseline.py --preset GPT-5.5 --out my_predictions.csv
  python code/run_llm_baseline.py --preset Qwen3-8B --out qwen3_8b.csv            # local GPU, vLLM
  # any other model behind an OpenAI-compatible endpoint (e.g. a vLLM server), with the open-weight defaults
  python code/run_llm_baseline.py --backend openai --model my-model --base-url http://localhost:8000/v1 --out mine.csv

Input: data/legal/test_prompts.jsonl (6,000 prompts: 1,000 matters x 6 information states A, H, T, K, B, C), or any JSONL file
with the same fields (item_id, condition, system, user). Each line holds the exact system and user text used in the paper.
Output columns: model, condition, item_id, p10, p50, p90, valid (the format of data/legal/predictions_llm.csv), so the file can
be scored with code/score_predictions.py. Raw responses are appended to <out>.raw.jsonl. Finished (condition, item_id) pairs are
skipped on restart.

Protocol (as in the paper): zero-shot, no examples, one request per prompt. The answer is parsed with the strict rule in
parse_strict3 (first {...} span; keys p10, p50, p90 finite and >= 0 with p10 <= p50 <= p90; no repair). A prompt whose answer
cannot be parsed is sent again, up to 3 attempts in total; if no attempt parses, the row is written with valid = False and empty
quantiles. Scoring uses valid rows only.

Dependencies: only the SDK of the chosen backend (openai, anthropic, google-genai or vllm).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("p10", "p50", "p90")
MAX_ATTEMPTS = 3
SCHEMA = {"type": "object", "properties": {k: {"type": "number"} for k in KEYS}, "required": list(KEYS), "additionalProperties": False}
GEMINI_SCHEMA = {"type": "object", "properties": {k: {"type": "number"} for k in KEYS}, "required": list(KEYS)}
OPEN_WEIGHT = {"temperature": 0.0, "seed": 0, "max_tokens": 256, "max_model_len": 8192}

# Paper models: backend, model identifier and decoding settings used for the reported runs.
# Open-weight models ran with vLLM 0.11.0 (bf16, max_model_len 8192, JSON-schema constrained decoding, thinking disabled).
PRESETS = {
    "GPT-5.5": {"backend": "openai", "model": "gpt-5.5-2026-04-23", "reasoning_effort": "low", "max_completion_tokens": 6000},
    "GPT-4o-mini": {"backend": "openai", "model": "gpt-4o-mini-2024-07-18", "temperature": 0, "seed": 0, "max_tokens": 512},
    "Gemini 3.1 Flash-Lite": {"backend": "google", "model": "gemini-3.1-flash-lite", "temperature": 0.0, "max_output_tokens": 512,
                              "thinking_budget": 0},
    "Claude Haiku 5.5": {"backend": "anthropic", "model": "claude-haiku-5-5", "effort": "low", "max_tokens": 8000},
    "GLM-5.3-FlashX-Legal": {"backend": "openai", "model": "z-ai/glm-5.3-flashx-legal", "base_url": "https://openrouter.ai/api/v1",
                             "api_key_env": "OPENROUTER_API_KEY", "temperature": 0, "max_tokens": 6000,
                             "extra_body": {"reasoning": {"effort": "low"},
                                            "provider": {"order": ["z-ai"], "allow_fallbacks": False, "require_parameters": True,
                                                         "zdr": True, "data_collection": "deny"}}},
    "Qwen3-8B": {"backend": "vllm", "model": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218", "tp": 1},
    "Qwen3-32B": {"backend": "vllm", "model": "Qwen/Qwen3-32B", "revision": "9216db5781bf21249d130ec9da846c4624c16137", "tp": 2},
    "Gemma-3-27B": {"backend": "vllm", "model": "google/gemma-3-27b-it", "revision": "005ad3404e59d6023443cb575daa05336842228a", "tp": 1},
    "Llama-3.3-70B": {"backend": "vllm", "model": "meta-llama/Llama-3.3-70B-Instruct", "revision": "6f6073b423013f6a7d4d9f39144961bfbfbc386b",
                      "tp": 4},
    "Mistral-7B": {"backend": "vllm", "model": "mistralai/Mistral-7B-Instruct-v0.3", "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
                   "tp": 1},
    # reasoning model: reasoning effort low, 1,024 tokens, no schema constraint; the final-channel text is parsed
    "GPT-oss-20B": {"backend": "vllm", "model": "openai/gpt-oss-20b", "revision": "6cee5e81ee83917806bbde320786a8fb61efebee", "tp": 1,
                    "variant": "gptoss"},
    # chat template without a system role: the system text is prepended to the user message
    "SaulLM-7B": {"backend": "vllm", "model": "Equall/Saul-7B-Instruct-v1", "revision": "2133ba7923533934e78f73848045299dd74f08d2", "tp": 1,
                  "variant": "merge_system"},
}


# ---------------------------------------------------------------- parsing (the paper's rule, unchanged)
def parse_strict3(text: str):
    try:
        s = (text or "").strip()
        o = json.loads(s[s.find("{"): s.rfind("}") + 1])
        v = [float(o[k]) for k in KEYS]
    except (ValueError, KeyError, TypeError):
        return None
    if not all(math.isfinite(x) and x >= 0 for x in v) or not (v[0] <= v[1] <= v[2]):
        return None
    return dict(zip(KEYS, v))


def final_channel(text: str) -> str:
    """Final-channel text of a gpt-oss (harmony format) completion; the text unchanged otherwise."""
    t = text or ""
    m = re.findall(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", t, flags=re.S)
    if m:
        return m[-1].strip()
    i = t.rfind("assistantfinal")
    return t[i + len("assistantfinal"):].strip() if i >= 0 else t


# ---------------------------------------------------------------- backends: generate(list of prompts) -> list of raw texts
class OpenAIBackend:
    def __init__(self, cfg):
        from openai import OpenAI
        key = os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY")
        self.client, self.cfg = OpenAI(base_url=cfg.get("base_url"), api_key=key, max_retries=3, timeout=300), cfg

    def generate(self, prompts):
        c, out = self.cfg, []
        for p in prompts:
            req = {"model": c["model"], "messages": [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}],
                   "response_format": {"type": "json_schema", "json_schema": {"name": "estimate", "schema": SCHEMA, "strict": True}}}
            for k in ("reasoning_effort", "max_completion_tokens", "temperature", "seed", "max_tokens", "extra_body"):
                if k in c:
                    req[k] = c[k]
            r = self.client.chat.completions.create(**req)
            out.append(r.choices[0].message.content or "")
        return out


class AnthropicBackend:
    def __init__(self, cfg):
        import anthropic
        self.client, self.cfg = anthropic.Anthropic(max_retries=3, timeout=300), cfg

    def generate(self, prompts):
        c, out = self.cfg, []
        for p in prompts:
            r = self.client.messages.create(model=c["model"], max_tokens=c["max_tokens"], system=p["system"],
                                            messages=[{"role": "user", "content": p["user"]}],
                                            output_config={"effort": c["effort"], "format": {"type": "json_schema", "schema": SCHEMA}})
            # a refusal (stop_reason "refusal") has no text block and is recorded as invalid
            out.append(next((b.text for b in r.content if getattr(b, "type", "") == "text"), ""))
        return out


class GoogleBackend:
    def __init__(self, cfg):
        from google import genai
        self.client, self.cfg = genai.Client(), cfg

    def generate(self, prompts):
        c, out = self.cfg, []
        for p in prompts:
            think = {"thinking_level": c["thinking_level"]} if "thinking_level" in c else {"thinking_budget": c["thinking_budget"]}
            cfg = {"system_instruction": p["system"], "temperature": c["temperature"], "max_output_tokens": c["max_output_tokens"],
                   "response_mime_type": "application/json", "response_schema": GEMINI_SCHEMA, "thinking_config": think}
            r = self.client.models.generate_content(model=c["model"], contents=p["user"], config=cfg)
            out.append(r.text or "")
        return out


class VLLMBackend:
    """Offline vLLM, as in the paper: temperature 0, seed 0, 256 new tokens, JSON-schema decoding, thinking disabled."""

    def __init__(self, cfg):
        from vllm import LLM
        self.cfg, self.variant = cfg, cfg.get("variant", "standard")
        self.n_ctx = OPEN_WEIGHT["max_model_len"]
        self.llm = LLM(model=cfg["model"], revision=cfg.get("revision"), max_model_len=self.n_ctx, seed=OPEN_WEIGHT["seed"],
                       tensor_parallel_size=cfg.get("tp", 1), enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()
        self.max_tokens = 1024 if self.variant == "gptoss" else OPEN_WEIGHT["max_tokens"]

    def _sampling(self):
        from vllm import SamplingParams
        kw = {"temperature": OPEN_WEIGHT["temperature"], "seed": OPEN_WEIGHT["seed"], "max_tokens": self.max_tokens}
        if self.variant == "gptoss":
            return SamplingParams(**kw)
        try:
            from vllm.sampling_params import StructuredOutputsParams
            return SamplingParams(**kw, structured_outputs=StructuredOutputsParams(json=SCHEMA))
        except ImportError:  # vLLM 0.11.0
            from vllm.sampling_params import GuidedDecodingParams
            return SamplingParams(**kw, guided_decoding=GuidedDecodingParams(json=SCHEMA))

    def generate(self, prompts):
        fits = [len(self.tok.encode(p["system"] + "\n" + p["user"])) + self.max_tokens + 64 <= self.n_ctx for p in prompts]
        run = [p for p, f in zip(prompts, fits) if f]  # prompts longer than the context are recorded as invalid
        if self.variant == "merge_system":
            convs = [[{"role": "user", "content": p["system"] + "\n\n" + p["user"]}] for p in run]
        else:
            convs = [[{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}] for p in run]
        kw = {"reasoning_effort": "low"} if self.variant == "gptoss" else {"enable_thinking": False}
        outs = iter(self.llm.chat(convs, [self._sampling()] * len(convs), chat_template_kwargs=kw, use_tqdm=True)) if convs else iter(())
        texts = []
        for f in fits:
            t = next(outs).outputs[0].text if f else ""
            texts.append(final_channel(t) if self.variant == "gptoss" else t)
        return texts


BACKENDS = {"openai": OpenAIBackend, "anthropic": AnthropicBackend, "google": GoogleBackend, "vllm": VLLMBackend}


# ---------------------------------------------------------------- driver
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="a model of the paper, with its decoding settings")
    ap.add_argument("--backend", choices=sorted(BACKENDS), help="for a new model (open-weight defaults apply)")
    ap.add_argument("--model", help="model identifier for --backend")
    ap.add_argument("--base-url", help="OpenAI-compatible endpoint for --backend openai")
    ap.add_argument("--name", help="value of the 'model' column (default: preset name or --model)")
    ap.add_argument("--prompts", type=Path, nargs="+", help="prompt files (default: data/legal/test_prompts.jsonl)")
    ap.add_argument("--conditions", nargs="+", help="only these information states / perturbations, e.g. A C")
    ap.add_argument("--limit", type=int, help="only the first N prompts (for a smoke test)")
    ap.add_argument("--batch", type=int, default=64, help="prompts per backend call (vLLM batches them)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if bool(a.preset) == bool(a.backend):
        ap.error("give exactly one of --preset or --backend")
    if a.preset:
        cfg = dict(PRESETS[a.preset])
    else:
        if not a.model:
            ap.error("--backend needs --model")
        cfg = {"backend": a.backend, "model": a.model}
        if a.backend == "openai":
            cfg |= {"temperature": OPEN_WEIGHT["temperature"], "seed": OPEN_WEIGHT["seed"], "max_tokens": OPEN_WEIGHT["max_tokens"]}
        if a.backend == "google":
            cfg |= {"temperature": 0.0, "max_output_tokens": 512, "thinking_budget": 0}
        if a.backend == "anthropic":
            cfg |= {"effort": "low", "max_tokens": 8000}
    if a.base_url:
        cfg["base_url"] = a.base_url
    name = a.name or a.preset or a.model

    files = a.prompts or [ROOT / "data/legal/test_prompts.jsonl"]
    prompts = [json.loads(s) for f in files for s in open(f, encoding="utf-8")]
    if a.conditions:
        prompts = [p for p in prompts if p["condition"] in set(a.conditions)]
    done = set()
    if a.out.exists():
        import csv
        with open(a.out, encoding="utf-8") as fh:
            done = {(r["condition"], r["item_id"]) for r in csv.DictReader(fh)}
    todo = [p for p in prompts if (p["condition"], p["item_id"]) not in done][: a.limit]
    print(f"{len(prompts):,} prompts read from {', '.join(f.name for f in files)}; {len(done):,} already done; {len(todo):,} to run", flush=True)
    if not todo:
        return
    backend = BACKENDS[cfg["backend"]](cfg)
    new = not a.out.exists()
    with open(a.out, "a", encoding="utf-8", newline="") as fo, open(str(a.out) + ".raw.jsonl", "a", encoding="utf-8") as fr:
        if new:
            fo.write("model,condition,item_id,p10,p50,p90,valid\n")
        n_valid = 0
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            ans, raws = [None] * len(chunk), [[] for _ in chunk]
            for _ in range(MAX_ATTEMPTS):
                idx = [i for i, x in enumerate(ans) if x is None]
                if not idx:
                    break
                for i, t in zip(idx, backend.generate([chunk[i] for i in idx])):
                    raws[i].append(t)
                    ans[i] = parse_strict3(t)
            for p, x, r in zip(chunk, ans, raws):
                q = [repr(x[k]) for k in KEYS] if x else ["", "", ""]
                fo.write(",".join([json.dumps(name) if "," in name else name, p["condition"], p["item_id"], *q, str(x is not None)]) + "\n")
                fr.write(json.dumps({"model": name, "condition": p["condition"], "item_id": p["item_id"], "prompt_hash": p.get("prompt_hash"),
                                     "attempts": r, "valid": x is not None}) + "\n")
                n_valid += x is not None
            fo.flush()
            fr.flush()
            print(f"  {min(s + a.batch, len(todo)):,}/{len(todo):,} done, {n_valid:,} valid", flush=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
