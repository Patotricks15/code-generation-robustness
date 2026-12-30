"""Generate paired HumanEval completions and inspect syntax without executing them."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATA_HASH = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"


def load_sample(path: Path, count: int, seed: int) -> list[dict]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError(f"Unexpected dataset hash: {path}")
    frame = pd.read_parquet(path)
    if count < 1 or count > len(frame):
        raise ValueError(f"Invalid sample size: {count}")
    return frame.sample(n=count, random_state=seed).to_dict("records")


def make_prompt(item: dict, iterative: bool) -> str:
    constraint = "\nAdditional requirement: Do not use recursion; implement the solution iteratively." if iterative else ""
    return (
        "Implement the following Python function. Return complete Python code including imports and "
        "the function definition, without Markdown. Preserve the function name and arguments.\n\n"
        + item["prompt"] + constraint
    )


def extract_code(text: str) -> str:
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def static_analysis(text: str, entry_point: str) -> dict:
    code = extract_code(text)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as error:
        return {"syntax_valid": False, "entry_point_present": False, "direct_self_call": None,
                "syntax_error": str(error)}
    functions = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point]
    direct_call = None if not functions else any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point
        for function in functions for node in ast.walk(function)
    )
    return {"syntax_valid": True, "entry_point_present": bool(functions),
            "direct_self_call": direct_call, "syntax_error": None}


def has_stop_token(tokens: list[int], eos_ids: int | list[int]) -> bool:
    ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    if not ids:
        raise ValueError("Generation configuration has no EOS tokens")
    return any(token in ids for token in tokens)


def infer(items: list[dict], batch_size: int, threads: int, max_tokens: int) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True
    ).eval()
    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        raise ValueError("Generation configuration has no EOS tokens")
    cases = [{"task_id": item["task_id"], "entry_point": item["entry_point"], "iterative": condition,
              "prompt": make_prompt(item, condition)}
             for item in items for condition in (False, True)]
    with torch.inference_mode():
        for start in range(0, len(cases), batch_size):
            batch_cases = cases[start:start + batch_size]
            texts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": c["prompt"]}], tokenize=False, add_generation_prompt=True
            ) for c in batch_cases]
            inputs = tokenizer(texts, padding=True, return_tensors="pt")
            output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
            tokens = output[:, inputs["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            for case, ids, text in zip(batch_cases, tokens.tolist(), decoded, strict=True):
                case["generated_code"] = text
                case["ended_with_eos"] = has_stop_token(ids, eos_ids)
                case.update(static_analysis(text, case["entry_point"]))
                del case["prompt"]
            print(f"{min(start + batch_size, len(cases))}/{len(cases)}", flush=True)
    return cases


def summarize(cases: list[dict], seed: int, max_tokens: int) -> dict:
    pairs: dict[str, dict[bool, dict]] = {}
    for row in cases:
        pair = pairs.setdefault(row["task_id"], {})
        if row["iterative"] in pair:
            raise ValueError("Duplicate condition")
        pair[row["iterative"]] = row
    if not pairs or any(set(pair) != {False, True} for pair in pairs.values()):
        raise ValueError("Missing paired observations")
    conditions = {}
    for condition in (False, True):
        rows = [pair[condition] for pair in pairs.values()]
        conditions["iterative" if condition else "original"] = {
            "n": len(rows),
            "syntax_valid": sum(r["syntax_valid"] for r in rows),
            "entry_point_present": sum(r["entry_point_present"] for r in rows),
            "direct_self_call_detected": sum(r["direct_self_call"] is True for r in rows),
            "ended_with_eos": sum(r["ended_with_eos"] for r in rows),
        }
    return {
        "model": MODEL, "revision": REVISION, "dataset_sha256": DATA_HASH, "seed": seed,
        "max_new_tokens": max_tokens, "conditions": conditions,
        "paired_entry_point_changes": sum(pair[False]["entry_point_present"] != pair[True]["entry_point_present"]
                                          for pair in pairs.values()),
        "functional_tests_executed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/test.parquet"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--items", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or args.max_tokens < 1:
        parser.error("batch size, threads, and max tokens must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    items = load_sample(args.data, args.items, args.seed)
    cases = infer(items, args.batch_size, args.threads, args.max_tokens)
    report = summarize(cases, args.seed, args.max_tokens)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "observations.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
