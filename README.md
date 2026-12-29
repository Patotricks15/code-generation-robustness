# Code generation robustness: static pilot

This is an **incomplete functional evaluation** using public
[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval).
No generated code or HumanEval tests were executed. There is therefore no
pass@1, functional correctness, or verified constraint-compliance result.

## Design

Eight HumanEval test problems are randomly sampled with seed 2026. For each,
Qwen2.5-0.5B-Instruct at revision
`7ae557604adf67be50417f59c2c2f167def9a775` generates greedily with at most
192 or 384 new tokens under two paired instructions: the original
implementation request and the same request with an additional
iterative/no-recursion requirement. The same eight tasks are used in both
token-limit runs. This changes a procedural requirement, not the input/output
contract. It is not a general evaluation of changed functional requirements.

The generated text is **parsed only**, using Python's AST parser. We report
syntactic validity, presence of the requested top-level function name,
whether a direct call to that name occurs in its body, whether an EOS token
was seen, and paired changes in entry-point presence. A direct self-call is
only a heuristic: aliases, mutual or indirect recursion, name shadowing, and
other dynamic behavior are not resolved. A valid AST and correct name do
not imply valid signatures, correctness, or compliance. Truncation and the
small sample can strongly affect results; this is not a HumanEval leaderboard
result. Generated code is saved locally as inert text for future review, but
is not included in this repository because it can reproduce benchmark text.
The published `results/derived_observations.jsonl` omits generated text and
retains the per-task static measurements.

## Pilot results

| Token limit | Instruction | Valid AST | Requested name present | EOS observed |
|---|---|---:|---:|---:|
| 192 | Original | 6/8 | 6/8 | 3/8 |
| 192 | Iterative | 6/8 | 4/8 | 0/8 |
| 384 | Original | 8/8 | 8/8 | 7/8 |
| 384 | Iterative | 8/8 | 6/8 | 7/8 |

Increasing the limit changes these static signals, showing that generation
length is a major confounder in this small pilot. EOS indicates that one of
the configured stopping tokens was observed, not that the implementation is
correct or complete. No conclusion about functional correctness can be drawn.
In an earlier version, EOS detection checked only one of the model's two
configured stop tokens. We corrected it and repeated the 192-token run; the
decoded outputs and reported counts were unchanged.

The figure displays every paired task instead of treating the 32 outputs as
independent problems. "No" in the EOS panel means the limit was reached
without an observed configured EOS token.

![Per-task static signals under two token limits](figures/static_signals.png)

## Safety boundary

This environment is shared. Only ordinary `runc` Docker runtimes were
observed; container presence alone does not establish a sufficiently strong
boundary for running untrusted model-generated code on this host. Therefore
neither candidates nor benchmark tests were run. A separate disposable VM
or independently verified stronger sandbox with no access to host data or
network, resource limits, and one isolated evaluation per candidate is
required to complete functional testing. Do not execute the saved output
directly.

## Reproduce the static pilot

Python 3.12; dependencies are in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python visualize.py
mkdir -p data
curl -fL 'https://huggingface.co/datasets/openai/openai_humaneval/resolve/refs%2Fconvert%2Fparquet/openai_humaneval/test/0000.parquet' -o data/test.parquet
python audit.py --max-tokens 192 --output data/run-192
python audit.py --max-tokens 384 --output data/run-384
python visualize.py --short-run data/run-192 --long-run data/run-384 --figures data/figures-new
python -m unittest -v
```

The pinned model revision must already be cached. The dataset file is checked
against its SHA-256; pass an empty `--output` directory for another run. The
source benchmark is MIT licensed; check its license and the model's license
before redistributing data or generated output. `python visualize.py`
regenerates the figure from the bundled derived observations without running
the model or accessing the dataset. The `data/` directory is ignored by Git;
new generation outputs include raw model text and should not be published
without reviewing their source and licensing.

Source: [Chen et al., *Evaluating Large Language Models Trained on Code* (2021)](https://arxiv.org/abs/2107.03374).
