# Code generation robustness: static pilot

This is an **incomplete functional evaluation** using public
[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval).
No generated code or HumanEval tests were executed. There is therefore no
pass@1, functional correctness, or verified constraint-compliance result.

## Design

Eight HumanEval test problems are randomly sampled with seed 2026. For each,
Qwen2.5-0.5B-Instruct at revision
`7ae557604adf67be50417f59c2c2f167def9a775` generates greedily with at most
192 new tokens under two paired instructions: the original implementation
request and the same request with an additional iterative/no-recursion
requirement. This changes a procedural requirement, not the input/output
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

Of eight generations per condition, six parsed successfully in each
condition. The required top-level function name appeared in six original
outputs and four iterative-condition outputs; presence changed for four
paired tasks. Only three original outputs and none of the iterative outputs
contained an EOS token within the generation limit, so truncation is a
major confounder. No conclusion about functional correctness can be drawn.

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
mkdir -p data
curl -fL 'https://huggingface.co/datasets/openai/openai_humaneval/resolve/refs%2Fconvert%2Fparquet/openai_humaneval/test/0000.parquet' -o data/test.parquet
python audit.py --output results-new
python -m unittest -v
```

The pinned model revision must already be cached. The dataset file is checked
against its SHA-256; pass an empty `--output` directory for another run. The
source benchmark is MIT licensed; check its license and the model's license
before redistributing data or generated output.

Source: [Chen et al., *Evaluating Large Language Models Trained on Code* (2021)](https://arxiv.org/abs/2107.03374).
