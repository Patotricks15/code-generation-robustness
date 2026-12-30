# Code-generation robustness: a static study

This repository studies whether adding an iterative/no-recursion instruction is
associated with changes in *static properties* of code-model responses. **No
generated code or benchmark tests were executed.** An AST, the requested name,
or an EOS token is not evidence that a solution works, that its arguments are
correct, or that it satisfies the instruction. There is no pass@1 or measured
functional correctness here.

## Design

We use the public [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)
test split and cached Qwen2.5-0.5B-Instruct at revision
`7ae557604adf67be50417f59c2c2f167def9a775`. First, a pilot sampled eight tasks
with pandas seed 2026. The expanded study samples 32 different tasks with seed
2027 after excluding those eight. This extension was designed after observing
the pilot; it is exploratory, not preregistered. There is one model, one greedy
response per task/condition, and no claim about other models, prompts, samples,
or benchmark distributions.

Each selected task receives two prompts: the original request and the same
request plus “Do not use recursion; implement the solution iteratively.” Both
are generated independently with limits of 192 and 384 new tokens. Thus the
unit of pairing is the task, with four responses per task. The instruction
changes a procedural constraint, not the input/output contract. The task
sample and all four conditions are fixed by the code, seeds and dataset hash.
The model is loaded locally on CPU in float32, decoding is greedy, and Python/library versions,
batch size, thread count and other settings are recorded in
[`results/expanded/metadata.json`](results/expanded/metadata.json). Exact
token-level reproducibility may depend on hardware and numerical libraries.

For each text response, we strip an optional Markdown code fence and use
`ast.parse` only. We measure whether parsing succeeds; whether the requested
name is a top-level function in the parsed tree; whether a syntactically direct
call to that name appears within that function; and whether a configured EOS
token occurred in generated tokens. Name presence is false when parsing fails.
EOS is a stopping signal, not a correctness signal. A direct self-call is an
imperfect heuristic: aliases, mutual or indirect recursion, name shadowing,
nested functions and dynamic calls are not resolved. Absence of a detected
self-call is **not** evidence of non-recursion. No signatures, semantic
equivalence, behavior, or test outcomes are checked.

## Results

The expanded experiment reports condition rates and paired differences
(iterative minus original). Intervals are percentile 95% bootstrap intervals
from 10,000 resamples of **tasks**, with a fixed seed; they describe sampling
variation under task resampling, not generation randomness or uncertainty
about generalization to other models. The same observations are used for
multiple descriptive comparisons; no causal or statistical-significance claim
is made. Discrete and small-sample intervals can be unstable.

| Limit | Instruction | Valid AST | Requested name | EOS observed |
|---:|---|---:|---:|---:|
| 192 | Original | 27/32 | 27/32 | 15/32 |
| 192 | Iterative | 23/32 | 21/32 | 4/32 |
| 384 | Original | 32/32 | 32/32 | 28/32 |
| 384 | Iterative | 32/32 | 28/32 | 27/32 |

At 192 tokens the paired iterative-minus-original difference in name presence
was -18.75 percentage points (task bootstrap interval -37.5 to 0); at 384 it
was -12.5 points (-25 to -3.125). The corresponding EOS differences were
-34.375 and -3.125 points. At 384 tokens all 64 responses parsed; the resulting
bootstrap interval for that paired difference is [0, 0], a degeneracy of this
sample, not evidence that the true difference is exactly zero. Across both
limits no direct self-call was detected, which does not establish compliance.
The different EOS rates show why the token budget matters to interpretation.

![Expanded paired static measurements and task-bootstrap intervals](figures/expanded.png)

The complete text-free measurements and summary counts, including paired
improvements/worsenings, are in [`results/expanded`](results/expanded/).
The prior eight-task pilot remains available in [`results`](results/) and
![pilot figure](figures/static_signals.png); see the Git history for its
original description. It is not included in the expanded sample.

## Safety and limitations

Generated responses are untrusted. A shared host and a conventional container
alone do not establish adequate isolation. Neither responses nor HumanEval
tests are executed by this project. A future functional evaluation requires an
independently verified strong isolation boundary, such as a disposable VM per
candidate, no host data or network access, and strict resource limits. Do not
execute saved model output directly.

The benchmark may be represented in model training data; no contamination
assessment was performed. Generation limits can truncate outputs, the 384
token run is not an unlimited baseline, and syntax or name rates can be
affected by formatting as well as truncation. Results are descriptive for this
single small model and sample. The published observations omit generated
text, prompts and syntax-error text; task IDs and function names remain. The
dataset, raw model weights and pilot raw generations are not redistributed.
Consult dataset and model licenses before redistributing their contents.

## Reproduce locally

Python 3.12 and the versions in `requirements.txt` were used. No network access
is needed if the model revision is already cached and the HumanEval parquet
file is available locally at `data/test.parquet`; the file must match SHA-256
`2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6`.
The code checks the hash and refuses a nonempty output directory. Set the
compute lock path to the host's shared research lock if required:

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
flock -w 7200 "$RESEARCH_COMPUTE_LOCK" python study.py --threads 3 --output data/new-study
python plot_study.py --results data/new-study --output data/new-study.png
python -m unittest -v
```

`python plot_study.py` verifies summaries against the committed observations
and recreates the expanded figure without loading the model or dataset.
`python visualize.py` similarly recreates the pilot figure. Unit tests exercise
trusted analysis code with inert strings; they do not execute candidates or
benchmark tests. `data/` is Git-ignored. The expanded study writes only derived
measurements, while the older `audit.py` pilot runner writes raw output under
its selected output directory; do not publish those raw outputs without
reviewing their provenance and license.

Source: Chen et al., [*Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374) (2021).
