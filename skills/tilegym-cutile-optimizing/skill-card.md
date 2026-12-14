## Description: <br>
Question-gated router for the curated cuTile optimization wiki, covering kernel-family playbooks, measured techniques with caveats, performance patterns, and practical language knowledge for Blackwell and Hopper. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and GPU kernel engineers consult this skill when an independently formed optimization plan has a concrete unresolved question, measurements identify a bottleneck, or cuTile language or API semantics block implementation. It supports scoped wiki consultation and controlled correctness and performance experiments, with final kernel changes delivered in scratch space for human review rather than replacing the original implementation. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [cuTile Knowledge Wiki Index](wiki/cutile-knowledge-wiki/index.md) <br>
- [Kernel-Family Playbook: GEMM](wiki/cutile-knowledge-wiki/kernels/kernel-gemm.md) <br>
- [Performance Pattern: Memory Bound](wiki/cutile-knowledge-wiki/patterns/pattern-memory-bound.md) <br>
- [Optimization Technique: Tile Size](wiki/cutile-knowledge-wiki/techniques/tech-tile-size.md) <br>
- [Skill Benchmark](skills/tilegym-cutile-optimizing/BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Code, Files, Performance measurements] <br>
**Output Format:** [Text analysis and experiment notes, with a ready-to-apply kernel patch or file copy and measured before/after benchmark results] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Experimental variants, harnesses, notes, and final deliverables remain in scratch space; the original implementation is restored after temporary verification. Changes are checked for correctness and benchmarked on the current board, and applying the final deliverable is a human decision.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (2 positive, 3 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): checks tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Score interpretation and comparison policy

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the overall gate. The 50% attempt pass threshold is a separate per-task gate.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision for threshold-adjacent values so the displayed band matches the verdict. Uplift is derived from displayed scores and expressed in percentage points. Shared-source comparisons use the same signals and weights in both conditions; they do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable in the Efficiency comparison because full dimension scores use different evaluator sources.

Positive-case skill routing is scored under Discoverability. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial; a partial dimension uses only available configured signals.

### Token usage measures

Token Usage reports actual Tier 3 execution usage for each observed agent/case pair in both conditions. Total tokens are `prompt + completion`; prompt includes cached reads, which are not added twice. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage. Change is `100 * (with - without) / without`; negative means fewer tokens. Coverage records observed skill and baseline attempts and is never estimated; N/A comparisons include their reason in the coverage column.

### Tier 1 provenance

The `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer` analyzers used `openai/openai/gpt-5.2`, revision `2.13.5`, through the openai adapter; provider was not recorded. Determinism was `nondeterministic / provider_defaults`. Temperature and reasoning effort were not set and used provider defaults without forwarding; seed was unset and not forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 85.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 80.0% → 100.0% (+20.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 65.7% → 65.2% (-0.5 points) |
| Efficiency | 80.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.6% → 86.4% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
