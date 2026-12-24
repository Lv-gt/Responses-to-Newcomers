# Human and GenAI Responses to Newcomers: From First Pull Requests to Subsequent Contributions

This repository contains the replication package for the paper of the same title, including the dataset, coding materials, research tools, analysis code, and model estimates.

The study examines the first pull requests (PRs) of 266,584 newcomers across 718 GitHub repositories, comparing a baseline period (January 2023–July 2024) with a focal period (January 2025–July 2026).

## Repository Structure

| Directory | Contents |
|---|---|
| `data/` | Repository information, first PRs, responses, response codes, and subsequent PRs |
| `pr_reconstruction/` | Tools for reconstructing first PRs at creation |
| `snapshots/` | Reconstructed first PRs and coding-agent detection results |
| `agent_detection/` | Rules and code for detecting coding-agent traces |
| `responder_classification/` | Account lists and code for classifying responders |
| `response_coding/` | Coding prompt, text preparation scripts, model inputs, and response labels |
| `validation/` | Independent annotations, adjudicated labels, reading materials, and validation metrics |
| `t3/` | The 100 manually examined T3 responses and their classifications |
| `analysis/descriptive/` | RQ1 and RQ2 analyses and descriptive statistics for RQ3 |
| `analysis/rq3/` | Model inputs, estimation, and statistical inference for RQ3 |
| `estimation/` | Estimates and samples for all 27 RQ3 models, together with E-values |
| `results/` | Additional statistical results and analysis outputs |

## License

The source code is released under the [MIT License](LICENSE). The annotations and derived data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party content remains subject to its original copyright and applicable licenses.
