# EFFORT-Bench

**Beyond Task Completion: Measuring AI's Ability to Anticipate Human Work**

This repository contains the data, model forecasts, baseline implementations and scripts that reproduce Table 1, Table 2, Figure 2 and Figure 3 of the paper and score new models.

## Contents

```
code/
  reproduce_table1.py     Table 1
  reproduce_table2.py     Table 2
  make_figure2.py         Figure 2
  make_figure3.py         Figure 3
  prompts_to_tables.py    structured legal tables from the prompts
  run_llm_baseline.py     LLM baselines
  nonllm_baselines.py     non-LLM baselines
  score_predictions.py    scoring of new forecasts
data/
  legal/                  1,000 legal matters: prompts, records, outcomes, forecasts
  software/               780 JOSSE issues: outcomes, forecasts
  figures/                plot data of Figures 2 and 3
figures/                  Figures 2 and 3
```

## Usage

Requires Python 3.10+ with numpy, pandas, scipy and matplotlib. Run from the repository root:

```
python code/reproduce_table1.py
python code/reproduce_table2.py
python code/make_figure2.py
python code/make_figure3.py
```

To evaluate a new model:

```
python code/run_llm_baseline.py --backend openai --model my-model --out my_model.csv
python code/score_predictions.py --pred my_model.csv
```

Each script describes its options and inputs in its header.

## License

Apache-2.0 (see `LICENSE`). The files in `data/software/` are derived from JOSSE (Copyright (c) 2021 Mohammed Alhamed and Tim Storer; doi:10.5281/zenodo.7022735), distributed under the MIT license; see `data/software/LICENSE-JOSSE.md`.
