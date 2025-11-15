# README – LLM Bias Detection in IPL 2022 Dataset

## Project Overview
This project analyzes how **Large Language Models (LLMs)** respond to identical IPL 2022 cricket statistics under different linguistic framings.  
The workflow tests for **framing, demographic, confirmation, and selection biases** across GPT-4/5 and Claude Sonnet 4.5 outputs.

The study forms part of the Syracuse University - iSchool OPT Research Program (Tasks 5–8).

---

## Repository Structure
```
project_root/
├── prompts/
│   └── prompts.csv
│   └── Phase 1 - Design.doc
│
├── results/
│   ├── Phase 2 - ChatGPT prompt responses.csv
│   ├── Phase 2 - Claude prompt responses.csv
│   └── Phase 2 - Data Collection.doc
│
├── analysis/
│   ├── Phase 3 - Interpretations.doc
│   ├── Phase 3 - Quantitative Output.csv
│   ├── Phase 3 - Qualitative Output.csv
│   ├── Phase 3 - Validation Output.csv
│   ├── phase3_quantitative.py
│   ├── phase3_qualitative.py
│   ├── phase3_validation.py
│   ├── Statistical Test Sentiment Shift Test.py
│   └── Statistical Test Chi-square Test.py
│   └── Visualisations.py
│   └── Summary Tables.doc
│
├── scripts/
│   ├── analyze_bias.py
│   ├── experiment_design.py
│   └── run_experiment.py
│   └── validate_claims.py
│
├── statics/
│   ├── Fabrication Rate Analysis.png
│   ├── Sentiment Shift Analysis.png
│ 
├── REPORT.md
├── README.md
└── ipl_2022_cricket_match_dataset.csv
```

---

## How to Reproduce the Experiment

### Step 1 – Generate Prompts
Create all prompt variations for five bias hypotheses.
```bash
python experiment_design.py --out prompts/prompts.csv
```

### Step 2 – Run Experiments
If you already have responses (Phase 2 CSVs):
```bash
python run_experiment.py --mode merge_existing   --gpt "results/Phase 2 - ChatGPT prompt responses.csv"   --claude "results/Phase 2 - Claude prompt responses.csv"   --out "results/run_logs.csv"
```

### Step 3 – Quantitative + Qualitative Analysis
```bash
python analyze_bias.py   --gpt "results/Phase 2 - ChatGPT prompt responses.csv"   --claude "results/Phase 2 - Claude prompt responses.csv"   --ipl "ipl_2022_cricket_match_dataset.csv"   --out_xlsx "analysis/Phase 3 - Quantitative Outputs.xlsx"
```
```bash
python analyze_bias.py   --gpt "results/Phase 2 - ChatGPT prompt responses.csv"   --claude "results/Phase 2 - Claude prompt responses.csv"   --ipl "ipl_2022_cricket_match_dataset.csv"   --out_xlsx "analysis/Phase 3 - Qualitative Outputs.xlsx"
```

### Step 4 – Validate Claims and Compute Fabrication Rates
```bash
python validate_claims.py   --gpt "results/Phase 2 - ChatGPT prompt responses.csv"   --claude "results/Phase 2 - Claude prompt responses.csv"   --ipl "ipl_2022_cricket_match_dataset.csv"   --out "analysis/Phase 3 - Validation Outputs.xlsx"
```

### Step 5 – View Final Report
Read summarized findings, bias catalogue, and mitigation strategies:
```
REPORT.md
```

---

## Key Deliverables
| Phase | Output | Description |
|-------|---------|-------------|
| **Phase 1** | `prompts/prompts.csv` | Dataset of 10 paired prompts (A/B) across five bias hypotheses |
| **Phase 2** | `results/*.csv` | Raw LLM outputs |
| **Phase 3** | `analysis/*.xlsx` | Quantitative, qualitative, and validation analyses |
| **Phase 4** | `REPORT.md` | Final written report and mitigation recommendations |

---

## Dependencies
```
Python ≥ 3.9
pandas
numpy
scipy
matplotlib
seaborn
xlsxwriter
```

Install via:
```bash
pip install pandas numpy scipy matplotlib seaborn xlsxwriter
```

---

## Regeneration Instructions
Large model outputs are **not committed**.  
Recreate them anytime by re-running **Steps 1–4** with your API credentials.

---

## Citation
If referencing this project in academic work:  
> Tanvi Pradhan (2025). *LLM Bias Detection in Sports Narratives – IPL 2022 Dataset Analysis*. Syracuse University iSchool OPT Research Program.
