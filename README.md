# Reproducibility Package: Bridging the Methodological Quality Assessment Gap in Academic Engineering Theses

This repository contains the anonymized empirical dataset, psychometric rubric specifications, and reproducible Python scripts supporting the manuscript:

> **Bridging the Methodological Quality Assessment Gap in Academic Engineering Theses: A Multi-Agent Deliberative Evaluation Model**

*(Note: Author and institutional identifiers have been removed from the dataset and documentation to comply with double-anonymized peer review.)*

## Repository Structure

```text
repo_github_eswa_oe1/
├── data/
│   ├── oe1_methodological_quality_scores_anonymized.csv   # Paired vigesimal scores (0–20) for N = 34 theses (T01–T34)
│   ├── oe1_19_dimensions_monolithic.csv                   # 19-dimension compliance matrix (Monolithic Single-Judge ToT)
│   ├── oe1_19_dimensions_sequential.csv                   # 19-dimension compliance matrix (Sequential Multi-Agent Protocol)
│   ├── oe1_19_dimensions_hierarchical.csv                 # 19-dimension compliance matrix (Hierarchical Multi-Agent Protocol)
│   └── oe1_19_dimensions_network.csv                      # 19-dimension compliance matrix (Network Collegiate Deliberation)
├── instruments/
│   └── rubric_125_items_summary.md                        # 125-item, 19-dimension rubric structure and scoring rules
├── scripts/
│   ├── reproduce_oe1_analysis.py                          # Full statistical verification & 300-DPI figure generator
│   └── Reproduce_OE1_ESWA_Colab.ipynb                     # One-click Google Colab notebook
├── figures/
│   ├── Figure_1_Normality_QQ_Plots.png                    # Shapiro-Wilk Q-Q plots (300 DPI)
│   ├── Figure_2_Wilcoxon_Methodological_Quality.png       # Boxplot & Wilcoxon contrast (300 DPI)
│   └── Figure_3_19_Dimensions_Compliance_Profile.png      # 19-dimension methodological profile (300 DPI)
└── requirements.txt
```

## Quick Reproduction

```bash
pip install -r requirements.txt
python scripts/reproduce_oe1_analysis.py
```

Running the script reproduces all descriptive statistics, Cronbach's alpha (`0.928`), ICC (`0.9472` consistency / `0.8678` agreement), Shapiro-Wilk normality tests, Levene's test (`F = 0.0330, p = 0.9919`), Friedman omnibus test (`chi2 = 54.50, p = 8.78e-12`), paired Wilcoxon Signed-Rank tests (`W = 0.0, p = 3.63e-7, r = 0.8723` for Network Collegiate Deliberation vs. Monolithic ToT), and all three publication figures at 300 DPI.

## Experimental Configuration
- **Foundation Model:** DeepSeek-V3 API (`temperature = 0.0`, *ceteris paribus* across all four evaluation protocols).
- **Corpus:** `N = 34` undergraduate engineering theses (`T01`–`T34`, fully anonymized).
- **Rubric:** 125 binary items across 19 methodological quality dimensions (Aiken's *V* = 0.96, *p* < 0.05).
