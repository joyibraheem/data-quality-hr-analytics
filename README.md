# Data Quality & HR Analytics Suite

[![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Two complementary tracks in one portfolio-friendly bundle:

| Track | Folder | What it demonstrates |
|--------|--------|----------------------|
| **Interactive QA** | `Data _Quality_Assurance/` | Streamlit app for cleaning, exploration, and quick modeling |
| **Analytics pipeline** | `project QA/` | Scripted EDA + feature engineering + modeling on HR attrition-style data; Jupyter notebook |

Use this as **one monorepo** or split into two GitHub repos (see below).

## Track A — Streamlit data QA (`Data _Quality_Assurance/`)

```bash
cd "Data _Quality_Assurance"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlitQA.py
```

## Track B — Scripts & notebook (`project QA/`)

```bash
cd "project QA"
pip install pandas matplotlib seaborn scikit-learn jupyter
python script.py
# or
jupyter notebook test.ipynb
```

The sample CSV (`Emp_attrition_csv.csv`) is large; for GitHub, consider **Git LFS** or document “download from Kaggle / use your own CSV” and add the filename to `.gitignore`.

> **Cleanup:** `project QA/main.c` is an incomplete stub—not part of the Python workflow. Remove it from the repo or finish it before publishing.

## GitHub options

**Option 1 — Monorepo (this folder)**  
- **Suggested repo name:** `data-quality-hr-analytics`  
- **Description:** *Streamlit data-quality workbench plus Python/Jupyter HR attrition analytics (EDA, features, classification).*

**Option 2 — Split repos**  
1. `streamlit-data-quality-app` — only `Data _Quality_Assurance/`  
2. `hr-attrition-eda-ml` — only `project QA/` (Notebook + script + data policy)

**Topics:** `data-quality`, `streamlit`, `pandas`, `scikit-learn`, `eda`, `human-resources-analytics`, `jupyter`

## Documentation assets

- `Documentation PDF project QA (1).pdf` / `Presentation Project QA.pdf` — Keep **source** PDFs out of git if they are huge; prefer linking from README or hosting on Drive/Notion for recruiters.

## Screenshots & media (recommended)

- Streamlit: **upload**, **missing values**, **model accuracy** panels  
- Notebook: **one polished chart** (e.g. income distribution or confusion matrix) exported as PNG into `docs/images/`  
- Optional: **architecture diagram** (data → clean → features → model)

## License

MIT recommended.

---

*LinkedIn one-liner:* **“Shipped a Streamlit data-quality app and a Python/Jupyter HR analytics pipeline with full EDA and ML baselines.”**
