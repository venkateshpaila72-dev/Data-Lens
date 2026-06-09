# 🔍 DataLens
DataLens — An interactive ML analysis platform where you upload a dataset and explore data quality, visualizations, correlations, and model performance through a clean, user-controlled interface.

> An end-to-end interactive machine learning and data analysis app built with Streamlit.  
> Upload a dataset, explore it visually, train ML models, tune hyperparameters, and export a full report — all in one place.

---

## 📸 Preview

| Overview | Models | Report |
|----------|--------|--------|
| Column type pills, quality score, AI summary | 6 ML models with cross-validation | PDF & Excel export |

---

## 🚀 Features

### 📊 Explore
- **Overview** — shape, duplicates, quality score, column type pills, data quality checks, AI-generated summary
- **Missing Values** — per-column missing %, heatmap, imputation recommendations
- **EDA** — distributions, categorical frequency, skewness & kurtosis
- **Visualization** — bar, scatter, line, histogram, box, violin, pie, bubble, heatmap chart builder
- **Correlation** — Pearson & Spearman heatmaps, multicollinearity detection, scatter explorer
- **Outlier Detection** — IQR and Z-score methods with visualizations

### 🤖 Model
- **Feature Selection** — Random Forest importance + mutual information ranking
- **Models** — trains 6 models (Logistic Regression, Decision Tree, Random Forest, SVM, KNN, Gradient Boosting), cross-validation, confusion matrix, deep dive per model
- **Parameter Tuning** — GridSearchCV & RandomizedSearchCV with custom param grids

### 📤 Export
- **Report** — full PDF report with all stats & charts, or multi-sheet Excel workbook

### 🗂️ Multi-Dataset Support
- Upload two datasets and switch between them with one click from the sidebar
- Active dataset is highlighted — all pages update instantly

---

## 🛠️ Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-username/DataLens.git
cd DataLens

# 2. Create a virtual environment
python -m venv data_lens
source data_lens/bin/activate        # Windows: data_lens\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

---

## 📦 Requirements

```
streamlit
pandas
numpy
plotly
seaborn
scikit-learn
xgboost
fpdf2
openpyxl
scipy
statsmodels
```

> Full list in `requirements.txt`

---

## 📁 Project Structure

```
DataLens/
│
├── app.py                  # Main entry point, sidebar, routing, global CSS
│
├── modules/
│   ├── overview.py         # Dataset overview & AI summary
│   ├── missing_values.py   # Missing value analysis
│   ├── eda.py              # Exploratory data analysis
│   ├── visualization.py    # Custom chart builder
│   ├── correlation.py      # Correlation analysis
│   ├── outliers.py         # Outlier detection
│   ├── feature_selection.py# Feature importance
│   ├── models.py           # ML model training & evaluation
│   ├── tuning.py           # Hyperparameter tuning
│   └── report.py           # PDF & Excel export
│
├── utils/
│   └── helpers.py          # Shared utility functions
│
├── requirements.txt
└── README.md
```

---

## 📖 How to Use

1. **Upload a dataset** (CSV, Excel, or JSON) from the sidebar
2. Navigate through the **Analysis** sections in order — Overview → EDA → Missing Values → Outliers → Correlation
3. Go to **Feature Selection** to pick the most important columns
4. Open **Models** — select your target column, train all 6 models, compare results
5. Use **Parameter Tuning** to optimize your best model
6. Export everything from the **Report** page as PDF or Excel

---

## ⚙️ Supported File Formats

| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |

---

## 🧠 ML Models Included

| Model | Type |
|-------|------|
| Logistic Regression | Classification |
| Decision Tree | Classification / Regression |
| Random Forest | Classification / Regression |
| Support Vector Machine | Classification |
| K-Nearest Neighbors | Classification / Regression |
| Gradient Boosting | Classification / Regression |

---

## 🎨 Tech Stack

| Tool | Purpose |
|------|---------|
| [Streamlit](https://streamlit.io) | UI framework |
| [Pandas](https://pandas.pydata.org) | Data manipulation |
| [Scikit-learn](https://scikit-learn.org) | ML models & preprocessing |
| [Plotly](https://plotly.com) | Interactive charts |
| [FPDF](https://pyfpdf.readthedocs.io) | PDF generation |
| [OpenPyXL](https://openpyxl.readthedocs.io) | Excel export |

---

## 🙌 Acknowledgements

Built as a first ML project to learn end-to-end data analysis and machine learning workflows with Streamlit.

---

## 📄 License

MIT License — free to use, modify, and distribute.