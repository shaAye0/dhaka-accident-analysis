# 🚦 Dhaka Road Accident Analysis & Classification

A complete data science project analyzing **17,497 road accident records** from Dhaka, Bangladesh (2007–2021) — including EDA, feature engineering, and multi-class severity classification using 6 machine learning models.

---

## 📁 Project Structure

```
dhaka-accident-analysis/
│
├── data/
│   └── dhaka_accident_data_classification.csv   # Raw dataset (add yours here)
│
├── notebooks/
│   └── dhaka_accident_analysis.ipynb            # Main Colab notebook
│
├── outputs/
│   ├── model_results.csv                        # Model comparison table
│   ├── dhaka_accident_engineered.csv            # Dataset after feature engineering
│   └── plots/                                   # All saved charts (PNG)
│       ├── target_distribution.png
│       ├── accidents_per_year.png
│       ├── accidents_by_month.png
│       ├── heatmaps_features_vs_intensity.png
│       ├── intensity_by_year_stacked.png
│       ├── top_locations.png
│       ├── weather_lighting_pie.png
│       ├── model_comparison.png
│       ├── confusion_matrix_best.png
│       ├── feature_importance.png
│       ├── shap_importance.png
│       └── crossval_boxplot.png
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Overview

| Column | Type | Description |
|---|---|---|
| `ID` | int | Unique accident ID |
| `Year` | int | Year (2007–2021) |
| `Month` | str | Month name |
| `Location` | str | Accident location address |
| `Accident_Intensity` | str | **Target** — Death / Extensive Injury / Minor Injury / Vehicle Collision |
| `Junction` | str | Junction type (No Intersection, T-junction, 4-way, etc.) |
| `Traffic_Control` | str | Traffic control method |
| `Weather` | str | Rainy / Sunny / Foggy / Overcast |
| `Lighting` | str | Day / Night / Dusk / Dawn |

---

## 🔬 What the Notebook Does

1. **EDA** — Distribution analysis, temporal trends, location hotspots
2. **Feature Engineering** — Season mapping, cyclical month encoding, risk flags
3. **Visualization** — 10+ charts including heatmaps, stacked bars, and pie charts
4. **ML Classification** — 6 models trained with SMOTE balancing:
   - Logistic Regression
   - Decision Tree
   - K-Nearest Neighbors
   - Random Forest ⭐
   - Gradient Boosting
   - XGBoost ⭐
5. **Evaluation** — Confusion matrix, classification report, 5-fold cross-validation
6. **Explainability** — SHAP values for XGBoost

---

## 🚀 How to Run

### Option A — Google Colab (recommended)
1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Upload `dhaka_accident_analysis.ipynb`
3. Upload `dhaka_accident_data_classification.csv` to the Colab session
4. Run all cells (`Runtime → Run all`)

### Option B — Local (Jupyter)
```bash
git clone https://github.com/YOUR_USERNAME/dhaka-accident-analysis.git
cd dhaka-accident-analysis
pip install -r requirements.txt
jupyter notebook notebooks/dhaka_accident_analysis.ipynb
```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
shap
imbalanced-learn
```

---

## 📈 Sample Results

| Model | Accuracy | F1-Score |
|---|---|---|
| XGBoost | ~0.62 | ~0.61 |
| Random Forest | ~0.61 | ~0.60 |
| Gradient Boosting | ~0.59 | ~0.58 |
| Decision Tree | ~0.54 | ~0.53 |
| Logistic Regression | ~0.48 | ~0.47 |
| K-Nearest Neighbors | ~0.46 | ~0.45 |

> Actual results will vary. The moderate accuracy reflects the real-world complexity of accident severity prediction from categorical features alone.

---

## 💡 Key Insights

- **Rainy weather** and **uncontrolled junctions** are consistently associated with higher severity accidents
- **Night and dusk** conditions show elevated death rates
- **January** is the most accident-prone month
- The **Dhaka-Chittagong Road** and **Airport Road** corridors are high-risk zones

---

## 👤 Author

**Your Name**  
🎓 [Your Institution]  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com) | [GitHub](https://github.com/YOUR_USERNAME)

---

## 📄 License

MIT License — feel free to use and adapt with attribution.
