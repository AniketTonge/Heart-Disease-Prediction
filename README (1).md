# Heart Disease Prediction

A machine learning project that predicts heart disease from 13 clinical attributes. It includes a Jupyter notebook for analysis and model comparison, and a Streamlit web app that uses a Random Forest model.

> **Disclaimer:** This project is for educational purposes only. It is not a medical diagnostic tool.

> **Known issue:** In this copy of `heart.csv`, `target = 1` appears to mean **no disease**, but `app.py` reports it as "Heart disease detected". Several input labels in the app also don't match the data's codes. Do not rely on the app's results until this is fixed (see [Data notes](#data-notes)).

## Project Structure

| File | Description |
|---|---|
| `Heart_Disease_Prediction.ipynb` | Data exploration, visualization, preprocessing and model comparison |
| `app.py` | Streamlit app for entering patient details and getting a prediction |
| `heart.csv` | Dataset (303 rows, 13 features and 1 target) |
| `requirements.txt` | Python dependencies for the app |

## Installation

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

To run the notebook, also install:

```bash
pip install notebook numpy matplotlib seaborn
```

## Usage

Run the web app:

```bash
streamlit run app.py
```

Then open http://localhost:8501. The model is trained from `heart.csv` when the app first loads.

Run the notebook:

```bash
jupyter notebook Heart_Disease_Prediction.ipynb
```

## Method

1. Explore the data (summary statistics, histograms, class balance, correlation heatmap).
2. One-hot encode `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca` and `thal`.
3. Standardize `age`, `trestbps`, `chol`, `thalach` and `oldpeak`.
4. Compare three classifiers using cross-validation.

## Results

Accuracy as saved in the notebook:

| Model | Setting | Cross-validation | Accuracy |
|---|---|---|---|
| K-Nearest Neighbors | `n_neighbors=12` | 10-fold | 85.07% |
| Random Forest | `n_estimators=90` | 5-fold | 83.82% |
| Decision Tree | `max_depth=3` | 10-fold | 78.77% |

The app uses Random Forest, although KNN scored slightly higher. The fold counts differ, so the scores are not a strict like-for-like comparison. Results can vary between runs where no random seed is set.

The scaler is fitted on the full dataset before cross-validation, and hyperparameters are chosen using the same folds that report accuracy, so these figures may be optimistic.

## Data Notes

The data comes from the Cleveland subset of the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), in a re-coded version. The codes below were inferred by comparing sample rows with the UCI-style values, so verify them against your data source.

| Column | Meaning | Codes in this file |
|---|---|---|
| `age` | Age in years | |
| `sex` | Sex | 0 = female, 1 = male |
| `cp` | Chest pain type | 0 = asymptomatic, 1 = atypical angina, 2 = non-anginal, 3 = typical angina |
| `trestbps` | Resting blood pressure (mm Hg) | |
| `chol` | Serum cholesterol (mg/dl) | |
| `fbs` | Fasting blood sugar > 120 mg/dl | 0 = no, 1 = yes |
| `restecg` | Resting ECG | 0 = left ventricular hypertrophy, 1 = normal, 2 = ST-T abnormality |
| `thalach` | Maximum heart rate achieved | |
| `exang` | Exercise-induced angina | 0 = no, 1 = yes |
| `oldpeak` | ST depression induced by exercise | |
| `slope` | Slope of peak exercise ST segment | 0 = downsloping, 1 = flat, 2 = upsloping |
| `ca` | Major vessels colored by fluoroscopy | 0–3 (4 likely marks a missing value) |
| `thal` | Thalassemia test result | 1 = fixed defect, 2 = normal, 3 = reversible defect (0 likely marks a missing value) |
| `target` | Diagnosis | 0 = disease, 1 = no disease |

## Future Improvements

- Correct the target and category labels in `app.py`.
- Use a scikit-learn `Pipeline` with a separate test set.
- Report recall, precision and ROC-AUC, not only accuracy.
- Pin dependency versions.
