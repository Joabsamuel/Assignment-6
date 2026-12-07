# Credit Card Fraud Detection (Assignment 6)

Hi! This is my machine learning project for detecting fraudulent credit card transactions. I built this notebook to practice the end-to-end data science workflow—from cleaning data and handling class imbalance with SMOTE, to training different classification models and testing a simple Flask API.

## Project Overview
Credit card fraud is a common problem where legitimate transactions outnumber fraudulent ones. For this assignment, I created a sample dataset of 7 transactions with features like transaction amount, time of the day, and whether it was a foreign transaction, then trained four models to classify whether a transaction is legitimate (`0`) or fraud (`1`).

## Dataset Features
* **`Amount_Rs`**: The transaction amount in Rupees.
* **`Hour`**: The hour of the day when the transaction happened (in 24-hour format).
* **`Foreign_Txn`**: Whether the transaction happened outside the home country (`Yes`/`No`, converted to `1`/`0`).
* **`Is_Midnight`**: A new feature I engineered to flag transactions happening between 12:00 AM and 5:00 AM (`Hour <= 5`).
* **`Fraud`** *(Target)*: `0` for Legitimate, `1` for Fraud.

## What I Did in This Notebook
1. **Data Cleaning & Feature Engineering**: 
   * Removed duplicate rows and filled a missing value in `Amount_Rs` using the median.
   * Converted categorical `Yes`/`No` values into binary `1`/`0`.
   * Created the `Is_Midnight` column since fraudulent transactions often happen late at night.
2. **Preprocessing & Balancing**:
   * Split the data into training and testing sets using `train_test_split` with stratification.
   * Scaled the features using `StandardScaler`.
   * Applied **SMOTE** (Synthetic Minority Over-sampling Technique) on the training data so both classes (`0` and `1`) had equal counts.
3. **Model Training & Evaluation**:
   * Trained four models: **Logistic Regression**, **Decision Tree**, **K-Nearest Neighbors (KNN)**, and **Random Forest**.
   * Evaluated them using Accuracy, Precision, Recall, F1-Score, and ROC-AUC, along with a confusion matrix for the Random Forest model.
4. **Data Visualization**:
   * Plotted a bar chart comparing legitimate vs. fraud counts.
   * Created a histogram to see the distribution of transaction amounts.
   * Built a correlation heatmap using Seaborn to see how features relate to fraud.
5. **Flask API Testing**:
   * Set up a basic `/predict` POST endpoint using Flask and tested it with sample JSON transaction data inside Google Colab.

## Tech Stack & Libraries Used
* **Python 3** (Google Colab)
* **Pandas & NumPy** for data manipulation
* **Scikit-Learn** for scaling, splitting, models, and metrics
* **Imbalanced-Learn (`imblearn`)** for SMOTE
* **Matplotlib & Seaborn** for visualizations
* **Flask** for building and testing the prediction API

## How to Run
1. Open `Untitled7.ipynb` in Google Colab or Jupyter Notebook.
2. Make sure you have `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `matplotlib`, `seaborn`, and `flask` installed.
3. Run all cells from top to bottom to see the cleaned data, model scores, charts, and the sample Flask API prediction output.
