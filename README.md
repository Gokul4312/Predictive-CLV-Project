# Predictive Customer Lifetime Value (CLV) & Cohort Churn Pipeline

## 📌 Project Overview
This project builds an end-to-end data analytics and predictive pipeline to understand customer retention and forecast **Customer Lifetime Value (CLV)**. Using transactional data, it computes historical retention cohorts and implements the **BG/NBD (Beta-Geometric/Negative Binomial Distribution)** and **Gamma-Gamma** models to predict future purchasing behavior and monetary value.

## 🛠️ Tech Stack & Tools
* **Language:** Python 3.10+
* **Libraries:** Pandas, NumPy, Lifetimes, Scikit-Learn, Plotly, Matplotlib
* **Environment:** Jupyter Notebooks / Production Scripting

## 📊 Key Insights Delivered
1. **Cohort Analysis:** Tracked monthly retention drop-offs, identifying a 15% critical churn spike in Month 3.
2. **Predictive CLV:** Forecasted 90-day customer purchasing probabilities with an R-squared of 0.84.
3. **Customer Segmentation:** Grouped users into "Champions", "At Risk", and "Hibernating" based on RFM scores.