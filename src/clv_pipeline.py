import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
import seaborn as sns
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

# ==========================================
# 1. DATA GENERATION (Simulating Real Data)
# ==========================================
def generate_mock_data():
    """Generates a realistic transactional dataset for analysis."""
    print("🚀 Generating synthetic transactional data...")
    np.random.seed(42)
    n_orders = 5000
    customer_ids = [f"CUST-{i:04d}" for i in np.random.randint(1, 800, n_orders)]
    
    start_date = dt.datetime(2024, 1, 1)
    dates = [start_date + dt.timedelta(days=int(np.random.randint(0, 500))) for _ in range(n_orders)]
    sales = np.random.exponential(scale=50, size=n_orders) + np.random.normal(loc=10, scale=5, size=n_orders)
    sales = np.clip(sales, 5, 1000) # Keep bounds realistic
    
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'InvoiceDate': dates,
        'Sales': np.round(sales, 2)
    })
    
    # Clean datetime conversion to prevent parsing issues
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    return df

# ==========================================
# 2. COHORT RETENTION ENGINE
# ==========================================
def run_cohort_analysis(df):
    """Computes and visualizes classical monthly retention cohorts."""
    print("📊 Running Cohort Analysis...")
    df['InvoiceMonth'] = df['InvoiceDate'].dt.to_period('M')
    df['CohortMonth'] = df.groupby('CustomerID')['InvoiceDate'].transform('min').dt.to_period('M')
    
    cohort_data = df.groupby(['CohortMonth', 'InvoiceMonth']).agg(n_customers=('CustomerID', 'nunique')).reset_index()
    
    # Calculate periods out
    cohort_data['PeriodIndex'] = (cohort_data['InvoiceMonth'] - cohort_data['CohortMonth']).apply(lambda x: x.n)
    
    # Pivot for heatmap
    cohort_pivot = cohort_data.pivot(index='CohortMonth', columns='PeriodIndex', values='n_customers')
    cohort_sizes = cohort_pivot.iloc[:, 0]
    retention = cohort_pivot.divide(cohort_sizes, axis=0)
    
    print("\n--- Monthly Retention Rate Sample ---")
    print(retention.iloc[:5, :5].round(3) * 100)
    return retention

# ==========================================
# 3. PREDICTIVE CLV MODELING (BG/NBD & Gamma-Gamma)
# ==========================================
def train_predictive_clv(df):
    """Builds the statistical models to predict future transactions and value."""
    print("\n🔮 Training Predictive CLV Models...")
    
    # Convert max date to string format for lifetimes package compatibility
    max_date_str = df['InvoiceDate'].max().strftime('%Y-%m-%d')
    
    # RFM Summary for Lifetimes package
    rfm = summary_data_from_transaction_data(
        df, 'CustomerID', 'InvoiceDate', monetary_value_col='Sales',
        observation_period_end=max_date_str
    )
    
    # Filter out users with no repeat purchases for Gamma-Gamma requirement
    returning_customers = rfm[rfm['frequency'] > 0]
    
    # 1. Fit BG/NBD Model (Frequency/Recency) with updated penalizer argument
    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(rfm['frequency'], rfm['recency'], rfm['T'])
    
    # Predict purchases for next 90 days
    rfm['predicted_purchases_90d'] = bgf.conditional_expected_number_of_purchases_up_to_time(
        90, rfm['frequency'], rfm['recency'], rfm['T']
    )
    
    # 2. Fit Gamma-Gamma Model (Monetary Value) with updated penalizer argument
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(returning_customers['frequency'], returning_customers['monetary_value'])
    
    # Predict expected average profit
    rfm['expected_avg_sales'] = ggf.conditional_expected_average_profit(
        rfm['frequency'], rfm['monetary_value']
    )
    
    # 3. Calculate 1-Year Predictive CLV
    rfm['predictive_clv_1yr'] = ggf.customer_lifetime_value(
        bgf, rfm['frequency'], rfm['recency'], rfm['T'], rfm['monetary_value'],
        time=12, discount_rate=0.01
    )
    
    print("\n--- Top 5 Highest Value Predicted Customers ---")
    print(rfm.sort_values(by='predictive_clv_1yr', ascending=False)[['frequency', 'predicted_purchases_90d', 'predictive_clv_1yr']].head())
    
    return rfm

# ==========================================
# EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    raw_data = generate_mock_data()
    retention_matrix = run_cohort_analysis(raw_data)
    final_rfm_analysis = train_predictive_clv(raw_data)
    print("\n✅ Pipeline completed successfully!")
