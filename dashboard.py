import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Dashboard Brazilian E-Commerce", layout="wide")

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    BASE_DIR = os.path.dirname(__file__)
    DATA_PATH = os.path.join(BASE_DIR, "..", "data")

    orders = pd.read_csv(os.path.join(DATA_PATH, "orders_dataset.csv"))
    order_items = pd.read_csv(os.path.join(DATA_PATH, "order_items_dataset.csv"))
    products = pd.read_csv(os.path.join(DATA_PATH, "products_dataset.csv"))

    orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'])

    merged = pd.merge(orders, order_items, on='order_id')

    merged['revenue'] = merged['price'] + merged['freight_value']

    return merged


merged_df = load_data()

# Buat filter
st.sidebar.header("Filter Data")

min_date = merged_df['order_purchase_timestamp'].min()
max_date = merged_df['order_purchase_timestamp'].max()

date_range = st.sidebar.date_input(
    "Pilih Rentang Tanggal",
    [min_date, max_date]
)

filtered_df = merged_df[
    (merged_df['order_purchase_timestamp'] >= pd.to_datetime(date_range[0])) &
    (merged_df['order_purchase_timestamp'] <= pd.to_datetime(date_range[1]))
]

# Data bulanan dari filter
filtered_df['order_month'] = filtered_df['order_purchase_timestamp'].dt.to_period('M')

monthly_orders = filtered_df.groupby('order_month').agg({
    'order_id': 'nunique',
    'revenue': 'sum'
}).reset_index()

monthly_orders['order_month'] = monthly_orders['order_month'].astype(str)

# =========================
# JUDUL
# =========================
st.title("Dashboard Analisis Brazilian E-Commerce Olist")

# =========================
# METRIKS
# =========================
st.subheader("📊 Ringkasan")

col1, col2 = st.columns(2)

col1.metric("Total Revenue", f"{filtered_df['revenue'].sum():,.0f}")
col2.metric("Total Orders", f"{filtered_df['order_id'].nunique():,}")

st.markdown("---")

# =========================
# GRAFIK
# =========================
if filtered_df.empty:
    st.warning("Tidak ada data pada rentang tanggal ini.")
    st.stop()

col1, col2 = st.columns(2)

# Tren pendapatan 
with col1:
    st.subheader("📈 Tren Revenue")
    fig, ax = plt.subplots()
    ax.plot(monthly_orders['order_month'], monthly_orders['revenue'])
    plt.xticks(rotation=45)
    st.pyplot(fig)

# RFM sama segmentasi
with col2:
    st.subheader("👥 Segmentasi RFM")

    rfm_df = filtered_df[filtered_df['order_status'] == 'delivered'].copy()

    if rfm_df.empty:
        st.warning("Data kosong setelah filter.")
    else:
        snapshot_date = rfm_df['order_purchase_timestamp'].max() + pd.Timedelta(days=1)

        rfm = rfm_df.groupby('customer_id').agg({
            'order_purchase_timestamp': lambda x: (snapshot_date - x.max()).days,
            'order_id': 'nunique',
            'revenue': 'sum'
        }).reset_index()

        rfm.columns = ['customer_id', 'Recency', 'Frequency', 'Monetary']

        rfm = rfm.dropna()

        if len(rfm) < 5:
            st.warning("Data tidak cukup untuk segmentasi RFM.")
        else:
            # Skor
            rfm['R_score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1], duplicates='drop')
            rfm['F_score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4], duplicates='drop')
            rfm['M_score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4], duplicates='drop')

            rfm[['R_score','F_score','M_score']] = rfm[['R_score','F_score','M_score']].astype(float)

            rfm = rfm.dropna()

            # Segmentasi
            def segment_customer(row):
                if row['R_score'] == 4 and row['F_score'] >= 3 and row['M_score'] >= 3:
                    return 'Loyal Customer'
                elif row['R_score'] >= 3 and row['F_score'] >= 2:
                    return 'Potential Customer'
                elif row['R_score'] <= 2 and row['F_score'] >= 2:
                    return 'At Risk Customer'
                else:
                    return 'Low Value Customer'

            rfm['segment'] = rfm.apply(segment_customer, axis=1)

            segment_count = rfm['segment'].value_counts()

            if segment_count.empty:
                st.warning("Segmentasi tidak tersedia untuk filter ini.")
            else:
                fig2, ax2 = plt.subplots()
                segment_count.plot(kind='bar', ax=ax2)
                plt.xticks(rotation=45)
                st.pyplot(fig2)