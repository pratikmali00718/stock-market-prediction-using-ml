import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from data_collector import DataCollector
from feature_engineer import FeatureEngineer
from models import ModelTrainer
from backtester import Backtester
import config

st.set_page_config(page_title="Stock Prediction & Trading Platform", layout="wide")

st.title("📈 End-to-End Stock Market Prediction & Trading Platform")
st.markdown("""
This platform uses machine learning (Decision Trees, Random Forest, Logistic Regression) 
and alternative data (Sentiment Analysis) to predict stock movements and simulate trading.
""")

# Sidebar settings
st.sidebar.header("Settings")
ticker = st.sidebar.text_input("Ticker Symbol", value=config.DEFAULT_TICKER)
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime(config.START_DATE))
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime(config.END_DATE))
selected_model = st.sidebar.selectbox("Select Model for Backtesting", ["Decision Tree", "Random Forest", "Logistic Regression"])

if st.sidebar.button("Run Pipeline"):
    with st.spinner("Fetching data and generating features..."):
        # 1. Data Collection
        collector = DataCollector(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
        raw_data = collector.fetch_all_data()
        
        # 2. Feature Engineering
        engineer = FeatureEngineer(raw_data)
        processed_data = engineer.process_features()
        
        st.subheader("Data & Features Snippet")
        st.dataframe(processed_data.tail())

    with st.spinner("Training Models..."):
        # 3. Modeling
        features = config.TECHNICAL_INDICATORS + ["Sentiment_Score"]
        trainer = ModelTrainer(processed_data, features, "Target")
        results = trainer.train_and_evaluate()
        
        st.subheader("Model Evaluation Metrics")
        results_df = pd.DataFrame(results).T
        st.dataframe(results_df.style.highlight_max(axis=0))

    with st.spinner(f"Running Backtest for {selected_model}..."):
        # 4. Backtesting
        test_preds_df = trainer.get_test_predictions(selected_model)
        test_data_with_close = pd.merge(test_preds_df, processed_data[['Date', 'Close']], on='Date', how='left')
        
        backtester = Backtester(test_data_with_close, test_data_with_close['Predicted'])
        bt_data, bt_return = backtester.run_backtest()
        
        st.subheader("Backtest Results")
        st.metric(label=f"Total Return ({selected_model})", value=f"{bt_return:.2f}%")
        
        # 5. Visualization
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt_data['Date'], y=bt_data['Portfolio_Value'], mode='lines', name='Portfolio Value'))
        fig.update_layout(title="Portfolio Value Over Time (Test Set)", xaxis_title="Date", yaxis_title="Value ($)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Prediction vs Actual (Snippet)")
        st.dataframe(bt_data[['Date', 'Close', 'Actual', 'Predicted', 'Portfolio_Value']].tail(10))

else:
    st.info("Configure settings in the sidebar and click 'Run Pipeline' to start.")
