import pandas as pd
import numpy as np

class Backtester:
    def __init__(self, test_data, predictions, initial_capital=10000.0):
        """
        test_data: DataFrame containing 'Date', 'Close' for the test period
        predictions: Array-like of 1s (Buy) and 0s (Sell)
        initial_capital: Starting cash
        """
        self.data = test_data.copy()
        self.data['Prediction'] = predictions
        self.initial_capital = initial_capital
        
    def run_backtest(self):
        print("Running backtest...")
        cash = self.initial_capital
        position = 0 # Number of shares
        portfolio_values = []
        
        for idx, row in self.data.iterrows():
            price = row['Close']
            pred = row['Prediction']
            
            # Simple Strategy:
            # If prediction is 1 (Up) and we have cash, Buy
            if pred == 1 and cash >= price:
                shares_to_buy = cash // price
                position += shares_to_buy
                cash -= shares_to_buy * price
                
            # If prediction is 0 (Down) and we have shares, Sell
            elif pred == 0 and position > 0:
                cash += position * price
                position = 0
                
            # Record daily portfolio value
            current_value = cash + (position * price)
            portfolio_values.append(current_value)
            
        self.data['Portfolio_Value'] = portfolio_values
        
        # Calculate Returns
        final_value = self.data['Portfolio_Value'].iloc[-1]
        total_return = ((final_value - self.initial_capital) / self.initial_capital) * 100
        
        print(f"Initial Capital: ${self.initial_capital:.2f}")
        print(f"Final Value: ${final_value:.2f}")
        print(f"Total Return: {total_return:.2f}%")
        
        return self.data, total_return

if __name__ == "__main__":
    from data_collector import DataCollector
    from feature_engineer import FeatureEngineer
    from models import ModelTrainer
    from config import DEFAULT_TICKER, START_DATE, END_DATE
    
    collector = DataCollector(DEFAULT_TICKER, START_DATE, END_DATE)
    raw_data = collector.fetch_all_data()
    
    engineer = FeatureEngineer(raw_data)
    processed_data = engineer.process_features()
    
    features = ["SMA_20", "SMA_50", "RSI_14", "MACD_12_26_9", "BBL_20_2.0", "BBU_20_2.0", "Sentiment_Score"]
    trainer = ModelTrainer(processed_data, features, "Target")
    trainer.train_and_evaluate()
    
    # Get test data predictions for Decision Tree
    test_preds_df = trainer.get_test_predictions("Decision Tree")
    
    # Need to merge Close prices back to test_preds_df for backtesting
    test_data_with_close = pd.merge(test_preds_df, processed_data[['Date', 'Close']], on='Date', how='left')
    
    backtester = Backtester(test_data_with_close, test_data_with_close['Predicted'])
    bt_data, bt_return = backtester.run_backtest()
