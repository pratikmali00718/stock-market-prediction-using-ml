import pandas as pd

class FeatureEngineer:
    def __init__(self, data):
        """
        data: pandas DataFrame containing 'Open', 'High', 'Low', 'Close', 'Volume'
        """
        self.data = data.copy()

    def add_technical_indicators(self):
        """
        Adds SMA, RSI, MACD, and Bollinger Bands using pandas.
        """
        print("Adding technical indicators...")
        
        # We need to make sure the data is sorted by date just in case
        self.data.sort_values('Date', inplace=True)
        
        # Moving Averages
        self.data['SMA_20'] = self.data['Close'].rolling(window=20).mean()
        self.data['SMA_50'] = self.data['Close'].rolling(window=50).mean()
        
        # RSI
        delta = self.data['Close'].diff()
        gain = delta.clip(lower=0)
        loss = -1 * delta.clip(upper=0)
        avg_gain = gain.ewm(com=13, adjust=False).mean()
        avg_loss = loss.ewm(com=13, adjust=False).mean()
        rs = avg_gain / avg_loss
        self.data['RSI_14'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = self.data['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = self.data['Close'].ewm(span=26, adjust=False).mean()
        self.data['MACD_12_26_9'] = ema_12 - ema_26
        
        # Bollinger Bands
        std_20 = self.data['Close'].rolling(window=20).std()
        self.data['BBL_20_2.0'] = self.data['SMA_20'] - 2 * std_20
        self.data['BBU_20_2.0'] = self.data['SMA_20'] + 2 * std_20
        
        return self.data

    def create_labels(self):
        """
        Creates target labels for prediction.
        1 if next day's close is higher than today's close, else 0
        """
        print("Creating target labels...")
        # Shift close price by -1 to get next day's price
        self.data['Next_Close'] = self.data['Close'].shift(-1)
        self.data['Target'] = (self.data['Next_Close'] > self.data['Close']).astype(int)
        
        # Drop the last row since it won't have a Next_Close
        self.data.dropna(inplace=True)
        return self.data

    def process_features(self):
        self.add_technical_indicators()
        self.create_labels()
        return self.data

if __name__ == "__main__":
    from data_collector import DataCollector
    from config import DEFAULT_TICKER, START_DATE, END_DATE
    
    collector = DataCollector(DEFAULT_TICKER, START_DATE, END_DATE)
    raw_data = collector.fetch_all_data()
    
    engineer = FeatureEngineer(raw_data)
    processed_data = engineer.process_features()
    print(processed_data[['Date', 'Close', 'SMA_20', 'RSI_14', 'Target']].tail())
