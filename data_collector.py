import yfinance as yf
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import datetime

class DataCollector:
    def __init__(self, ticker, start_date, end_date):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.analyzer = SentimentIntensityAnalyzer()

    def fetch_market_data(self):
        """
        Fetches historical OHLCV data using yfinance.
        """
        print(f"Fetching market data for {self.ticker}...")
        df = yf.download(self.ticker, start=self.start_date, end=self.end_date)
        # Flatten MultiIndex columns if necessary (yfinance sometimes returns them)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.reset_index(inplace=True)
        return df

    def get_mock_sentiment_data(self, dates):
        """
        Generates mock sentiment data for the given dates to simulate NLP analysis 
        from News/Twitter/Reddit.
        In production, you would query NewsAPI, Twitter API, or Reddit (PRAW).
        """
        import numpy as np
        print("Generating mock sentiment data...")
        np.random.seed(42)
        # Simulate sentiment scores between -1 (negative) and 1 (positive)
        sentiments = np.random.uniform(-1, 1, size=len(dates))
        
        # We can simulate evaluating text with VADER
        # sample_text = "Apple reports strong earnings, stock price expected to surge."
        # score = self.analyzer.polarity_scores(sample_text)['compound']
        
        df_sentiment = pd.DataFrame({'Date': dates, 'Sentiment_Score': sentiments})
        return df_sentiment

    def fetch_all_data(self):
        """
        Fetches both market data and alternative data (sentiment).
        """
        market_data = self.fetch_market_data()
        sentiment_data = self.get_mock_sentiment_data(market_data['Date'])
        
        # Merge datasets on Date
        combined_data = pd.merge(market_data, sentiment_data, on='Date', how='left')
        return combined_data

if __name__ == "__main__":
    from config import DEFAULT_TICKER, START_DATE, END_DATE
    collector = DataCollector(DEFAULT_TICKER, START_DATE, END_DATE)
    data = collector.fetch_all_data()
    print(data.head())
