import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from config import TEST_SIZE, RANDOM_STATE

class ModelTrainer:
    def __init__(self, data, features, target):
        self.data = data
        self.features = features
        self.target = target
        
        # We need to split time series data without shuffling
        X = self.data[self.features]
        y = self.data[self.target]
        
        # Simple train-test split (in real scenarios, use TimeSeriesSplit)
        split_idx = int(len(X) * (1 - TEST_SIZE))
        self.X_train, self.X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        self.y_train, self.y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        self.test_dates = self.data['Date'].iloc[split_idx:]
        
        self.models = {
            "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
            "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100, max_depth=5),
            "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
        }
        
        self.predictions = {}
        self.results = {}

    def train_and_evaluate(self):
        print("Training models...")
        for name, model in self.models.items():
            # Train
            model.fit(self.X_train, self.y_train)
            
            # Predict
            y_pred = model.predict(self.X_test)
            self.predictions[name] = y_pred
            
            # Evaluate
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred, zero_division=0)
            rec = recall_score(self.y_test, y_pred, zero_division=0)
            
            self.results[name] = {
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec
            }
            print(f"{name} -> Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")
            
        return self.results

    def get_test_predictions(self, model_name="Decision Tree"):
        """
        Returns a dataframe with actual vs predicted values for backtesting.
        """
        if model_name not in self.predictions:
            raise ValueError(f"Model {model_name} not found or not trained.")
        
        results_df = pd.DataFrame({
            'Date': self.test_dates,
            'Actual': self.y_test,
            'Predicted': self.predictions[model_name]
        })
        return results_df

if __name__ == "__main__":
    from data_collector import DataCollector
    from feature_engineer import FeatureEngineer
    from config import DEFAULT_TICKER, START_DATE, END_DATE
    
    collector = DataCollector(DEFAULT_TICKER, START_DATE, END_DATE)
    raw_data = collector.fetch_all_data()
    
    engineer = FeatureEngineer(raw_data)
    processed_data = engineer.process_features()
    
    # Define features to use
    features = ["SMA_20", "SMA_50", "RSI_14", "MACD_12_26_9", "BBL_20_2.0", "BBU_20_2.0", "Sentiment_Score"]
    
    trainer = ModelTrainer(processed_data, features, "Target")
    results = trainer.train_and_evaluate()
