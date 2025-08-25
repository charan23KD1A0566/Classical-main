import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from datetime import datetime


class ModelTrainer:
    def __init__(self, data=None):
        self.data = data
        self.features = None
        self.feature_names = None
        self.models = {}

    def prepare_data(self, threshold: float = 0.05):
        """
        Prepare dataset for training.
        Generates Target column from Close prices if missing.
        """
        if "Target" not in self.data.columns:
            if "Close" in self.data.columns:
                print("⚠️ No 'Target' column found — generating one from 'Close' price.")
                self.data["Target"] = (self.data["Close"].shift(-1) > self.data["Close"]).apply(
                    lambda x: "UP" if x else "DOWN"
                )
            else:
                raise KeyError("❌ Neither 'Target' nor 'Close' column found. Cannot generate labels.")

        features = self.data.drop(columns=["Target"])
        labels = self.data["Target"].apply(lambda x: 1 if x == "UP" else 0).values

        print(f"Prepared dataset: {len(labels)} samples, {features.shape[1]} features")
        print(f"Label distribution: {(labels == 1).sum()} UP, {(labels == 0).sum()} DOWN")

        return features.values, labels, features.columns.tolist()

    def train_models(self, features, labels):
        """
        Train classical ML models (RandomForest, LogisticRegression).
        Returns accuracy scores and stores models.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )

        results = {}

        # Random Forest
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        acc_rf = accuracy_score(y_test, y_pred_rf)

        results["RandomForest"] = {"metrics": {"accuracy": acc_rf}}
        self.models["RandomForest"] = rf

        # Logistic Regression
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X_train, y_train)
        y_pred_lr = lr.predict(X_test)
        acc_lr = accuracy_score(y_test, y_pred_lr)

        results["LogisticRegression"] = {"metrics": {"accuracy": acc_lr}}
        self.models["LogisticRegression"] = lr

        return results

    def predict_latest(self, threshold: float = 0.5):
        """
        Predict latest sample using RandomForest and apply threshold.
        Returns dictionary with prediction, confidence, probabilities, and timestamp.
        """
        if not self.models:
            raise ValueError("❌ No models trained. Please train models before prediction.")

        latest_features = self.data.drop(columns=["Target"]).iloc[-1].values.reshape(1, -1)
        model = self.models["RandomForest"]
        probs = model.predict_proba(latest_features)[0]

        pred = 1 if probs[1] >= threshold else 0

        return {
            "model": "RandomForest",
            "prediction": "UP" if pred == 1 else "DOWN",
            "confidence": probs[1] if pred == 1 else probs[0],
            "probabilities": {"DOWN": probs[0], "UP": probs[1]},
            "threshold": threshold,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
