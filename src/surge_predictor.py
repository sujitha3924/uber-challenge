import joblib
import pandas as pd

class SurgePredictor:
    def __init__(self, model_path: str = "models/surge_predictor_rf.pkl"):
        """
        Load a pre-trained surge prediction model.
        """
        self.model = joblib.load(model_path)

    def predict(self, hour: int, city_id: int, weather: int = 0,
                cancellation_rate_pct: float = 0.0, avg_predicted_eph: float = 0.0) -> float:
        """
        Predict surge multiplier given features.
        
        Parameters
        ----------
        hour : int
            Hour of the day (0–23)
        city_id : int
            City identifier
        weather : int
            Encoded weather condition (0=clear, 1=rain, 2=snow)
        cancellation_rate_pct : float
            Average cancellation rate (%) for the city
        avg_predicted_eph : float
            Avg predicted earnings per hour for the city from heatmap
        """

        # Create a DataFrame with the exact feature names used in training
        X = pd.DataFrame([{
            "hour": hour,
            "city_id": city_id,
            "weather": weather,
            "cancellation_rate_pct": cancellation_rate_pct,
            "avg_predicted_eph": avg_predicted_eph
        }])

        # Reorder columns to match model training
        if hasattr(self.model, "feature_names_in_"):
            X = X[self.model.feature_names_in_]

        # Predict surge multiplier
        pred = self.model.predict(X)[0]
        return float(pred)


