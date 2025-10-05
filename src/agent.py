"""
Smart Earner AI Agent - Integrated with Surge Prediction Model
Uses Hugging Face (Flan-T5) for reasoning with dynamic surge data.
"""

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import joblib
import traceback
import requests

class SmartEarnerAgentAI:
    """
    AI-powered assistant using direct Hugging Face API.
    Dynamically incorporates real surge predictions.
    """

    def __init__(self, model_path="models/surge_predictor_rf.pkl"):
        load_dotenv()
        self.hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not self.hf_token:
            raise ValueError("Missing HUGGINGFACEHUB_API_TOKEN in .env")

        # Load Random Forest surge model
        try:
            self.surge_model = joblib.load(model_path)
            print("Surge prediction model loaded.")
        except Exception as e:
            raise RuntimeError(f"Failed to load surge model: {e}")

        # Use direct API instead of LangChain to avoid StopIteration error
        self.api_url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.1"
        self.headers = {"Authorization": f"Bearer {self.hf_token}"}
        print("Hugging Face API initialized.")

    def _call_hf_api(self, prompt: str) -> str:
        """Direct API call to Hugging Face."""
        try:
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": 250,
                    "temperature": 0.7,
                    "top_p": 0.9
                }
            }
            
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", "").strip()
                elif isinstance(result, dict):
                    return result.get("generated_text", "").strip()
            else:
                print(f"API Error: {response.status_code} - {response.text}")
                return ""
                
        except Exception as e:
            print(f"API call failed: {e}")
            return ""

    def _generate_hourly_forecast(self, city_id: int, weather: int, cancellation_rate_pct: float, avg_eph: float):
        """Generate surge forecast for next 24 hours using the Random Forest model."""
        hours = np.arange(0, 24)
        features = pd.DataFrame({
            "hour": hours,
            "city_id": [city_id] * 24,
            "weather": [weather] * 24,
            "cancellation_rate_pct": [cancellation_rate_pct] * 24,
            "avg_predicted_eph": [avg_eph] * 24
        })
        predictions = self.surge_model.predict(features)
        
        # Get top 5 surge hours based on model predictions
        surge_data = list(zip(hours, predictions))
        surge_data.sort(key=lambda x: x[1], reverse=True)
        top_5 = surge_data[:5]
        
        forecast = ", ".join([f"{h:02d}:00 ({p:.2f}x)" for h, p in top_5])
        return forecast, predictions

    def advise(self, surge: float, hour: int, city: str, city_id: int, weather: str,
               weather_encoded: int, cancellation_rate_pct: float, avg_eph: float, hours_driven: float = 0):
        """
        Generate AI advice using dynamic surge forecasts from the trained model.
        """
        try:
            # Generate 24-hour surge forecast from trained model
            surge_forecast, all_predictions = self._generate_hourly_forecast(
                city_id=city_id,
                weather=weather_encoded,
                cancellation_rate_pct=cancellation_rate_pct,
                avg_eph=avg_eph
            )

            # Create prompt
            prompt = f"""You are an Uber driver assistant in {city}.

Current situation:
- Weather: {weather}
- Hours worked: {hours_driven}
- Current surge: {surge:.2f}x

Predicted surge levels for today:
{surge_forecast}

Based on the surge predictions, advise the driver on when to work and when to rest. Keep it under 100 words.

Advice:"""

            print(f"Calling AI with current surge: {surge:.2f}x")
            
            # Call the AI model via direct API
            result = self._call_hf_api(prompt)
            
            # If response is too short or empty, use model-based fallback
            if len(result) < 20:
                return self._model_based_advice(surge, hour, city, weather, hours_driven, 
                                               all_predictions, city_id, weather_encoded, 
                                               cancellation_rate_pct, avg_eph)
            
            return result

        except Exception as e:
            print(f"AI generation failed: {e}")
            print(f"Error details: {traceback.format_exc()}")
            
            # Use model-based fallback
            _, predictions = self._generate_hourly_forecast(city_id, weather_encoded, 
                                                           cancellation_rate_pct, avg_eph)
            return self._model_based_advice(surge, hour, city, weather, hours_driven, 
                                           predictions, city_id, weather_encoded, 
                                           cancellation_rate_pct, avg_eph)

    def _model_based_advice(self, surge: float, hour: int, city: str, weather: str, 
                           hours_driven: float, predictions: np.ndarray, city_id: int,
                           weather_encoded: int, cancellation_rate_pct: float, avg_eph: float):
        """
        Generate advice based purely on trained model predictions.
        No hardcoded times - everything comes from the model.
        """
        advice_parts = []
        
        # Analyze current surge relative to predictions
        current_hour_idx = hour
        avg_surge = np.mean(predictions)
        max_surge = np.max(predictions)
        min_surge = np.min(predictions)
        
        # Current surge assessment based on model's prediction range
        surge_percentile = (surge - min_surge) / (max_surge - min_surge) if max_surge > min_surge else 0.5
        
        if surge_percentile >= 0.8:
            advice_parts.append(f"Excellent surge at {surge:.2f}x. This is among the highest predicted for today.")
        elif surge_percentile >= 0.6:
            advice_parts.append(f"Good surge at {surge:.2f}x. Above average conditions based on today's forecast.")
        elif surge_percentile >= 0.4:
            advice_parts.append(f"Moderate surge at {surge:.2f}x. Near average for today's predictions.")
        else:
            advice_parts.append(f"Lower surge at {surge:.2f}x. Below today's average of {avg_surge:.2f}x.")
        
        # Find peak hours from model predictions
        peak_indices = np.argsort(predictions)[-3:][::-1]
        peak_hours = [(idx, predictions[idx]) for idx in peak_indices]
        
        # Check if current hour is among peaks
        if current_hour_idx in peak_indices:
            advice_parts.append("You are currently in a predicted peak demand period.")
        else:
            # Find next peak hour
            future_peaks = [h for h, s in peak_hours if h > current_hour_idx]
            if future_peaks:
                next_peak = future_peaks[0]
                next_peak_surge = predictions[next_peak]
                hours_until = next_peak - current_hour_idx
                advice_parts.append(f"Next peak predicted at {next_peak:02d}:00 ({next_peak_surge:.2f}x) in {hours_until} hours.")
            else:
                early_peaks = [h for h, s in peak_hours if h < current_hour_idx]
                if early_peaks:
                    next_peak = early_peaks[0]
                    next_peak_surge = predictions[next_peak]
                    advice_parts.append(f"Tomorrow's peak predicted at {next_peak:02d}:00 ({next_peak_surge:.2f}x).")
        
        # List all peak hours
        peak_times = ", ".join([f"{h:02d}:00 ({s:.2f}x)" for h, s in peak_hours])
        advice_parts.append(f"Today's predicted peaks: {peak_times}.")
        
        # Weather impact based on model
        if weather_encoded > 0:
            features_no_weather = pd.DataFrame({
                "hour": np.arange(24),
                "city_id": [city_id] * 24,
                "weather": [0] * 24,
                "cancellation_rate_pct": [cancellation_rate_pct] * 24,
                "avg_predicted_eph": [avg_eph] * 24
            })
            no_weather_predictions = self.surge_model.predict(features_no_weather)
            weather_impact = np.mean(predictions) - np.mean(no_weather_predictions)
            
            if weather_impact > 0.1:
                advice_parts.append(f"{weather} conditions increase predicted surge by approximately {weather_impact:.2f}x on average.")
            elif weather_impact < -0.1:
                advice_parts.append(f"{weather} conditions decrease predicted surge by approximately {abs(weather_impact):.2f}x on average.")
        
        # Wellness check based purely on hours driven
        if hours_driven >= 8:
            advice_parts.append(f"You have driven {hours_driven:.1f} hours today. Strongly recommend rest for safety.")
        elif hours_driven >= 6:
            high_surge_hours = np.sum(predictions >= avg_surge)
            remaining_high_hours = high_surge_hours - hours_driven
            if remaining_high_hours > 2:
                advice_parts.append(f"You have driven {hours_driven:.1f} hours. Consider a break, but {remaining_high_hours} high-surge hours remain today.")
            else:
                advice_parts.append(f"You have driven {hours_driven:.1f} hours. Model suggests limited high-surge hours remaining. Consider rest.")
        elif hours_driven >= 4 and surge_percentile < 0.5:
            advice_parts.append(f"You have driven {hours_driven:.1f} hours in below-average surge. Consider break until peak hours.")
        
        return " ".join(advice_parts)

