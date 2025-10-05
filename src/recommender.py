class Recommender:
    def __init__(self, surge_predictor):
        self.surge_predictor = surge_predictor

    def recommend(self, hour: int, city_id: int, worked_hours: int) -> str:
        surge = self.surge_predictor.predict(hour, city_id)

        if surge > 1.2:
            return f"Surge expected at {hour}:00 (x{surge:.2f}). Go online!"
        elif worked_hours > 6:
            return "You’ve worked long hours. Take a break."
        else:
            return f"Normal surge (x{surge:.2f}). Stay flexible."
