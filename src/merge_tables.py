def build_driver_day(datasets):
    earnings = datasets["earnings_daily"]
    weather = datasets["weather_daily"]
    incentives = datasets["incentives_weekly"]

    merged = earnings.merge(weather, on=["city_id","date"], how="left")
    merged = merged.merge(incentives, on=["earner_id","week"], how="left")

    return merged

def build_trip_table(datasets):
    rides = datasets["rides_trips"]
    earners = datasets["earners"]
    riders = datasets["riders"]

    rides = rides.merge(earners, left_on="driver_id", right_on="earner_id", how="left")
    rides = rides.merge(riders, on="rider_id", how="left")

    return rides
