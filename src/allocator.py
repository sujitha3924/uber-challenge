import random
from collections import defaultdict

class SurgeAllocator:
    def __init__(self, drivers: list, obligatory_per_week: int = 2):
        self.drivers = drivers
        self.obligatory_per_week = obligatory_per_week
        self.allocations = defaultdict(list)

    def allocate(self, surge_rides: int):
        schedule = []
        last_driver = None

        for _ in range(surge_rides):
            eligible = [d for d in self.drivers if d != last_driver]
            driver = random.choice(eligible)
            schedule.append(driver)
            self.allocations[driver].append("surge")
            last_driver = driver

        return schedule

    def check_obligations(self):
        return {d: len(self.allocations[d]) >= self.obligatory_per_week for d in self.drivers}
