"""Matcher selection for the CLI, benchmark, and viewer."""
from mineral.config import INSTRUMENTS
from mineral.mineral_dense import Dense
from mineral.mineral_orb import Orb

METHODS = {"dense": Dense, "orb": Orb}
REFERENCE_CHOICES = ("same", "cross", *INSTRUMENTS)


def reference_sensor(source, selection):
    if selection == "same":
        return source
    if selection == "cross":
        return next(sensor for sensor in INSTRUMENTS if sensor != source)
    return selection
