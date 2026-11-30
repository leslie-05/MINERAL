"""Matcher selection for the CLI, benchmark, and viewer."""
from mineral.mineral_dense import Dense
from mineral.mineral_orb import Orb

METHODS = {"dense": Dense, "orb": Orb}
