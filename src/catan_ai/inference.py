"""Approximate inference over independent, paired board-seed averages."""



DEFAULT_SD_FLOOR = .25
# A floor below the default is allowed only for large samples (owner decision 2026-11-10: "We can relax the
# floor"), where the sample SD is a stable estimate; each config declares its floor and the calibration
# receipt must match it.
MIN_SEEDS_BELOW_DEFAULT_FLOOR = 512
