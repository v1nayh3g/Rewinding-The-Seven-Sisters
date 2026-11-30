"""Physical constants and unit conversions for Rewinding the Seven Sisters.

All internal simulations use the canonical open-cluster astrophysical unit system:
  - Length:   parsec (pc)
  - Mass:     solar mass (M_sun)
  - Time:     megayear (Myr)
  - Velocity: pc / Myr
"""

# Gravitational constant in pc^3 / (M_sun * Myr^2)
G_ASTRO = 4.49850215e-3

# Velocity conversion factors
PC_MYR_TO_KMS = 0.97779222167
KMS_TO_PC_MYR = 1.0 / PC_MYR_TO_KMS

# Pleiades canonical age (Myr)
PLEIADES_AGE_MYR = 120.0

# Visible-star mass threshold (M_sun) applied identically to Gaia DR3 & simulations
VISIBLE_MASS_MIN = 0.25

# Spatial apertures (pc) around cluster core center
CORE_RADIUS_PC = 12.0
TAIL_RADIUS_PC = 35.0
