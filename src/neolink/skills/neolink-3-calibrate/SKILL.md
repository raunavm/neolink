---
name: neolink-3-calibrate
description: >
  Step 3 of a neolink run: plant made-up asteroids and measure what share the search returns.
---

# Step 3: calibrate

`neolink step RUN calibrate`

Made-up near-Earth asteroids are put into the real data, on nights and at places where the stations really observed. The
same search and the same tests then have to return them.

Gate: the share must reach `min_completeness`. If it does not, the likely reasons are, in this order: too few nights per
object for the chosen `gap`, station errors larger than assumed, too few nights in the data. Report the reason. Only a new
run with another scope may try again.

Keep the number: "the search returns X of Y" belongs in every later statement about what was *not* found.
