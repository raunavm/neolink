---
name: neolink-11-package
description: >
  Step 11 of a neolink run: write the identification file for the Minor Planet Center.
---

# Step 11: package

`neolink step RUN package`

For each candidate `runs/RUN/package/ID/` holds `identification.json` (the MPC's format), `sightings.80` and `rules.json`: whether
the MPC's published rules would refuse it automatically. A `REJECT` there is not a verdict on the asteroid; it means that
more nights are needed or that the MPC looks at it by hand.

Tell the user, in steps: open the file, put in their own name and e-mail, read the MPC's page on identifications, send it
from their browser. Then record the state later with `neolink mpc-status runs/RUN/package/ID/sightings.80`, which only reads.
When the MPC designates an object: `neolink designate RUN ID "2026 AB1"`.
