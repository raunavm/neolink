---
name: neolink-2-intake
description: >
  Step 2 of a neolink run: read the sightings and measure station errors.
---

# Step 2: intake

`neolink step RUN intake`

The data file holds MPC 80-column lines. The isolated tracklet file is on the Minor Planet Center's public data page; the
user downloads it in a browser. A whole file is millions of lines: cut it to one season and one part of the sky first,
for example with `awk`, and tell the user what was cut.

Check in the summary: do the dates and the number of sightings fit what the user expects? Are many lines dropped, and why
(`intake.json`)? A station whose measured error is far from its usual one points to a problem with the data.
