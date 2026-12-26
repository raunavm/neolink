---
name: neolink-4-search
description: >
  Step 4 of a neolink run: link sightings into orbits and measure the chance level on null skies.
---

# Step 4: search

`neolink step RUN search`

Every sighting is a starting point. A grid of distance and radial speed gives trial orbits, and sightings on other nights
that fit are joined. Then the same code runs on null skies, in which each starting point has been moved or mirrored
so that no real object fits it. What it still finds there is the chance level.

Read `finds_real_sky` against `finds_null_sky`: from how many starting points a link was found. If they are close, the list is
mostly noise. `anchors_over_limit` above 0 means that the search is incomplete; say so.

Runs on all processor cores. Above about 100,000 sightings use a larger machine or split by season, not by sky area
alone, since objects cross borders.
