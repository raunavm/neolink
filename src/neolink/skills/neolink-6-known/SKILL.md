---
name: neolink-6-known
description: >
  Step 6 of a neolink run: compare every member with the catalogue of known asteroids.
---

# Step 6: known

Agent `neolink-identifier` runs `neolink step RUN known`.

The program asks JPL's identification service about each member, one at a time, and keeps the answers on disk, so a
repeated run is quick. An object counts as known when the same asteroid explains two or more of its sightings. If only one
sighting belongs to a known asteroid, the link is wrong and is refused.

Near-Earth candidates come first; `--top N` asks for the first N only. The service can take minutes for one answer. If it
refuses, or is silent twice, the program stops asking and says so. Do not try another address. Candidates without a complete
check stay leads. The step can be repeated later, also after a look: answers already on disk are not asked for again.
