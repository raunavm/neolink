---
name: neolink-5-vet
description: >
  Step 5 of a neolink run: full orbits, break tests and duplicates.
---

# Step 5: vet

`neolink step RUN vet`, then `neolink show RUN`.

Each link gets an orbit with all planets. Then each sighting is left out in turn, and the others have to predict it. Links
that share sightings are merged or marked.

If one to five candidates pass, give agent `neolink-dynamicist` the run and their IDs, with this question: which of them
depends on a single sighting, and is the near-Earth orbit still certain without it? More than twenty near-Earth candidates
from a small data set are a sign of an error, not of luck. Find the error first.
