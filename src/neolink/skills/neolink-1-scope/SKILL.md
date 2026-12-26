---
name: neolink-1-scope
description: >
  Step 1 of a neolink run: fix the question, the limits and the pass rules before any data are read.
---

# Step 1: scope

Purpose: nobody can tune a limit to a result that is not known yet.

1. Ask the user only what changes the work: which data, near-Earth asteroids or any, how much time.
2. The defaults are good. To change some, write a JSON file with only those entries, for example `{"link": {"gap": 25}}`, and pass `--options FILE`:
   - `link`: `gap` (days around a sighting; more finds more and costs time and chance links), `q_max`
   - `vet`: `p_fit`, `p_member`, `near_earth`, `min_nights`
   - `plants`, `min_completeness`, `null_anchors` (0 = all), `chance_factor`, `look_budget`
3. `neolink step RUN scope`

Gate: once step 2 has started, `scope.json` cannot change. If it has to, start a new run and say why in its question.
