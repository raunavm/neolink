---
name: neolink-12-report
description: >
  Step 12 of a neolink run: write the results and check every claim.
---

# Step 12: report

`neolink step RUN report`

`RESULTS.md` is made from the files alone. A word check stops sentences that say more than the evidence. For any other
text about this run, use `neolink lint FILE --run RUN`.

Then start agent `neolink-reviewer` with `RESULTS.md` and any text written for others. Its question: which sentence would
an astronomer at the Minor Planet Center object to?

Tell the user first what was found, then what was not and how strong the search was, then what only they can do.
