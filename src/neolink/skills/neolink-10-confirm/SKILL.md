---
name: neolink-10-confirm
description: >
  Step 10 of a neolink run: second orbit program, repeated break tests, labels.
---

# Step 10: confirm

`neolink step RUN confirm`, then `neolink show RUN`.

Image positions are added to the sightings, and two orbit programs written separately fit them. They have to agree within
the errors. A program can be wrong in a way its own fit hides; the comparison shows it.

If they disagree, this is a fault in a program or in the data. Report it as one, with the numbers of `confirm.json`.
