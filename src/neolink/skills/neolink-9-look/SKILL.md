---
name: neolink-9-look
description: >
  Step 9 of a neolink run: the one look at the true place.
---

# Step 9: look

`neolink step RUN look`

All locked targets are looked at once. A look is used up when it starts, also when the program stops half way. The chance
of a false hit is added to the ledger `runs/looks.jsonl`, which all runs in this folder share.

`found`: go on. `empty`: the orbit predicted something that is not there; the candidate goes back to a lead.
`undecided`: two sets of sources fit equally well; it stays a lead.
There is no second look at the same object in the same image, in this run or another. Do not suggest one.
