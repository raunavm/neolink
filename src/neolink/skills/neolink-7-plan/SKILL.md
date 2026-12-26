---
name: neolink-7-plan
description: >
  Step 7 of a neolink run: rank candidates and predict where archive images may show them.
---

# Step 7: plan

`neolink step RUN plan --station CODE --top 5`

`plan.json` lists the best candidates with predicted places every five days around their arc. An image is worth testing
when the error ellipse (`sigma_major`) is below about 10 arcsec, the predicted brightness is at least 0.7 mag above the
limit of the image, and there are two or more exposures of one night.

Search public archives for such exposures. For one exposure: `neolink predict RUN ID --station CODE --mjd TIME`.
Before anything is downloaded, check that images of the same field **from another night** exist: without them fixed stars
cannot be told from the object, and the test is over before it starts. If there are no images, skip steps 8 and 9 with
that reason.
