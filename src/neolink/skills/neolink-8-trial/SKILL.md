---
name: neolink-8-trial
description: >
  Step 8 of a neolink run: rehearse the image test at wrong places, get it reviewed, lock it.
---

# Step 8: trial

For each target, agent `neolink-imager` writes `runs/RUN/targets/ID/config.json`:

```json
{
  "author": "neolink-imager",
  "images": [{"name": "a", "file": "a.fits", "ext": 1, "mask": "a_mask.fits", "mask_ok": [0], "mjd": 59700.1,
              "exptime": 90, "band": "r", "station": "W84"}],
  "comparisons": [{"name": "ref", "file": "ref.fits", "mjd": 59730.1, "exptime": 90, "band": "r", "station": "W84"}],
  "stars": "stars.csv",
  "rule": {"need": 2, "max_limit": 0.01}
}
```

`mjd` is UTC in the middle of the exposure. `stars.csv` has `ra,dec,mag` in the band of the images.

1. `neolink step RUN trial --target ID`. The predicted place is cut out of every image first. The program then searches
   thousands of wrong places (false hits) and plants objects there (recovery).
2. `ready: false` is a result: this place cannot be tested with these images. It is not "not seen".
3. If ready, start agent `neolink-reviewer` with the folder and nothing else. It reads `trials.jsonl`, the list of all trials of
   this target, and writes `review.json`.
4. On PASS: `neolink step RUN trial --target ID --lock`.
5. When every target is locked or refused: `neolink step RUN trial`.

Never open the images yourself, with any program, and never print pixel values near the predicted place.
