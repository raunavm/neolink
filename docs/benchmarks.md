# Benchmarks

Measured on 26 December 2026 with version 0.1.0, 12 threads.

| Sky (seed) | Sightings | Hidden | Raw links find | Return after vetting | Wrong links after vetting | Search time | Null links (moved / mirrored) |
|---|---|---|---|---|---|---|---|
| 5 | 14,400 | 60 | 59 | 59 | 2 | 27 s | 2 / 2 |
| 6 | 14,408 | 60 | 60 | 60 | 1 | 85 s | 1 / 2 |
| 7 | 14,423 | 60 | 59 | 59 | 0 | 84 s | 1 / 1 |

The computer was shared with other programs, so the search times vary.

Repeat one with `python docs/benchmark.py 5`.

**Real month.** The December 2024 lines of the isolated tracklet file as it was in December 2026: `neolink new dec24 --data dec24.80`,
then the steps `scope` to `vet` with default limits. Planted asteroids move on two-body orbits, are seen where the station really
observed within 1.5 times the usual spacing of sightings, down to the brightness it reached that night, and are missed at random in
30 % of the cases.
