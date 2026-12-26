# Details

The short version is in the [README](../README.md). The formulas are in [method.md](method.md).

## Results in full

neolink was used on public data in December 2026. State on 26 December:

- **Discoveries: none.** Only the MPC can make one, by giving a designation. None of our files has been decided. <!-- ok: says that there is none -->
- Found: seven candidate near-Earth asteroids. Three of them are probably larger than 140 m, estimated from brightness alone.
- Sent to the MPC: five of the seven candidates and two proposed older sightings of known asteroids, besides files that join names of
  objects already listed.
- 26 locked tests: 15 in images (13 found, 2 undecided) and 11 in files of sightings and alerts (2 found, 9 empty). The false-hit
  limits add up to 0.024.
- The links behind six of the seven came from groups at chance level. They are candidates because of the image tests, not because
  of the search. By the MPC's published rules some of them need a check by hand, since their three nights span more than 15 days.
- Machine learning found none of them. A ranking model was trained, but its final test was spoiled by overlap with its training <!-- ok: says that there is none -->
  data and was closed unopened. The links come from orbit computation and statistics. AI agents helped to write, run and check
  the programs.

The four links in [examples/links](../examples/links) are ours; the sightings are by Pan-STARRS, the Mount Lemmon Survey and
Spacewatch.

## The twelve steps

| # | Step | What happens | Gate | Done by |
|---|---|---|---|---|
| 1 | scope | limits and pass rules are written down | cannot change once data are read | you |
| 2 | intake | sightings are read, station errors measured from the data | | program |
| 3 | calibrate | made-up asteroids are planted in the real data | 70 % of those in reach must come back | program |
| 4 | search | every sighting is tried with every distance and speed; the same search runs on null skies | | program |
| 5 | vet | orbit with all planets; each sighting is left out in turn | fit and break test at p > 0.001 | dynamicist |
| 6 | known | each sighting is compared with JPL's catalogue | | identifier |
| 7 | plan | places and brightness for archive images | | dynamicist |
| 8 | trial | image test rehearsed at thousands of wrong places; independent review; lock | false-hit limit, recovery, coverage | imager, reviewer |
| 9 | look | the true place is opened | once per object and image, over all runs | program |
| 10 | confirm | a second orbit program, written separately, has to agree | difference below 1 σ and 0.1″ | program |
| 11 | package | identification file, checked against the MPC's published rules | | a person sends it |
| 12 | report | results page from the files; a word check stops claims that go too far | | reviewer |

A run is a folder. It can be stopped and resumed at any step, by any session. Each step stores checksums of what it wrote,
and the next one refuses to start if they no longer fit.

## The agents

| Agent | Model | Tools | Job |
|---|---|---|---|
| `neolink-dynamicist` | Opus | read, run | tries to break each orbit |
| `neolink-identifier` | Sonnet | read, run | finds out what is known already |
| `neolink-imager` | Sonnet | read, write, run | prepares an image test and never sees its answer |
| `neolink-reviewer` | Opus | read, write, run | hostile check of tests and texts; cannot be the author |
| `neolink-engineer` | Sonnet | read, edit, run | repairs programs, never limits |

One router skill holds the order and the rules. Each step has its own short skill, loaded when it is reached, so a long run
does not fill the context. Computing is done by programs that print a few numbers; agents are used where judgement is needed.

## Safeguards

The rules come from our own search. Each one answers a mistake that was made or
nearly made.

| Rule | Why it is there |
|---|---|
| **Null skies.** The search is repeated on skies in which no real object can fit. | A list of 260 links looked impressive until moved skies gave 267. |
| **Planted asteroids.** The search must return known ones before its silence means anything. | "We found nothing" says nothing if the search is blind. |
| **Break test.** Leave out each sighting; the others must predict it. | One wrong member can turn an ordinary asteroid into a near-Earth one. |
| **Locked image test.** Limits, images, orbit and program are fixed by checksum before the true place is opened. | With enough freedom, something can be found next to any prediction. |
| **One look.** It is used up when it starts, even if the program crashes. Every trial before it is on record. | A second look with other limits is a new experiment on the same data. |
| **Ledger.** The false-hit chances of all looks are added up against a budget. | Twenty tests at 1 % are not a 1 % test. |
| **Reviewer is not the author.** The lock checks it. | Our own reviews found errors in our own reviews. |
| **Two orbit programs.** | While this package was being built, program B left out the travel time of light. Its fit looked perfect. Only the comparison showed it. |
| **Words follow evidence.** `lead`, `candidate`, `known object`; "discovery" only after the MPC's designation. | <!-- ok: explains the rule --> |
| **Nothing is sent.** Two hosts may be read, one request at a time. Hooks stop agents from filling in forms. | Names on a claim belong to people. |

The hooks catch honest mistakes early. They are not a security barrier: the checksums and the one-look marker are what a
result rests on. The reviewer's independence is recorded, not proven.

## Measured performance

Apple laptop, 12 threads, compiled code cached. Each row can be repeated with the commands in [docs/benchmarks.md](benchmarks.md).

| Test | Result |
|---|---|
| Three made-up skies, 43,231 sightings, 180 hidden near-Earth asteroids | 178 returned after all orbit tests (98.9 %, 95 % range 96.0 to 99.9 %); 3 wrong links left |
| Search time for about 14,400 sightings, three runs on a shared computer | 27, 85 and 84 s |
| One real month of leftovers (December 2024, 10,564 sightings) | 56 of 58 planted asteroids returned (98 % of the 57 in reach); links from 49 starting points, 4 in the worse null sky; 15 links passed the orbit tests |
| Four real links of ours, fitted again | same orbits as in the files sent to the MPC |
| Orbit against JPL Horizons, 180 days, (433) Eros and (99942) Apophis | within 15 km; places on the sky within 0.005″ |
| Two orbit programs on the four real links | differ by less than 1 σ |

Made-up skies are kinder than real ones: smooth weather, simple errors. The first run on the real month returned only 45 %,
because surveys pause around full moon and the search then reached 15 days. The gate stopped it; the reach is now 31 days.

## Independent review

Before release, a reviewer agent that had seen none of the work tried to break version 0.1.0. It found 3 blockers and 21 important
faults: limits could be loosened after the results, a new run could repeat a look, and the chance level came out about 3.6 times too low
because two of four null skies destroyed the motion that chance links live on. Three more rounds checked the repairs and found 3 more important
faults, among them a run that could block itself for good. All of these were fixed, and most now have a test. On 12 made-up
skies in which every link is false, the real count was 114 and the two null skies gave 122 and 101.

## Limits

- Bound orbits seen on three nights or more. No impact risk, no comets, no objects closer than 0.03 au to Earth.
- Magnitude colours, station errors for rare stations and the shapes of made-up orbits are assumptions, marked in the code.
- Sizes come from brightness with an assumed range of albedos and are uncertain by a factor of two.
- The image test uses single exposures with stars for calibration. It does not subtract images, so objects on top of stars are lost;
  the measured recovery includes that loss.
- About 100,000 sightings fit on a laptop. The whole leftover file has to be cut by season.

## Layout

```
src/neolink/
  astro/     positions of planets and stations, two orbit programs, predictions, sizes
  search/    the linker, null skies, planting, made-up skies, vetting
  imaging/   exposures, the image test, made-up images
  core/      run state, steps, locks, ledger, claims, MPC rules, network, hooks
  skills/    router and one skill per step
  agents/    five agents
tests/       orbits against JPL, real links, one-look rules, whole demo
```

`pip install -e ".[dev]" && pytest -n 4` runs all tests without network. How the search and the image test work, with their
formulas, is in [docs/method.md](method.md).
