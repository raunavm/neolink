# Method

## 1. Normal points

Each set of sightings of one night becomes a mean direction, an angular rate and an error for both. Errors are the station's,
measured inside the data set where a station has 30 or more sets, with a floor of 0.15″ in position and 0.5″ per day in rate.

## 2. Linking

A direction and a rate leave two unknowns: distance ρ and radial speed ρ̇. For each starting sighting:

1. A grid in (ln ρ, ρ̇) covers all bound orbits with perihelion up to `q_max`. Every node is a full orbit.
2. Each node is carried to every other night by two-body motion. Around the predicted places a gate, set by the grid spacing and
   the errors, picks sightings. A first cut on straight-line motion within half a day removes most of them; it is wide enough
   never to remove one that the full test would keep.
3. For a pair, a local linear solution gives (ln ρ, ρ̇), and the rate of the second sighting has to fit (χ² with 2 degrees of
   freedom). Pairs grow by third and later sightings, with a refit of all six unknowns each time.
4. Links contained in longer ones are dropped.

If a starting sighting reaches the limit for pairs or links, the run says that it is incomplete.

## 3. Chance level

The same compiled code runs on two null skies, in which the starting sighting is moved by 0.15 to 0.6° or mirrored at the ecliptic.
Night, observer, brightness and the motion shared by ordinary asteroids stay. (Turned or reversed rates destroy that motion; such
skies look empty and hide the chance level.) Real and null skies are compared in one unit: the number of links found per starting
sighting. The worse null sky counts, with one more link of that length added, so that "none seen" does not become "impossible". "Above chance"
means that links which passed the orbit tests, of the same length or longer, were found from three times as many starting points. Very long links are
rare, so they are few to count: if no complete null sky holds a link that long, it shares the answer of a group of shorter links.

## 4. Orbits

**Program A**: barycentric equations with the Sun, eight planets and the Moon and the Sun's relativistic term, fixed-step
Runge-Kutta, damped least squares on position and velocity. **Program B**: heliocentric equations, an adaptive eighth-order
integrator, station positions from astropy, other unknowns, another least-squares routine. They share the reading of the
sightings, their error model, the station table and the planet positions.

The two are compared by putting B's orbit into A's equations: the χ² it loses there has to be below 1. A systematic error that B's own
fit absorbs cannot hide from this.

**Break test.** Without sighting *k* the orbit is fitted again. The χ² that is lost by taking *k* back in is compared with twice
its number of detections. For small errors this is the usual prediction test; it stays valid when two nights leave the orbit loose.

**Near-Earth** means that 95 % of the orbits allowed by the errors have a perihelion below 1.3 au.

## 5. Image test

*Prediction.* 1,000 orbits drawn from the errors give the place in each image. The offsets of one orbit are kept together over all
images, which ties the images to one another.

*Source.* A filter shaped like the predicted trail, as wide as the stars of that image. S/N at least 5, brightness within 1 mag of the
prediction, not sharper than a star, and absent at that place in at least half of the other images that are deep enough, taken when
the object was elsewhere.

*Hit.* Sources in two or more images whose offsets one orbit explains (p > 0.001, over all images together).

*Trial.* The predicted place is cut out of every image before the background is computed. The test runs at places that overlap neither
each other nor the true one, and only where as many images are usable as at the true place. *k* hits at *n* places give a 95 % upper limit (Clopper-Pearson) on the chance of a false hit.
200 objects with the predicted motion and brightness are planted there; the share that is found is the recovery. Coverage is the share
of the predicted probability that falls on usable pixels.

*Look.* Allowed if limit, recovery and coverage pass, somebody else has reviewed it and the list of all trials, and the checksums of images, stars, orbit,
rules and program are unchanged. It happens once: the ledger refuses the same object in the same image, also in another run. A look
that breaks off counts as used and as "undecided".

## 6. Labels

| Label | Needs |
|---|---|
| rejected | a failed fit or break test, or a member that belongs to a known asteroid |
| known object | one known asteroid explains two or more members |
| lead | passes the orbit tests; something below is missing |
| candidate | complete check against known asteroids; both programs agree; above chance or found in images; four nights or found in images; no sighting shared with another link; no image test against it, or planned and not done |
| designated | the MPC's decision, entered by a person |
