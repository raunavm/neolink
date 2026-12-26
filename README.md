# neolink

**An Agentic Super Intelligence (SI) system for identifying near-Earth asteroids in archival telescope data**

Near-Earth asteroids can be tracked only after their orbits are known, and an orbit cannot be determined reliably from a single
night of observation. When a telescope records an asteroid on one night and the object is not identified, the measurements are
stored in a public archive maintained by the Minor Planet Center (MPC), the organization responsible for cataloging asteroids. Some
of these records belong to the same asteroid, observed on different nights by different telescopes.

neolink is an Agentic Super Intelligence (SI) system that identifies these records, calculates the orbit they share, and tests that
orbit against separate telescope images. Five AI agents carry out and review the analysis, while conventional software performs the
orbital calculations and applies acceptance criteria that are fixed before the data are examined.

## Results

neolink was applied to public data and identified seven candidate near-Earth asteroids. Five of them have been submitted to the MPC
and are awaiting its decision. Three are probably larger than 140 meters, the size threshold in the survey goal that Congress set for
NASA in 2005.

The system was also evaluated on three simulated skies containing 180 near-Earth asteroids. It recovered 178 of them (98.9%, with
a 95% confidence interval of 96.0% to 99.9%) and returned three incorrect matches. Each search took less than 90 seconds on a laptop.

<p align="center"><img src="docs/images/found.png" width="720" alt="Six telescope images in two rows. In the upper row, from December 2014, a source appears at the predicted position in each image. In the lower row, from 2018 and 2019, no source appears at the same positions."></p>

**Figure 1.** One of the seven candidates, L60L-180, in archival images from the Dark Energy Camera. Its orbit was calculated from
observations made by three telescopes on three nights between December 20, 2014 and January 18, 2015. The upper row shows the
position predicted by that orbit on two other nights. A source appears within 0.3 arcseconds of the prediction in all three images.
The lower row shows the same positions in later images, where no source is visible. The estimated diameter is 200 meters, with a 68%
range of 115 to 390 meters. The dashed line marks the region that was searched.

## How it works

1. **Linking.** The system tests a range of possible distances and velocities for each observation and selects sets of observations
   that are consistent with one orbit.
2. **Orbit validation.** Each observation is removed in turn, and the remaining observations must predict its position.
3. **Estimation of chance matches.** The search is repeated on altered data that contain no true matches. This measures how many
   matches would be expected by coincidence.
4. **Image test.** The detection procedure is first evaluated at other positions in the images. Its settings are then fixed, and
   the predicted position is examined once.
5. **Reporting.** The system prepares a file in the format required by the MPC. A person reviews and submits it.

The equations and statistical methods are described in [docs/method.md](docs/method.md). The complete results, including
unsuccessful tests, are given in [docs/details.md](docs/details.md).

## Installation and use

```bash
git clone https://github.com/raunavm/neolink && cd neolink
pip install -e .
neolink demo
```

The demonstration generates a simulated sky containing 12 near-Earth asteroids, runs the complete analysis, and compares the output
with the known answers. It requires about one minute.

To analyze real observations with [Claude Code](https://claude.com/claude-code), place a file of observations in the MPC 80-column
format in the working folder and run:

```bash
neolink install
claude
> /find-asteroids sightings.80
```

## Limitations

- The candidates are not confirmed discoveries. Only the MPC can assign that status.
- For six of the seven candidates, the match between observations was not statistically significant by itself. The evidence for
  these candidates comes from the archival images.
- The matches were obtained by orbital calculation and not by a trained machine learning model.
- Diameters are estimated from brightness and an assumed range of surface reflectivity. They are uncertain by about a factor of two.
- The simulations assume simpler weather and measurement errors than real surveys have.

## Acknowledgments

Observations were made by Pan-STARRS, the Mount Lemmon Survey, and Spacewatch, and were obtained through the
[Minor Planet Center](https://www.minorplanetcenter.net/). One candidate also uses alerts from the Zwicky Transient Facility. Images
were obtained from the Dark Energy Camera through the NOIRLab Astro Data Archive. Reference orbits were provided by [JPL Solar System Dynamics](https://ssd-api.jpl.nasa.gov/). The linking method
follows Milani et al. (2004) and Holman et al. (2018). The repository structure follows
[hyperresearch](https://github.com/jordan-gibbs/hyperresearch). The software is released under the MIT license.
