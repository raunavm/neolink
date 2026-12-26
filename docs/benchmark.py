"""One hard made-up sky with 60 hidden near-Earth asteroids: python docs/benchmark.py SEED"""

import sys

from neolink.search import link, nulls, simulate, vet
from neolink.search.tracklets import normal_points

trs, truth = simulate.sky(simulate.SkyOptions(neos=60, main_belt=6000, noise=5000, field_deg=15, seed=int(sys.argv[1])))
pts = normal_points(trs)
link.run(pts, anchors=[0])  # compile
r = link.run(pts)
raw = simulate.score(r.links, trs, truth)
good = [{truth[m] for m in x["members"]} for x in vet.vet(r.links, trs, pts) if not x["reasons"]]
right = {next(iter(w)) for w in good if len(w) == 1}
print(f"{len(trs)} sightings, {r.seconds:.0f} s; raw links find {raw['found']} of {raw['objects']}")
print(f"after vetting: {len(right)} returned, {sum(len(w) > 1 for w in good)} wrong links")
for arm in nulls.ARMS:
    print(f"null sky {arm}: {len(link.run(pts, null=arm, seed=1).links)} links")
