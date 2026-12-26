"""Fit a feasible cover for a centred disc from pilot words and endpoint overlaps."""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree


def neighbours(pilot, overlaps, k, magnitude, pool_reverse):
    coords = np.abs(pilot) if magnitude else pilot
    query = np.abs(overlaps) if magnitude else overlaps
    # Reverse pooling is a smoothing choice; coverage of the disc does not require
    # reversibility. Left and right roles always use the same cut at a given overlap.
    data = np.vstack((coords, coords[:, ::-1])) if pool_reverse else coords
    found = []
    for x, endpoint in ((data[:, 1:], data[:, 0]), (data[:, :-1], data[:, -1])):
        dist, idx = cKDTree(x).query(query,k=list(range(1,k+1)))
        found.append((np.abs(endpoint[idx]),dist[:,0]))
    return found


@njit
def choose_bands(left, right, distance, norm, radii, k):
    bands = np.empty((len(left),2))
    for i in range(len(left)):
        d = radii[0,0]
        bands[i,0], bands[i,1] = d,-1.
        # Where even the nearest observations are far relative to the overlap's
        # distance from the centre, use one fixed role rather than extrapolate.
        if distance[i] > norm[i]/2:
            continue
        low_l = np.median(left[i,:k])
        low_r = np.median(right[i,:k])
        best_cost, best_margin = k, -np.inf
        for a,b in radii:
            cost = 0
            for j in range(k):
                cost += int(left[i,j] <= a) + int(right[i,j] <= b)
            if cost >= k:
                continue
            margin = min(low_l-a if a>=0 else np.inf, low_r-b if b>=0 else np.inf)
            if cost < best_cost or (cost == best_cost and margin > best_margin):
                best_cost, best_margin = cost, margin
                bands[i,0], bands[i,1] = a,b
    return bands


def candidate_bands(radius):
    fractions = np.arange(1,32)/32
    return np.vstack(([radius,-1.],[-1.,radius],
                       radius*np.sqrt(np.column_stack((fractions,1-fractions)))))


def cover_scores(pilot, triples, radius, designs):
    overlaps = np.vstack((triples[:, 1:], triples[:, :-1]))
    norm = np.linalg.norm(overlaps, axis=1)
    radii = candidate_bands(radius)
    output = {}
    for magnitude, pool in sorted({(d[1],d[2]) for d in designs}):
        ks = [d[0] for d in designs if d[1:]==(magnitude,pool)]
        (left,dl),(right,dr) = neighbours(pilot,overlaps,max(ks),magnitude,pool)
        for k in ks:
            bands = choose_bands(left,right,np.maximum(dl,dr),norm,radii,k)
            m = len(triples)
            # Outward tolerance covers floating-point rounding at the closed boundary.
            yl = np.abs(triples[:,0]) <= bands[:m,0]+1e-14
            yr = np.abs(triples[:, -1]) <= bands[m:,1]+1e-14
            output[(k,magnitude,pool)] = yl.astype(np.int8)+yr
    return output
