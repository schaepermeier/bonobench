import itertools
from importlib.resources import files

import numpy as np
import pandas as pd

from .benchmark_sets import *
from .bonoproblem import TrackedBONOProblem


def get_telo26_setup(verbose = False):
    
    generators = {
        "AxisAlignedSphere": AxisAlignedSphere,
        "AxisAlignedEllipsoid": AxisAlignedEllipsoid,
        "ConvexFrontEllipsoid": ConvexFrontEllipsoid,
        "LinearFrontEllipsoid": LinearFrontEllipsoid,
        "ConcaveFrontEllipsoid": ConcaveFrontEllipsoid,
        "FreeEllipsoid": FreeEllipsoid,
        "SteppedEllipsoid": SteppedEllipsoid,
        "MultimodalAxisAlignedSphere": MultimodalAxisAlignedSphere,
        "MultimodalAxisAlignedEllipsoid": MultimodalAxisAlignedEllipsoid,
        "MultimodalConvexFrontEllipsoid": MultimodalConvexFrontEllipsoid,
        "MultimodalLinearFrontEllipsoid": MultimodalLinearFrontEllipsoid,
        "MultimodalConcaveFrontEllipsoid": MultimodalConcaveFrontEllipsoid,
        "MultimodalFreeEllipsoid": MultimodalFreeEllipsoid,
        "MultimodalSteppedEllipsoid": MultimodalSteppedEllipsoid,
        "FewSpheres": FewSpheres,
        "ManySpheres": ManySpheres,
        "SteppedManySpheres": SteppedManySpheres,
        "FewEllipsoids": FewEllipsoids,
        "ManyEllipsoids": ManyEllipsoids,
        "SteppedManyEllipsoids": SteppedManyEllipsoids
    }

    dims = [2, 3, 5, 10, 20]

    instance_ids = list(range(15))

    hv_targets = np.pow(10, np.linspace(0, -4, num = 101))
    r2_targets = np.pow(10, np.linspace(0, -5, num = 101))

    all_configs = list(itertools.product(dims, generators, instance_ids))

    stats_folder = files("bonobench") / "data" / "telo26" / "front_stats"

    stats_df = pd.concat(map(pd.read_csv, stats_folder.glob("*.csv")))

    def get_targets(dim, generator, iid):
        row = stats_df.loc[(stats_df.generator == generator) & (stats_df.dim == dim) & (stats_df.instance == iid)]
        return {"r2": row["r2_normalized"].iloc[0], "hv": row["hv_normalized"].iloc[0]}

    all_p_tracked = {}

    for dim, generator_name, iid in all_configs:
        if verbose: print(f"{dim, generator_name, iid}")

        targets = get_targets(dim, generator_name, iid)

        generator = generators[generator_name](d = dim)
        p = generator.generate_instance(iid)

        p_tracked = TrackedBONOProblem(p)
        p_tracked.determine_targets(delta_hv = 1e-5, delta_r2 = 1e-6, reference_hv = targets["hv"], reference_r2 = targets["r2"], hv_targets = hv_targets, r2_targets = r2_targets, log = verbose)

        all_p_tracked[(dim, generator_name, iid)] = p_tracked

    return all_p_tracked
