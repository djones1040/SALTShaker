import unittest
from types import SimpleNamespace

import numpy as np

from saltshaker.util import sharding


def fakesample(nsn=120, seed=0):
    """SN-like objects with photdata/specdata of varying sizes."""
    rng = np.random.default_rng(seed)
    surveys = ["CSP", "CFA3", "PS1MD", "SDSS"]
    datadict = {}
    for i in range(nsn):
        nspec = int(rng.choice([0, 0, 1, 2, 3, 5]))
        datadict[f"SN{i:04d}"] = SimpleNamespace(
            survey=surveys[i % len(surveys)],
            zHelio=float(rng.uniform(0.01, 0.6)),
            photdata={f: [0] * int(rng.integers(5, 40)) for f in "griz"[: int(rng.integers(1, 5))]},
            specdata={k: [0] * int(rng.integers(100, 600)) for k in range(nspec)},
        )
    return datadict


class test_sharding(unittest.TestCase):
    def setUp(self):
        self.datadict = fakesample()

    def test_every_sn_in_exactly_one_shard(self):
        assignment = sharding.assignshards(self.datadict, 5, 1, seed=3)
        self.assertEqual(set(assignment), set(self.datadict))
        self.assertTrue(all(s in range(5) for s in assignment.values()))

    def test_single_shard(self):
        assignment = sharding.assignshards(self.datadict, 1, 0, seed=3)
        self.assertTrue(all(s == 0 for s in assignment.values()))
        self.assertEqual(sharding.validationshardids(1, 0), ())
        self.assertEqual(sharding.trainingshardids(1, 0), (0,))

    def test_seed_reproducibility(self):
        a = sharding.assignshards(self.datadict, 4, 1, seed=11)
        b = sharding.assignshards(self.datadict, 4, 1, seed=11)
        c = sharding.assignshards(self.datadict, 4, 1, seed=12)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_independent_of_dict_order(self):
        shuffled = dict(reversed(list(self.datadict.items())))
        self.assertEqual(
            sharding.assignshards(self.datadict, 4, 1, seed=5),
            sharding.assignshards(shuffled, 4, 1, seed=5),
        )

    def test_strata_represented(self):
        nshards = 4
        strata = ["survey", "specrichness"]
        assignment = sharding.assignshards(self.datadict, nshards, 1, seed=0, strata=strata)
        bystratum = {}
        for snid, sn in self.datadict.items():
            bystratum.setdefault(sharding.snstratum(sn, strata), []).append(assignment[snid])
        for stratum, shards in bystratum.items():
            counts = np.bincount(shards, minlength=nshards)
            # Greedy round-robin within a stratum: counts differ by at most one
            self.assertLessEqual(counts.max() - counts.min(), 1, stratum)

    def test_data_volume_balanced(self):
        nshards = 4
        assignment = sharding.assignshards(self.datadict, nshards, 1, seed=0)
        volume = np.zeros(nshards)
        for snid, s in assignment.items():
            volume[s] += sharding.datavolume(self.datadict[snid])
        self.assertLess((volume.max() - volume.min()) / volume.mean(), 0.10)

    def test_roles(self):
        self.assertEqual(sharding.validationshardids(5, 1), (4,))
        self.assertEqual(sharding.trainingshardids(5, 2), (0, 1, 2))
        with self.assertRaises(ValueError):
            sharding.validationshardids(3, 3)

    def test_folds_rotate_validation(self):
        self.assertEqual(sharding.nfolds(5, 1), 5)
        self.assertEqual(sharding.nfolds(6, 2), 3)
        self.assertEqual(sharding.nfolds(1, 0), 1)
        # Fold 0 is the pre-existing (last shards) choice
        self.assertEqual(sharding.validationshardids(5, 1, 0), sharding.validationshardids(5, 1))
        held = [sharding.validationshardids(5, 1, k) for k in range(5)]
        self.assertEqual(held, [(4,), (3,), (2,), (1,), (0,)])
        held = [sharding.validationshardids(6, 2, k) for k in range(3)]
        self.assertEqual(sorted(sum(held, ())), list(range(6)))
        for k in range(5):
            val = sharding.validationshardids(5, 1, k)
            train = sharding.trainingshardids(5, 1, k)
            self.assertEqual(sorted(val + train), list(range(5)))
        with self.assertRaises(ValueError):
            sharding.validationshardids(5, 1, 5)
        with self.assertRaises(ValueError):
            sharding.validationshardids(5, 2, 2)

    def test_report(self):
        assignment = sharding.assignshards(self.datadict, 3, 1, seed=0)
        rows = sharding.shardreport(self.datadict, assignment, validation=(2,))
        self.assertEqual(sum(r["nsn"] for r in rows), len(self.datadict))
        self.assertEqual([r["role"] for r in rows], ["training", "training", "validation"])
        self.assertIn("nphot", sharding.formatshardreport(rows))

    def test_bad_stratum(self):
        with self.assertRaises(ValueError):
            sharding.assignshards(self.datadict, 3, 1, strata="colour")


if __name__ == "__main__":
    unittest.main()
