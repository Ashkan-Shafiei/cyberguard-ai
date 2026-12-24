from unittest import TestCase
from cyberguard.budget import allocate
from cyberguard.common import cfg,ROOT
from cyberguard.local import private_path
import tomllib


class Budgets(TestCase):
    def test_force_review(self):
        options=[dict(fixed="review"),dict(fixed="review"),dict(fixed="block"),dict(fixed=None,risk=.9,tie="a")]
        a,forced=allocate(options,1,"risk")
        self.assertEqual(forced,2)
        self.assertEqual(a,["review","review","block","allow"])

    def test_identical_workload(self):
        opts=[dict(fixed=None,risk=.4,alt=.2,tie="a"),dict(fixed=None,risk=.3,alt=.8,tie="b")]
        self.assertEqual(allocate(opts,1,"risk")[0],["review","allow"])
        self.assertEqual(allocate(opts,1,"alt")[0],["allow","review"])

    def test_protected_paths(self):
        for bad in ("checksums.json","../anything","private/../data"):
            with self.assertRaises(ValueError):
                private_path(bad)

    def test_core_requirements(self):
        info=tomllib.loads((ROOT/"pyproject.toml").read_text())
        self.assertEqual(info["project"]["dependencies"],[])
        self.assertEqual(info["project"]["version"],cfg()["version"])
