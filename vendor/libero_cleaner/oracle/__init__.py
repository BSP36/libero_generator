"""The frozen acceptance oracle: the episode procedure every accepted or exported episode is judged by. Any change to the
three files of this package or to the benchmark and simulator files it depends on changes `fingerprint()`; `assert_frozen()`
then refuses to run until the platform's record ops/oracle/frozen.<platform_key>.json is written again by
scripts/oracle_selftest.py --freeze (which first passes the golden self-test). ORACLE_VERSION is bumped only when what the
oracle decides changed (ops/oracle/README.md)."""
from .episode_oracle import (ORACLE_VERSION, EpisodeOracle, ReplayPolicy, assert_frozen, fingerprint, frozen_record)
from .fixtures import save_fixture_poses, load_fixture_poses, fixture_delta_m

__all__ = ["ORACLE_VERSION", "EpisodeOracle", "ReplayPolicy", "assert_frozen", "fingerprint", "frozen_record",
           "save_fixture_poses", "load_fixture_poses", "fixture_delta_m"]
