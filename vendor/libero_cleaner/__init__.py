"""Vendored subset of the libero_cleaner package, so that libero_generator runs on its own.

Holds the frozen acceptance oracle (oracle/: EpisodeOracle, assert_frozen, fixture poses). The oracle fingerprint is a sha256
over the files of oracle/, the imported benchmark and robosuite trees and the mujoco version; assert_frozen() compares it with the record in ops/oracle/ at every run. A change of these files is a change
of the oracle: run scripts/oracle_selftest.py --freeze (ops/oracle/README.md).
"""
