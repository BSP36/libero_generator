# The acceptance oracle

Episodes are accepted by running their actions through the episode loop of the oracle
(`vendor/libero_cleaner/oracle`; the procedure is in the docstring of `episode_oracle.py`). To keep verdicts
comparable, a fingerprint of the oracle package, the imported LIBERO-plus and robosuite trees and the mujoco version
is stored per platform in `frozen.<platform>.json`, together with the oracle version and the platform. Every script
compares the live fingerprint with the record first and refuses to run when they differ: rebuild the image from the
unchanged Dockerfile, or restore the edited file.

`golden.json` holds the verdicts and end-effector end points of seven LIBERO demonstrations. The self-test replays
them through the oracle, checks that a saved fixture draw reproduces the episode and compares the results with
`golden.json`; it needs the LIBERO demonstration files (`<suite>/<task>_demo.hdf5` under `--libero`):

    docker/run_sim.sh python scripts/oracle_selftest.py --libero /work/datasets/libero

After changing the oracle on purpose, or on a new platform (another CPU architecture, Python, mujoco or numpy
version), add `--freeze`: when the self-test passes it writes the record of this platform. Then run
`scripts/freeze_models.py --suite <suite>` for each LIBERO suite to write the model signatures. The records of
aarch64 and x86_64 ship. The whole procedure, with where the demonstration files come from, is in
`docs/troubleshooting.md` ("Platforms").
