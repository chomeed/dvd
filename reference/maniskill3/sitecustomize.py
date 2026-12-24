"""maniskill_dsrl: load the DSRL ManiSkill hooks (ms_dsrl_patch) at interpreter start when MS_DSRL=1."""
import os

# numpy madvises huge pages for arrays >= 4 MB; on a node with fragmented free memory every such first touch then
# stalls in kernel compaction (node51, 2026-11-11: 12.9 s vs 0.07 s for 211 MB, a DSRL run 20x slower). Off for every
# process started with this directory on PYTHONPATH (set before the patches below import numpy).
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

if os.environ.get("MS_DSRL") == "1":
    import ms_dsrl_patch  # noqa: F401
