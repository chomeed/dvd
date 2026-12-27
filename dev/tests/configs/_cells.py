"""The run matrix: every TASK x ARM of the reference launchers, and the scripts/train.sh command that must reproduce it.

One Cell = one golden file = one (reference launcher, ARM, task). The golden files were generated on 2026-10-12, when
the configs were laid out as configs/<method>/<arm>.sh; `method`, `config` and `variant` are that identity (they name
the golden file and are recorded inside it) and never change. `train_args` and `train_env` say how the same run is
launched today:

    golden cell                        scripts/train.sh ...                                   paper
    dice_rl dvd   tdonly               dicerl dvd                                             DICE-RL + DVD (ours)
    dice_rl q                          dicerl q                                               DICE-RL + Direct-Q
    dsrl    ours                       dsrl dvd                                               DSRL + DVD (ours)
    dsrl    q                          dsrl q                                                 DSRL + Direct-Q
    dsrl    oursmc                     VALUE_INIT=mc dsrl dvd                                 Table 6, Monte Carlo return
    dsrl    randv                      VALUE_INIT=random dsrl dvd                             Table 6, Random
    dice_rl dvd   tddistill            --config configs/extras/dicerl_dvd_distill.sh          not in the paper
    dsrl    oursdist                   --config configs/extras/dsrl_dvd_distill.sh            not in the paper

`live_arm` is the ARM= value of the reference launcher that produced the golden file (dev/reference/launchers/);
`campaign` says whether the 2026-10 campaign ran the cell (the four DSRL cells with campaign=False were launched
later; the launcher defined them already).

Run names: the reference launchers encoded hyper-parameters in the run name (dsrl-na-dvd1.0_<task>_ph_conv_..._s43).
This repository names a run <method>_<evaluator>[_<variant>]_<task>_<steps/1000>k_s<seed>. The name is the value of
--wandb-name and the last component of --output-dir and enters nothing else, so the tests compare every other token
with the golden argv and check the name against the rule in Cell.name().
"""
from __future__ import annotations

from dataclasses import dataclass

TASKS = ("square_d0", "square_d1", "threading_d0", "hammer_cleanup_d1")      # MimicGen: the tasks with golden files
MANISKILL_TASKS = ("lift_peg",)                                               # golden/maniskill3/ (make_golden_maniskill3.py)
GOLDEN_SEED = 99                       # a seed no reference run uses: goldens can never be mistaken for a run
GOLDEN_STEPS = (600_000, 1_000_000)    # the two budgets of the reference runs; the golden config is the 600k one

# golden arm -> (scripts/train.sh arguments before TASK, environment, run-name stem)
_TRAIN = {
    ("dice_rl", "dvd", "tdonly"): (("dicerl", "dvd"), {}, "dicerl_dvd"),
    ("dice_rl", "dvd", "tddistill"): (("--config", "configs/extras/dicerl_dvd_distill.sh"), {}, "dicerl_dvd_distill"),
    ("dice_rl", "q", ""): (("dicerl", "q"), {}, "dicerl_q"),
    ("dsrl", "ours", ""): (("dsrl", "dvd"), {}, "dsrl_dvd"),
    ("dsrl", "oursmc", ""): (("dsrl", "dvd"), {"VALUE_INIT": "mc"}, "dsrl_dvd_mcinit"),
    ("dsrl", "randv", ""): (("dsrl", "dvd"), {"VALUE_INIT": "random"}, "dsrl_dvd_randinit"),
    ("dsrl", "oursdist", ""): (("--config", "configs/extras/dsrl_dvd_distill.sh"), {}, "dsrl_dvd_distill"),
    ("dsrl", "q", ""): (("dsrl", "q"), {}, "dsrl_q"),
}


@dataclass(frozen=True)
class Cell:
    method: str          # dice_rl | dsrl  (the golden directory; scripts/train.sh spells the first one dicerl)
    config: str          # the golden arm: dvd | q | ours | oursmc | oursdist | randv
    task: str
    variant: str         # dice_rl dvd only: tdonly | tddistill; "" elsewhere
    live_arm: str        # ARM= of the reference launcher
    campaign: bool = True

    @property
    def id(self) -> str:
        return f"{self.config}{'_' + self.variant if self.variant else ''}__{self.task}"

    @property
    def launcher(self) -> str:
        return "launch_dicerl_ab.sh" if self.method == "dice_rl" else "launch_hammer_dsrl.sh"

    @property
    def golden_config(self) -> str:
        """The config path recorded inside the golden file (the layout of 2026-10-12)."""
        return f"configs/{self.method}/{self.config}.sh"

    @property
    def golden(self) -> str:
        return f"golden/{self.method}/{self.id}.json"

    @property
    def train_args(self) -> tuple[str, ...]:
        return _TRAIN[(self.method, self.config, self.variant)][0]

    @property
    def train_env(self) -> dict[str, str]:
        return dict(_TRAIN[(self.method, self.config, self.variant)][1])

    @property
    def group(self) -> str:
        return f"{_TRAIN[(self.method, self.config, self.variant)][2]}_{self.task}"

    def name(self, steps: int, seed: int) -> str:
        return f"{self.group}_{steps // 1000}k_s{seed}"

    @property
    def paper(self) -> bool:
        """One of the paper's main runs (method x evaluator), as opposed to an ablation or an extra."""
        return not self.train_env and self.train_args[0] != "--config"


def _dice_rl() -> list[Cell]:
    cells = []
    for task in TASKS:
        for variant in ("tdonly", "tddistill"):
            # the reference launcher's bare ARM=dvd was TD + distill on square_d0 and TD only elsewhere; the other
            # variant of each task had its own ARM (dvdtd on square_d0, dvdd on the other three)
            bare = variant == ("tddistill" if task == "square_d0" else "tdonly")
            arm = "dvd" if bare else ("dvdtd" if task == "square_d0" else "dvdd")
            cells.append(Cell("dice_rl", "dvd", task, variant, arm))
        cells.append(Cell("dice_rl", "q", task, "", "q"))
    return cells


# DSRL arms the 2026-10 campaign ran, per task
_DSRL_RAN = {
    "ours": TASKS,
    "q": TASKS,
    "oursdist": ("square_d0", "hammer_cleanup_d1"),
    "oursmc": ("square_d0", "square_d1", "hammer_cleanup_d1"),
    "randv": ("square_d0", "square_d1", "hammer_cleanup_d1"),
}


def _dsrl() -> list[Cell]:
    return [Cell("dsrl", arm, task, "", arm, task in _DSRL_RAN[arm])
            for arm in ("ours", "oursmc", "oursdist", "randv", "q") for task in TASKS]


CELLS: tuple[Cell, ...] = tuple(_dice_rl() + _dsrl())
