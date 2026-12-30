"""Single release contract. No CLI switches for seeds, rows or scientific budgets."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from part_ev_fullscale.protocol import CLASS_NAMES, learning_rate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = json.loads((HERE / "campaign_spec.json").read_text(encoding="utf8"))
TEACHERS = ("G", "P", "S")
STUDENTS = tuple(f"P{i}" for i in range(4)) + tuple(f"L{i}" for i in range(6))
ROWS = TEACHERS + STUDENTS
PARENTS = dict(zip(ROWS, ("", "", "", "", "G", "P", "S", "", "P", "G", "GP", "S", "GS"), strict=True))
TARGETS = {k: tuple(v) for k, v in PARENTS.items()}
COUNTS = {"P": 2143486, "L": 2033034, "S": 2327462, "G": 426698}
CLASS_BY_FILE = dict(
    zip(
        (
            "ZJetsToNuNu",
            "HToBB",
            "HToCC",
            "HToGG",
            "HToWW4Q",
            "HToWW2Q1L",
            "ZToQQ",
            "WToQQ",
            "TTBar",
            "TTBarLep",
        ),
        range(10),
        strict=True,
    )
)
INPUTS = ("pf_points", "pf_features", "pf_vectors", "pf_mask")
TRACES = (1, 20_000, 200_000, 800_000)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(payload):
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def row(name):
    require(name in ROWS, f"Unknown fit {name}")
    targets = TARGETS[name]
    return dict(
        id=name,
        family=name[0],
        seed=404 if name in TEACHERS else 101,
        targets={k: 10 // len(targets) for k in targets},
    )


def validate(spec):
    require(spec["fits"] == [row(i) for i in ROWS], "Row, seed or coefficient drift")
    require(tuple(spec["classes"]) == CLASS_NAMES, "Wrong class order")
    require(
        digest(spec) == "a60bb38c201c7859827f4984dec1ff67757106685359d3ee45dd632d2f24f03a",
        "Unqualified specification",
    )
    for i in [0, 999999] + [j + d for j in range(700000, 980001, 20000) for d in (-1, 0)]:
        factor = sum(i >= j for j in range(700000, 980001, 20000))
        require(abs(learning_rate(i) - 0.001 * 0.01 ** (factor / 15)) < 1e-15, "Schedule drift")


def head_seed(name, teacher):
    fit = row(name)
    require(teacher in fit["targets"], "Unregistered target")
    tag = f"jc-embed-v1/{name[0]}/{fit['seed']}/{teacher}"
    return int.from_bytes(sha256(tag.encode()).digest()[:8], "big") & ((1 << 63) - 1)


@dataclass(frozen=True)
class Schedule:
    batch: int
    interval: int
    checks: int
    validation_batches: int

    @property
    def steps(self):
        return self.interval * self.checks


FULL = Schedule(512, 20_000, 50, 2_500)
MINI = Schedule(8, 7, 2, 3)
validate(SPEC)
