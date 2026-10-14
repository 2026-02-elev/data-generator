# Author: Yongho Ahn <nanhosoft@gmail.com>
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cg_sim.parameters import default_table  # noqa: E402
from cg_sim.scenario import expand_runs, load_config  # noqa: E402
from cg_sim.scheduler import generate_dataset, simulate  # noqa: E402

DEMO = ROOT / "examples" / "small_demo.yaml"
FULL = ROOT / "examples" / "example_scenarios.yaml"


def base_cfg(**over):
    cfg = {"schema_version": "cg_sim_config_v1", "seed": 123, "physics_dt_s": 0.02, "scenarios": []}
    cfg.update(over)
    return cfg


def run_scenario(scenario: dict, **cfg_over):
    """Simulate a single scenario in memory and return the engine."""
    cfg = base_cfg(**cfg_over)
    cfg["scenarios"] = [scenario]
    return simulate(expand_runs(cfg)[0])


def default_pv(**over):
    pv = {k: copy.deepcopy(p.value) for k, p in default_table().items()}
    pv.update(over)
    return pv


def ideal_pv(**over):
    """Anchor conditions of spec 3.5: no base ESR, no shunt/wire/relay/MOS resistance."""
    return default_pv(basic_esr_ohm=[0.0] * 4, shunt_resistance_ohm=0.0, **over)


def cge_codes(engine):
    return [(e["t_sim_s"], e["evidence"].get("cge", {}).get("cge_code"), e["evidence"].get("cge", {}).get("reason"))
            for e in engine.events_w.records if "cge" in e["evidence"]]


@pytest.fixture(scope="session")
def demo_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    runs = expand_runs(load_config(DEMO))
    generate_dataset(runs, out, emit_uart=True, log=lambda *_: None)
    return out
