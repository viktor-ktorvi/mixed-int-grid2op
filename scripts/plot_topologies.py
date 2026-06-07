"""Plot the grid for all test topology scenarios and save as PNG files."""

from pathlib import Path
from typing import Any

import grid2op
import matplotlib
from grid2op.Environment import Environment
from grid2op.Observation import BaseObservation
from grid2op.PlotGrid import PlotMatplot
from lightsim2grid import LightSimBackend

from src.scenarios import SCENARIOS

matplotlib.use("Agg")  # headless rendering

SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "topology_plots"


def make_plot(env: Environment, obs: BaseObservation, title: str, path: Path) -> None:
    plot_helper = PlotMatplot(env.observation_space, line_id=True, gen_id=True, load_id=True)
    fig = plot_helper.plot_obs(obs)
    fig.suptitle(title, fontsize=14, y=1.01)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    print(f"Saved: {path}")


def _apply_actions(env: Environment, action_dicts: list[dict]) -> tuple[BaseObservation | None, Any]:
    obs = env.reset()
    for action_dict in action_dicts:
        action = env.action_space(action_dict)
        obs, _, done, info = env.step(action)
        if done:
            return None, info
        if info.get("exception"):
            return None, info
    return obs, None


def main() -> None:
    env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())

    OUTPUT_DIR.mkdir(exist_ok=True)
    for sc in SCENARIOS:
        obs, err = _apply_actions(env, sc.action_dicts)
        if obs is None:
            print(f"WARNING: skipped '{sc.title}': {err}")
            continue
        make_plot(env, obs, sc.title, OUTPUT_DIR / sc.filename)


if __name__ == "__main__":
    main()
