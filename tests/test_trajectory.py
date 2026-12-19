"""Траектории прогона: максимум ошибки в кадре совпадает с данными, а не с прореженной линией."""

import math
from pathlib import Path

from feedstudio import motion, widgets

ROOT = Path(__file__).resolve().parent.parent
FONT = str(ROOT / "profiles" / "robbox" / "fonts" / "PTSans-Bold.ttf")


def test_worst_error_is_taken_from_all_rows(tmp_path):
    path = tmp_path / "poses.csv"
    lines = ["t,tx,ty,tyaw,ex,ey,eyaw"]
    for i in range(2000):
        spike = 0.08 if i == 1337 else 0.0  # одиночный выброс, который прореживание пропустило бы
        lines.append(f"{i * 0.1:.1f},{i * 0.01:.3f},0,0,{i * 0.01 + spike:.3f},0,0")
    path.write_text("\n".join(lines), encoding="utf-8")
    rows, worst = widgets._load_track(str(path), points=100)
    assert len(rows) <= 102
    assert math.isclose(worst, 0.08, abs_tol=1e-6)
    assert widgets._fmt_error(worst) == "8 см" and widgets._fmt_error(16.54) == "16,5 м"


def test_trajectory_widget_renders(tmp_path):
    path = tmp_path / "poses.csv"
    path.write_text("t,tx,ty,tyaw,ex,ey,eyaw\n" + "\n".join(f"{i},{i},{i % 7},0,{i + 0.1},{i % 7},0" for i in range(50)), encoding="utf-8")
    brand = motion.Brand(font=FONT, width=360, height=640, fps=10, margin=24)
    draw = widgets.trajectory_compare(brand, 312, 300, runs=[{"csv": str(path), "label": "до"}, {"csv": str(path), "label": "после"}], play=1.0)
    assert draw(0.5).size == (312, 300) and draw(2.0).size == (312, 300)
