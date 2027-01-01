"""Draw the README chart from reports/summary.json, once for light pages and once for dark."""

import json
from pathlib import Path

ROWS = [
    ("lgbm", "LightGBM"),
    ("logistic", "Logistic regression"),
    ("recent_rate", "User's last five jobs"),
    ("last_outcome", "User's last job failed"),
    ("constant", "Always the average rate"),
]
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "soft": "#666666", "model": "#257de0", "rest": "#b9b9b9"},
    "dark": {"bg": "#191919", "ink": "#efefef", "soft": "#9c9c9c", "model": "#338ced", "rest": "#5c5c5c"},
}
WIDTH, LEFT, SCALE, ROW, TOP = 760, 190, 480, 36, 64
FONT = "font-family=\"system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""


def bar(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """Square at the baseline, rounded at the data end."""
    return (f"M{x} {y}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r}a{r} {r} 0 0 1 -{r} {r}"
            f"h-{w - r:.1f}z")  # fmt: skip


def draw(scores: dict, t: dict) -> str:
    height = TOP + ROW * len(ROWS) + 12
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" {FONT}>',
        "<title>PR-AUC on the September 2020 holdout, by model</title>",
        f'<rect width="{WIDTH}" height="{height}" fill="{t["bg"]}"/>',
        f'<text x="12" y="24" font-size="16" font-weight="600" fill="{t["ink"]}">'
        "How well each model finds the jobs that will fail</text>",
        f'<text x="12" y="45" font-size="13" fill="{t["soft"]}">'
        "PR-AUC on September 2020, 214,312 submissions. Higher is better, 1 is perfect.</text>",
    ]
    for i, (key, label) in enumerate(ROWS):
        v, y = scores[key]["pr_auc"], TOP + ROW * i
        weight = 600 if key == "lgbm" else 400
        out += [
            f'<text x="{LEFT - 10}" y="{y + 19}" font-size="13" text-anchor="end" '
            f'font-weight="{weight}" fill="{t["ink"]}">{label}</text>',
            f'<path d="{bar(LEFT, y + 4, v * SCALE, 22)}" '
            f'fill="{t["model"] if key == "lgbm" else t["rest"]}"/>',
            f'<text x="{LEFT + v * SCALE + 8:.1f}" y="{y + 19}" font-size="13" '
            f'font-weight="{weight}" fill="{t["ink"]}">{v:.3f}</text>',
        ]
    return "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    scores = json.loads(Path("reports/summary.json").read_text())["holdout"]
    for name, theme in THEMES.items():
        Path(f"docs/results-{name}.svg").write_text(draw(scores, theme))
