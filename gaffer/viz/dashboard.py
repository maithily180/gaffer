"""
gaffer/viz/dashboard.py — assemble every v4.0 visualization into one
self-contained match dashboard (single index.html, images embedded base64,
openable by double-click, shareable as one file).

Sections render only when their data exists in the bundle -- a section that
would be an empty chart shows an honest "not enough data" note instead.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

from gaffer.calibration.pitch_model import PitchModel
from gaffer.viz.episode_cards import render_episode_minimap
from gaffer.viz.heatmaps import render_player_heatmaps, render_team_heatmaps
from gaffer.viz.pass_network import render_pass_networks
from gaffer.viz.possession_strip import render_possession_strip
from gaffer.viz.pressure_map import render_pressure_map
from gaffer.viz.space_control_viz import render_space_control

_CSS = """
body { font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; margin: 0;
       background: #f4f5f7; color: #1c1e21; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 24px 16px 60px; }
h1 { font-size: 26px; margin: 8px 0 2px; }
.sub { color: #666; margin-bottom: 22px; font-size: 14px; }
.stats { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 26px; }
.stat { background: white; border-radius: 10px; padding: 12px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,.08); min-width: 120px; }
.stat .k { font-size: 12px; color: #777; text-transform: uppercase; letter-spacing: .04em; }
.stat .v { font-size: 20px; font-weight: 650; margin-top: 2px; }
section { background: white; border-radius: 12px; padding: 18px 20px;
          margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
section h2 { font-size: 17px; margin: 0 0 12px; }
section img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.note { color: #888; font-style: italic; font-size: 14px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px; }
.card { border: 1px solid #e4e6ea; border-radius: 10px; padding: 12px; }
.card img { border-radius: 6px; }
.card .hd { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }
.card .team-a { color: #dc0000; font-weight: 650; }
.card .team-b { color: #0000dc; font-weight: 650; }
.card .outcome { font-size: 12px; background: #eef1f5; border-radius: 6px; padding: 2px 8px; }
.card .narr { font-size: 13px; color: #444; margin-top: 8px; line-height: 1.45; }
.card .meta { font-size: 12px; color: #888; margin-top: 6px; }
footer { color: #999; font-size: 12px; text-align: center; margin-top: 30px; }
"""


def _img_b64(path: Path | None) -> str | None:
    if path is None or not Path(path).exists():
        return None
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _img_section(title: str, src: str | None, empty_note: str) -> str:
    body = (f'<img src="{src}" alt="{html.escape(title)}">' if src
            else f'<p class="note">{html.escape(empty_note)}</p>')
    return f"<section><h2>{html.escape(title)}</h2>{body}</section>"


def _stat(k: str, v: str) -> str:
    return f'<div class="stat"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(v)}</div></div>'


def build_dashboard(bundle, out_dir: Path) -> Path:
    """Render every visualization + the combined index.html. Returns the
    path to index.html. Intermediate PNGs are kept in out_dir/assets (they
    are also embedded into the HTML, so index.html alone is shareable)."""
    out_dir = Path(out_dir)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    renders = {
        "possession": render_possession_strip(bundle, assets / "possession.png"),
        "space":      render_space_control(bundle, assets / "space_control.png"),
        "team_heat":  render_team_heatmaps(bundle, assets / "team_heatmaps.png"),
        "player_heat": render_player_heatmaps(bundle, assets / "player_heatmaps.png"),
        "pass_net":   render_pass_networks(bundle, assets / "pass_networks.png"),
        "pressure":   render_pressure_map(bundle, assets / "pressure_map.png"),
    }

    mr = bundle.match_report
    poss = bundle.possession or {}
    stats = [
        _stat("Possession", f"{poss.get('teamA_pct', 0):.0f}% - {poss.get('teamB_pct', 0):.0f}%"),
        _stat("Space control", f"{mr.space_control_pct[0]:.0f}% - {mr.space_control_pct[1]:.0f}%"),
        _stat("Passes", str(mr.total_passes)),
        _stat("Progressive passes", str(mr.progressive_passes)),
        _stat("Line breaks", str(mr.line_breaks)),
        _stat("Overloads", str(mr.overloads)),
        _stat("Episodes", str(len(bundle.run.episodes))),
    ]
    if bundle.formation_a or bundle.formation_b:
        stats.append(_stat("Formations (rough)",
                           f"{bundle.formation_a or '?'} vs {bundle.formation_b or '?'}"))

    # Episode cards (minimap snapshots rendered from the cached timeline)
    pm = PitchModel()
    cards = []
    for ep in sorted(bundle.run.episodes, key=lambda e: e.start_time_s):
        mini = render_episode_minimap(bundle, ep, assets / f"ep_{ep.episode_id}.png", pitch_model=pm)
        src = _img_b64(mini)
        img_html = (f'<img src="{src}" alt="episode minimap">' if src
                    else '<p class="note">no tracked positions near this episode</p>')
        team_cls = "team-a" if ep.team == "teamA" else "team-b"
        team_name = "Team A" if ep.team == "teamA" else "Team B"
        dist = (f" | {ep.distance_advanced_m:+.0f}m advanced"
                if ep.distance_advanced_m is not None else "")
        cards.append(f"""
        <div class="card">
          <div class="hd"><span class="{team_cls}">#{ep.episode_id} {team_name}</span>
            <span class="outcome">{html.escape(ep.outcome)}</span></div>
          {img_html}
          <div class="narr">{html.escape(ep.narrative())}</div>
          <div class="meta">{ep.start_time_s:.1f}s - {ep.end_time_s:.1f}s
            ({ep.duration_s:.1f}s){dist}</div>
        </div>""")

    sections = [
        _img_section("Possession timeline", _img_b64(renders["possession"]),
                     "No possession data in this bundle (pre-v4.0 cache?)."),
        _img_section("Space control (Voronoi)", _img_b64(renders["space"]),
                     "No space-control timeline in this bundle."),
        _img_section("Team heatmaps", _img_b64(renders["team_heat"]),
                     "Not enough tracked positions for team heatmaps."),
        _img_section("Player heatmaps", _img_b64(renders["player_heat"]),
                     "Not enough per-player samples for player heatmaps."),
        _img_section("Pass networks", _img_b64(renders["pass_net"]),
                     "No completed passes detected in this clip."),
        _img_section("Pressure map", _img_b64(renders["pressure"]),
                     "No pressing moments recorded in this clip."),
        f"<section><h2>Tactical episodes ({len(cards)})</h2>"
        f"<div class=\"cards\">{''.join(cards)}</div></section>",
    ]

    page = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Gaffer -- {html.escape(bundle.clip_name)}</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<h1>Gaffer match dashboard</h1>
<div class="sub">{html.escape(bundle.clip_name)} &middot; {bundle.run.duration_s:.0f}s analyzed
 &middot; generated by the Gaffer CV pipeline (detection &rarr; tracking &rarr; team ID
 &rarr; calibration &rarr; bird's-eye projection &rarr; tactical analytics)</div>
<div class="stats">{''.join(stats)}</div>
{''.join(sections)}
<footer>Gaffer -- computer vision football tactical analysis. All facts derived
from tracked positions; sections without enough data say so instead of guessing.</footer>
</div></body></html>"""

    index = out_dir / "index.html"
    index.write_text(page, encoding="utf-8")
    return index
