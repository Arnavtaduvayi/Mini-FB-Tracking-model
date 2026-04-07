"""Generate an HTML summary dashboard after pipeline processing."""

from __future__ import annotations

import base64
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _encode_thumbnail(frame: np.ndarray, max_width: int = 640) -> str:
    """Resize *frame* and return a base64-encoded JPEG data-URI."""
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, int(h * scale)))
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    b64 = base64.b64encode(buf).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _team_label(team_id: int | None) -> str:
    if team_id is None:
        return "?"
    if team_id == -1:
        return "Ref"
    if team_id == -2:
        return "Staff"
    return f"Team {team_id}"


def generate_html_report(
    report: dict[str, Any],
    play_by_play_path: str | Path,
    thumbnail_frame: np.ndarray | None = None,
    output_path: str | Path = "output/report.html",
) -> Path:
    """Write a self-contained HTML report with inline CSS.

    Args:
        report:            The JSON-serializable game report dict.
        play_by_play_path: Path to ``play_by_play.json``.
        thumbnail_frame:   First annotated frame (BGR), or ``None``.
        output_path:       Where to write the HTML file.

    Returns:
        Resolved path of the written file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    thumb_html = ""
    if thumbnail_frame is not None:
        uri = _encode_thumbnail(thumbnail_frame)
        thumb_html = (
            '<div class="thumb">'
            f'<img src="{uri}" alt="First annotated frame">'
            "</div>"
        )

    # Player table rows
    player_rows = ""
    for p in report.get("players", []):
        acts = p.get("action_pcts", {})
        act_str = ", ".join(
            f"{a}: {pct:.0f}%" for a, pct in sorted(acts.items(), key=lambda x: -x[1])
        ) if acts else (p.get("most_common_action") or "-")

        player_rows += (
            "<tr>"
            f"<td>#{p['track_id']}</td>"
            f"<td>{_team_label(p.get('team'))}</td>"
            f"<td>{p.get('max_speed_mph', '-')}</td>"
            f"<td>{p.get('total_distance_yards', '-')}</td>"
            f"<td>{p.get('most_common_action', '-')}</td>"
            f"<td>{act_str}</td>"
            "</tr>"
        )

    # Play-by-play
    plays: list[dict[str, Any]] = []
    pbp_path = Path(play_by_play_path)
    if pbp_path.exists():
        try:
            plays = json.loads(pbp_path.read_text()).get("plays", [])
        except Exception:
            pass

    play_rows = ""
    total_duration = 0.0
    for i, play in enumerate(plays, 1):
        dur = play.get("duration_seconds", 0)
        total_duration += dur
        events = "; ".join(play.get("events", []))
        play_rows += (
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{play.get('start_frame', '-')}</td>"
            f"<td>{play.get('end_frame', '-')}</td>"
            f"<td>{dur:.1f}s</td>"
            f"<td>{play.get('play_type', '-')}</td>"
            f"<td class='events'>{events or '-'}</td>"
            "</tr>"
        )

    avg_play_dur = (total_duration / len(plays)) if plays else 0.0

    # Stage timings
    timing_rows = ""
    for stage, info in sorted(report.get("stage_timings", {}).items()):
        timing_rows += (
            "<tr>"
            f"<td>{stage}</td>"
            f"<td>{info['avg_ms']:.2f}</td>"
            f"<td>{info['calls']}</td>"
            f"<td>{info['total_ms']:.0f}</td>"
            "</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Football Vision — Game Report</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
         Helvetica, Arial, sans-serif; background: #0f1117; color: #e0e0e0;
         padding: 24px; line-height: 1.5; }}
  h1 {{ color: #4fc3f7; margin-bottom: 8px; }}
  h2 {{ color: #81d4fa; margin: 28px 0 12px; border-bottom: 1px solid #333;
       padding-bottom: 6px; }}
  .stats {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }}
  .stat {{ background: #1a1d28; border-radius: 8px; padding: 16px 24px;
           min-width: 160px; }}
  .stat .val {{ font-size: 28px; font-weight: 700; color: #4fc3f7; }}
  .stat .lbl {{ font-size: 13px; color: #999; }}
  .thumb img {{ max-width: 100%; border-radius: 8px; margin: 12px 0;
               border: 1px solid #333; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 20px; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #222; }}
  th {{ background: #1a1d28; color: #81d4fa; font-weight: 600;
       font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; }}
  tr:hover {{ background: #1a1d28; }}
  td.events {{ max-width: 300px; font-size: 12px; color: #aaa; }}
  .footer {{ margin-top: 32px; color: #555; font-size: 12px; }}
</style>
</head>
<body>
<h1>Football Vision — Game Report</h1>

<div class="stats">
  <div class="stat"><div class="val">{report.get('frames_processed', 0)}</div>
       <div class="lbl">Frames Processed</div></div>
  <div class="stat"><div class="val">{report.get('unique_tracks', 0)}</div>
       <div class="lbl">Unique Players</div></div>
  <div class="stat"><div class="val">{report.get('avg_players_per_frame', 0)}</div>
       <div class="lbl">Avg Players / Frame</div></div>
  <div class="stat"><div class="val">{len(plays)}</div>
       <div class="lbl">Plays Detected</div></div>
  <div class="stat"><div class="val">{avg_play_dur:.1f}s</div>
       <div class="lbl">Avg Play Duration</div></div>
</div>

{thumb_html}

<h2>Player Summary</h2>
<table>
<thead><tr>
  <th>ID</th><th>Team</th><th>Top Speed (mph)</th><th>Distance (yd)</th>
  <th>Primary Action</th><th>Action Breakdown</th>
</tr></thead>
<tbody>{player_rows}</tbody>
</table>

<h2>Play-by-Play Timeline</h2>
<table>
<thead><tr>
  <th>#</th><th>Start</th><th>End</th><th>Duration</th><th>Type</th><th>Events</th>
</tr></thead>
<tbody>{play_rows if play_rows else '<tr><td colspan="6">No plays detected</td></tr>'}</tbody>
</table>

<h2>Stage Timings</h2>
<table>
<thead><tr><th>Stage</th><th>Avg (ms)</th><th>Calls</th><th>Total (ms)</th></tr></thead>
<tbody>{timing_rows if timing_rows else '<tr><td colspan="4">-</td></tr>'}</tbody>
</table>

<div class="footer">Generated by football-vision</div>
</body>
</html>"""

    out.write_text(html)
    logger.info("HTML report saved to %s", out)
    return out
