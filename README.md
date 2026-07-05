# Gaffer — Football Tactical Analysis from Broadcast Video

> A computer-vision pipeline that turns broadcast football footage into
> structured spatial analytics — a bird's-eye minimap, player/team heatmaps,
> pass networks, possession timelines, pressure maps, space control, and
> tactical episodes — assembled into a single shareable match dashboard.
> Runs locally, CPU-only, no cloud.

Most open-source football-CV projects stop at YOLO + tracking + a minimap.
Gaffer's focus is what comes *after* projection: turning tracked positions into
the tactical analytics an analyst actually reads, and presenting them as one
coherent match report you can open in a browser.

---

## Pipeline

```
Broadcast video
   → Player / ball detection      (fine-tuned YOLO)
   → Multi-object tracking        (ByteTrack)
   → Team classification          (jersey-colour k-means)
   → Ball tracking                (candidate filter + world-model priors)
   → Pitch calibration            (homography from marked pitch landmarks)
   → Dynamic homography           (multi-anchor + optical-flow propagation)
   → Bird's-eye projection        (players → pitch metres)
   → Tactical analytics           (possession, Voronoi space control,
                                    pressing, passes, overloads, episodes)
   → Visualizations + dashboard + side-by-side minimap video
```

---

## Install

```bash
# Windows
winget install astral.uv
uv sync

# sanity-check the toolchain (YOLO, OpenVINO, OpenCV, ffmpeg)
uv run python scripts/day0_verify.py
```

Everything is local and CPU-friendly. No paid APIs, no cloud, no GPU required
(a fine-tuned detector runs via OpenVINO on CPU/Intel).

---

## The one concept you need: calibration

To place players on a pitch, Gaffer needs a **homography** — the mapping from
image pixels to real pitch metres. You provide it once per clip by **marking a
handful of known pitch landmarks** (penalty-box corners, the penalty spot, the
centre spot, …) on a frame. Gaffer solves the homography from those
correspondences.

Two rules that make or break it:

- **Spread your points.** Points all along one line (e.g. only the goal line)
  are collinear and give a degenerate, useless homography. Always include the
  penalty-box *front* corners and the penalty spot — they give the depth spread
  that conditions the solve. Gaffer reports a **reprojection error**; aim for
  **under 10px mean** (a few px is excellent).
- **One anchor per camera shot.** A broadcast clip cuts between cameras. A
  single homography is only valid for the shot it was marked on. For clips with
  cuts, mark **2-4 frames** (one per distinct shot); Gaffer snaps to the
  nearest anchor per frame and propagates between them under camera motion.
  Where no calibration is trusted for a passage, the minimap shows an honest
  **TRACKING LOST** state instead of drawing wrong positions.

---

## Path A — the web app (upload → mark points → results)

```bash
uv run python app/gradio_app.py       # opens at http://127.0.0.1:7860
```

**Tab 1 · Analyze** — pick a pre-calibrated match from the dropdown and click
**Analyze**. Instant: the Dashboard and Episodes tabs fill in, plus a
side-by-side footage|minimap video.

**Tab 2 · Upload & Calibrate** — analyze *your own* clip, entirely in the
browser:

1. **Upload** a clip (≤ 90s) and click **Start calibration**. Gaffer detects
   the shots and suggests moments to mark, starting on the first one.
2. For each frame you'll see the **frame on the left** and a **pitch diagram on
   the right** with the current target landmark circled in red. **Click that
   exact spot on the frame.** Read the diagram to know *which* point it wants
   (which goal, which side, near/far box corner) — don't guess from what looks
   like "top/bottom" on screen, because a perspective camera doesn't match the
   diagram's top-down convention.
   - **Skip landmark** — the point isn't visible in this frame.
   - **Undo last** — remove your last click.
   - The live **reprojection readout** tells you when your points are good
     (aim for ≥ 6 points, < 10px).
   - If the current frame doesn't show enough of the pitch, **scrub the
     slider** to any other moment in the clip — this resets the points for the
     new frame but never blocks you. You're never stuck on one frame the way
     an earlier version could leave you.
3. **Save anchor** once the frame passes the reprojection check, or **Skip
   this frame (nothing usable)** to abandon it and jump to the next suggested
   moment. Gaffer requires **≥ 2 saved anchors** before it will analyze —
   scrub to a different moment and save a second one (even within the same
   shot, two anchors reduce projection drift over one). The status line always
   shows how many anchors you have and how many you still need.
4. **Finish & analyze** once you have ≥ 2 anchors. Gaffer runs the full
   pipeline and fills the Dashboard, Episodes, and side-by-side video tabs.

> The calibration marking is a manual, human-in-the-loop step by design — it's
> what makes the geometry trustworthy. (An automatic pitch-keypoint model to
> remove it is scaffolded in `notebooks/06_pitch_keypoints.ipynb`, pending a
> training run.)

**Tab 3 · Dashboard** — the side-by-side minimap video, the six visualization
panels, and a **Download** button for the full self-contained dashboard HTML
(one file, images embedded — shareable as-is).

**Tab 4 · Episodes** — every tactical episode (recovery → overload → line-break
→ …) as a clickable table; select one to see its evidence and **Watch Clip**
(the exact footage cut around it).

---

## Path B — the command line

```bash
# 1. calibrate a clip (interactive: click landmarks; a reference pitch diagram
#    shows which point is which). Multi-shot clips: add --append per shot.
uv run python scripts/collect_calibration.py path/to/clip.mp4
uv run python scripts/collect_calibration.py path/to/clip.mp4 --suggest-shots   # find cut timestamps
uv run python scripts/collect_calibration.py path/to/clip.mp4 --time 56 --append  # a second anchor

# 2. analyze -> one shareable dashboard
uv run python scripts/analyze_match.py path/to/clip.mp4
#    -> outputs/dashboard/<clip>/index.html   (double-click to open)

# 3. (optional) individual artifacts
uv run python scripts/build_dashboard.py path/to/clip.mp4          # dashboard only
uv run python scripts/render_analytics_demo.py path/to/clip.mp4    # annotated bird's-eye video overlay
```

Pre-calibrated clips ship in `data/test_clips/` (e.g. `tactical_playlist_1.mp4`
— the richest demo, 24 episodes) so you can run steps 2-3 immediately with no
calibration.

---

## Outputs

| Output | How | What it is |
|---|---|---|
| **Match dashboard** | `analyze_match.py` / app | One self-contained HTML: possession strip, space-control charts, team & player heatmaps, pass networks, pressure map, per-episode cards |
| **Side-by-side video** | app / `gaffer/output/tactical_video.py` | Footage beside the projected bird's-eye minimap, frame-for-frame |
| **Annotated video** | `render_analytics_demo.py` | Live overlay: minimap inset, Voronoi, possession/pressing HUD, event ticker |
| **Individual PNGs** | `gaffer/viz/*` | Each visualization is a plain `(bundle, out_path)` function |

Analysis is cached per clip (`gaffer/analyst/_cache/`), so the dashboard and
videos regenerate instantly after the first (multi-minute) detection pass;
`--force` re-runs detection.

---

## Project structure

```
gaffer/
  detection/     YOLO detector + jersey-colour team classifier
  tracking/      ByteTrack, ball tracker, world-model ball priors
  calibration/   homography (manual + optical-flow propagation), web_calibration
  analytics/     possession, space control, pressing, passing, episodes, roles
  viz/           heatmaps, pass networks, dashboard, ...          (v4.0)
  output/        minimap, analytics overlay, side-by-side video
  analysis/      headless pipeline runner (one detection pass → everything)
app/             Gradio interface (Analyze / Upload & Calibrate / Dashboard / Episodes)
scripts/         analyze_match, build_dashboard, collect_calibration, demos
notebooks/       exploration + the pitch-keypoint training notebook
data/            test clips, calibrations, pitch template
```

---

## Tech stack

- **Detection**: YOLOv11 (Ultralytics), OpenVINO for CPU/Intel inference
- **Tracking**: ByteTrack (supervision)
- **Geometry**: OpenCV homography + optical-flow propagation, NumPy/SciPy (Voronoi, ConvexHull)
- **Visualization**: mplsoccer + matplotlib, OpenCV
- **UI**: Gradio
- Built and validated CPU-only (Intel Core Ultra 9, 32 GB, Windows 11).

---

## Limitations (honest)

- Tracking is broadcast-grade, not tracking-data-grade: identity switches on
  camera cuts are common, so per-player stats favour aggregate patterns over
  exact per-touch counts.
- Analytics accuracy depends on calibration quality and on the camera staying
  near a marked shot. Multi-anchor calibration handles cuts; passages with no
  trusted calibration are shown as gaps, not guessed.
- Sparse detections (e.g. low pass counts on some clips) reflect what the
  vision layer actually confirmed, not a full event feed — surfaced, not hidden.

---

## Experimental extras (outside the core CV product)

A local-LLM layer — grounded natural-language match Q&A and episode commentary
— lives under `gaffer/analyst/` with its own scripts (`ask_gaffer.py`,
`commentate.py`, `render_commentary_video.py`). It's kept for experimentation
but is deliberately separate from the computer-vision pipeline above.
