"""
app/gradio_app.py
─────────────────────
Gaffer v4.2 — Football Tactical Analysis (computer-vision pipeline), web UI.

Two ways in:
  - Analyze     : pick a pre-calibrated match -> instant dashboard.
  - Upload & Calibrate : upload a clip, MARK pitch points on 2-4 frames right
                         in the browser (click a landmark on the frame, guided
                         by a reference pitch diagram), then get the full
                         analysis: a side-by-side footage|minimap video + the
                         tactical dashboard.

No LLM in this path -- the analyst/commentary modules still live in the repo
but this product surface is pure CV. Runs CPU-only.

    uv run python app/gradio_app.py
"""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import gradio as gr

from gaffer import config
from gaffer.analyst import explorer_data as ed
from gaffer.analyst.clip_finder import export_clip
from gaffer.analyst.match_bundle import build_bundle
from gaffer.calibration import web_calibration as wc
from gaffer.output.tactical_video import render_side_by_side
from gaffer.video.loader import VideoLoader
from gaffer.video.writer import VideoWriter
from gaffer.viz.dashboard import build_dashboard

_OUT = config.OUTPUTS_DIR / "app"
_PLAYBACK_DIR = _OUT / "playback"
_UPLOAD_DIR = config.DATA_DIR / "test_clips" / "uploads"
_UPLOAD_CALIB_DIR = config.DATA_DIR / "calibration" / "uploads"
_MAX_UPLOAD_S = 90
_EPISODE_HEADERS = ["ID", "Team", "Start", "End", "Duration", "Outcome", "Narrative"]
_DASH_SECTIONS = [
    ("possession.png", "Possession timeline"), ("space_control.png", "Space control"),
    ("team_heatmaps.png", "Team heatmaps"), ("player_heatmaps.png", "Player heatmaps"),
    ("pass_networks.png", "Pass networks"), ("pressure_map.png", "Pressure map"),
]


def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _fresh_url(path) -> str | None:
    if path is None:
        return None
    src = Path(path)
    _PLAYBACK_DIR.mkdir(parents=True, exist_ok=True)
    dst = _PLAYBACK_DIR / f"{src.stem}_{uuid.uuid4().hex[:8]}{src.suffix}"
    shutil.copyfile(src, dst)
    return str(dst)


def _dashboard_gallery(out_dir: Path):
    return [(str(out_dir / "assets" / fn), title)
            for fn, title in _DASH_SECTIONS if (out_dir / "assets" / fn).exists()]


def _results_for(bundle, clip_path, out_dir: Path):
    """Shared: build dashboard + side-by-side, return the outputs both entry
    points populate (dashboard gallery/file, side-by-side video, episodes,
    states, status)."""
    index = build_dashboard(bundle, out_dir)
    sbs = render_side_by_side(bundle, clip_path, out_dir / "side_by_side.mp4")
    rows, ids = ed.episode_rows(bundle)
    status = (f"{len(bundle.run.episodes)} episodes | {bundle.match_report.total_passes} passes | "
              f"possession {bundle.possession.get('teamA_pct', 0):.0f}/"
              f"{bundle.possession.get('teamB_pct', 0):.0f}")
    return (_dashboard_gallery(out_dir), str(index), _fresh_url(sbs) if sbs else None,
            rows, bundle, str(clip_path), ids, status)


# ── Analyze tab (pre-calibrated) ───────────────────────────────────────────

def on_analyze(clip_stem, progress=gr.Progress()):
    if not clip_stem:
        return [], None, None, [], None, None, [], "Pick a match first."
    clip_path = config.DATA_DIR / "test_clips" / f"{clip_stem}.mp4"
    calib = config.DATA_DIR / "calibration" / f"{clip_stem}.json"
    progress(0.2, desc="Analyzing (cached if available)...")
    bundle = build_bundle(clip_path, calib)
    progress(0.7, desc="Building dashboard + side-by-side video...")
    return _results_for(bundle, str(clip_path), _OUT / "dashboard" / clip_stem)


# ── Upload & Calibrate wizard ──────────────────────────────────────────────

def _trim_to_cap(src: Path, dst: Path, max_s: float) -> tuple[float, bool]:
    """Copy src -> dst, trimming to the first max_s seconds if the upload is
    longer (same VideoLoader/VideoWriter cut pattern clip_finder.export_clip
    uses). Returns (original_duration_s, trimmed) so the caller can tell the
    user what happened -- auto-trimming beats silently rejecting a clip that's
    otherwise perfectly usable, which is what a hard reject used to do here."""
    with VideoLoader(str(src)) as loader:
        orig_dur = loader.total_frames / loader.fps
        if orig_dur <= max_s + 0.5:
            shutil.copyfile(src, dst)
            return orig_dur, False
        n_frames = int(max_s * loader.fps)
        with VideoWriter(dst, fps=loader.fps, width=loader.width, height=loader.height) as writer:
            for _, frame in loader.frames(start=0, count=n_frames):
                writer.write(frame)
    return orig_dur, True


_MIN_ANCHORS = 2   # user's explicit ask: >= 2 calibrated frames, never just 1


def on_upload_start(video, progress=gr.Progress()):
    """Copy (trimming if needed) the upload, suggest moments to calibrate
    (from camera-cut detection), show the first one. Every failure path
    reports through up_status, which sits directly under the Start button --
    not buried below the (still-empty) preview images, which is what made an
    earlier "clip too long" rejection easy to miss entirely."""
    empty = ("**Upload a clip first.**", None, None, None, None,
              gr.update(interactive=False), gr.update(interactive=False),
              gr.update(interactive=False))
    if not video:
        return empty
    src = Path(video)
    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in src.stem)[:40] or "upload"
    clip_path = _UPLOAD_DIR / f"{stem}.mp4"

    progress(0.1, desc="Preparing clip...")
    orig_dur, trimmed = _trim_to_cap(src, clip_path, _MAX_UPLOAD_S)
    with VideoLoader(str(clip_path)) as v:
        fps = v.fps
        duration_s = v.total_frames / v.fps

    progress(0.4, desc="Detecting camera shots...")
    suggestions = wc.detect_anchor_frames(clip_path)
    # sugg_idx=1, not 0: suggestions[0] is already being shown below, so the
    # NEXT jump (via Skip/Save) should land on suggestions[1] -- leaving this
    # at 0 was a real bug: the first Skip/Save re-landed on the same frame
    # instead of advancing, silently defeating the whole point of the button.
    wiz = {"clip_path": str(clip_path), "stem": stem, "fps": fps, "duration_s": duration_s,
           "suggestions": suggestions, "sugg_idx": 1, "cur_frame_idx": suggestions[0],
           "placed": {}, "skipped": [], "anchors_done": []}
    frame_bgr, _ = wc.read_frame(clip_path, suggestions[0])
    target = wc.next_landmark({}, set())
    trim_note = (f"**Clip trimmed to the first {_MAX_UPLOAD_S:.0f}s** (upload was {orig_dur:.0f}s) "
                 f"for CPU-only processing time.\n\n" if trimmed else "")
    status = trim_note + _status_line(wiz)
    return (status, _rgb(wc.annotate_frame(frame_bgr, {}, target)), _rgb(wc.reference_overlay(target)),
            _prompt(wiz, target), wiz, gr.update(interactive=True), gr.update(interactive=True),
            gr.update(interactive=True, minimum=0, maximum=duration_s, value=suggestions[0] / fps))


def _status_line(wiz) -> str:
    n = len(wiz["anchors_done"])
    tag = "OK -- ready to Finish" if n >= _MIN_ANCHORS else f"need >= {_MIN_ANCHORS}"
    fps = wiz["fps"]
    used = {a["frame_idx"] for a in wiz["anchors_done"]}
    sugg_left = [s / fps for s in wiz["suggestions"] if s not in used]
    sugg_str = ""
    if sugg_left:
        times_str = ", ".join(f"{t:.0f}s" for t in sugg_left)
        sugg_str = f" Suggested moments left to try: {times_str}."
    return f"**Anchors saved: {n}** ({tag}).{sugg_str}"


def _prompt(wiz, target, extra=""):
    t = wiz["cur_frame_idx"] / wiz["fps"]
    head = f"**Calibrating the frame at {t:.1f}s.** "
    if target:
        head += (f"Click **{target}** on the frame. Match it using the red marker on the "
                 f"pitch diagram (right) -- not by eye. Skip landmarks you can't clearly see; "
                 f"if barely anything is visible here, use the slider to scrub to a clearer "
                 f"moment, or click **Skip this frame**.")
    else:
        head += "All visible landmarks placed."
    mean = _gate_readout(wiz)
    return head + ("\n\n" + mean if mean else "") + (("\n\n" + extra) if extra else "")


def _gate_readout(wiz):
    H, mean_e, max_e, valid = wc.compute_anchor(wiz["placed"])
    if mean_e is None:
        return f"_{len(wiz['placed'])} points placed (need >= {wc.MIN_POINTS})._"
    tag = "PASS" if valid else f"needs < {wc.GATE_PX:.0f}px"
    return f"_Reprojection: **{mean_e:.1f}px** mean ({tag}), {len(wiz['placed'])} points._"


def _redraw(wiz):
    frame_bgr, _ = wc.read_frame(wiz["clip_path"], wiz["cur_frame_idx"])
    target = wc.next_landmark(wiz["placed"], set(wiz["skipped"]))
    return (_rgb(wc.annotate_frame(frame_bgr, wiz["placed"], target)),
            _rgb(wc.reference_overlay(target, wiz["placed"])), _prompt(wiz, target))


def _jump_to_next_suggestion(wiz):
    """After saving/skipping a frame, offer the next un-visited suggested
    moment (if any) as a convenience -- purely a starting point, the slider
    still lets the user go anywhere. Advances sugg_idx past used ones."""
    used = {a["frame_idx"] for a in wiz["anchors_done"]}
    while wiz["sugg_idx"] < len(wiz["suggestions"]) and wiz["suggestions"][wiz["sugg_idx"]] in used:
        wiz["sugg_idx"] += 1
    if wiz["sugg_idx"] < len(wiz["suggestions"]):
        wiz["cur_frame_idx"] = wiz["suggestions"][wiz["sugg_idx"]]
        wiz["sugg_idx"] += 1
    wiz["placed"], wiz["skipped"] = {}, []


def on_click(evt: gr.SelectData, wiz):
    if not wiz:
        return None, None, "Start calibration first.", wiz
    target = wc.next_landmark(wiz["placed"], set(wiz["skipped"]))
    if target is not None and evt.index is not None:
        x, y = int(evt.index[0]), int(evt.index[1])
        wiz["placed"][target] = [x, y]
    f, r, p = _redraw(wiz)
    return f, r, p, wiz


def on_skip_landmark(wiz):
    """Skip the current LANDMARK (this one point isn't visible), staying on
    the same frame."""
    if wiz:
        target = wc.next_landmark(wiz["placed"], set(wiz["skipped"]))
        if target:
            wiz["skipped"].append(target)
    f, r, p = _redraw(wiz)
    return f, r, p, wiz


def on_undo(wiz):
    if wiz and wiz["placed"]:
        last = list(wiz["placed"])[-1]
        wiz["placed"].pop(last, None)
    f, r, p = _redraw(wiz)
    return f, r, p, wiz


def on_scrub(t_seconds, wiz):
    """Move to an arbitrary moment in the clip -- the fix for the exact trap
    a real user hit: an auto-suggested frame with almost nothing visible, and
    no way to reach a better one. Re-grabbing a frame resets placed points
    (pixel coordinates don't transfer between frames)."""
    if not wiz:
        return None, None, "Start calibration first.", wiz
    wiz["cur_frame_idx"] = max(0, min(int(round(t_seconds * wiz["fps"])), int(wiz["duration_s"] * wiz["fps"]) - 1))
    wiz["placed"], wiz["skipped"] = {}, []
    f, r, p = _redraw(wiz)
    return f, r, p, wiz


def on_skip_frame(wiz):
    """Give up on the CURRENT frame entirely (not just one landmark) --
    discards any points placed here without saving an anchor, and jumps to
    the next suggested moment (or just clears, leaving the slider free)."""
    if not wiz:
        return None, None, None, "Start calibration first.", wiz, ""
    _jump_to_next_suggestion(wiz)
    f, r, p = _redraw(wiz)
    slider_val = wiz["cur_frame_idx"] / wiz["fps"]
    return f, r, gr.update(value=slider_val), p, wiz, _status_line(wiz)


def on_save_anchor(wiz):
    """Save the current frame's points as a calibration anchor (must pass the
    reprojection gate), then offer the next suggested moment. Unlike the old
    "Next frame", this never blocks progress through the clip -- a failing
    frame is abandoned via Skip, not by refusing to move."""
    if not wiz:
        return None, None, None, "Start calibration first.", wiz, ""
    anchor = wc.build_anchor(wiz["cur_frame_idx"], wiz["placed"])
    if anchor is None:
        f, r, _ = _redraw(wiz)
        p = _prompt(wiz, wc.next_landmark(wiz["placed"], set(wiz["skipped"])),
                    "**Not enough good points yet** -- add more, or click **Skip this frame** "
                    "if nothing usable is visible here.")
        return f, r, gr.update(), p, wiz, _status_line(wiz)
    wiz["anchors_done"] = [a for a in wiz["anchors_done"] if a["frame_idx"] != anchor["frame_idx"]] + [anchor]
    _jump_to_next_suggestion(wiz)
    f, r, p = _redraw(wiz)
    slider_val = wiz["cur_frame_idx"] / wiz["fps"]
    extra = "" if len(wiz["anchors_done"]) >= _MIN_ANCHORS else \
        f"**Anchor saved.** Need >= {_MIN_ANCHORS} total -- scrub to another moment and mark it too."
    return f, r, gr.update(value=slider_val), (p + ("\n\n" + extra if extra else "")), wiz, _status_line(wiz)


def on_finish(wiz, progress=gr.Progress()):
    empty = ([], None, None, [], None, None, [], "Start calibration first.")
    if not wiz:
        return empty
    anchors = list(wiz["anchors_done"])
    # include the current in-progress frame as a bonus if it independently passes
    cur = wc.build_anchor(wiz["cur_frame_idx"], wiz["placed"])
    if cur and cur["frame_idx"] not in {a["frame_idx"] for a in anchors}:
        anchors.append(cur)
    if len(anchors) < _MIN_ANCHORS:
        return ([], None, None, [], None, None, [],
                f"**Only {len(anchors)} calibrated frame(s) so far** -- Gaffer needs >= {_MIN_ANCHORS} "
                f"for accurate tracking across camera cuts. Scrub to a different moment, mark "
                f">= {wc.MIN_POINTS} good points, and click **Save anchor** again.")

    _UPLOAD_CALIB_DIR.mkdir(parents=True, exist_ok=True)
    calib = _UPLOAD_CALIB_DIR / f"{wiz['stem']}.json"
    import json
    calib.write_text(json.dumps(wc.assemble_calibration(anchors, f"{wiz['stem']}.mp4", wiz["fps"]), indent=2))

    progress(0.2, desc="Running the pipeline (detection -> tracking -> analytics)...")
    bundle = build_bundle(Path(wiz["clip_path"]), calib, force=True)
    progress(0.75, desc="Rendering dashboard + side-by-side video...")
    gallery, index, sbs, rows, bundle_out, clip_out, ids, _ = _results_for(
        bundle, wiz["clip_path"], _OUT / "dashboard" / wiz["stem"])
    return (gallery, index, sbs, rows, bundle_out, clip_out, ids,
            f"**Done** -- {len(anchors)} anchors used. Open the **Dashboard** tab to see the results.")


# ── Episodes tab ───────────────────────────────────────────────────────────

def on_select_episode(evt: gr.SelectData, bundle, episode_ids):
    if bundle is None or not episode_ids:
        return None, "Analyze a match first.", "", ""
    ep = ed.find_episode(bundle, episode_ids[evt.index[0]])
    tlabel = "Team A" if ep.team == "teamA" else "Team B"
    detail = (f"**Episode #{ep.episode_id} -- {tlabel}**\n\n{ep.narrative()}\n\n"
              f"Duration: {ep.duration_s}s | Outcome: {ep.outcome}\n\n{ed.explain_outcome(ep)}")
    evidence = "\n".join(f"- {l}" for l in ed.evidence_lines(ep)) or "*(no highlight events)*"
    return ep.episode_id, detail, evidence, ed.preceding_episode_summary(bundle, ep.episode_id)


def on_watch_clip(bundle, clip_path, episode_id):
    if bundle is None or clip_path is None or episode_id is None:
        return None
    ep = ed.find_episode(bundle, episode_id)
    return _fresh_url(export_clip(clip_path, ep.start_time_s, ep.end_time_s))


# ── Layout ────────────────────────────────────────────────────────────────

with gr.Blocks(title="Gaffer -- Football Tactical Analysis") as demo:
    gr.Markdown(
        "# Gaffer -- Football Tactical Analysis\n"
        "Broadcast footage -> detection -> tracking -> team ID -> ball -> pitch "
        "calibration -> bird's-eye projection -> tactical analytics."
    )
    bundle_state = gr.State()
    clip_path_state = gr.State()
    episode_ids_state = gr.State([])
    selected_episode_state = gr.State()
    wiz_state = gr.State()

    with gr.Tabs():
        with gr.Tab("Analyze"):
            with gr.Row():
                clip_dd = gr.Dropdown(choices=ed.list_available_clips(), label="Pre-analyzed match", scale=3)
                analyze_btn = gr.Button("Analyze", variant="primary", scale=1)
            analyze_status = gr.Markdown()

        with gr.Tab("Upload & Calibrate"):
            gr.Markdown(
                "Upload a short clip (<=90s), then **mark pitch points on at least 2 frames** "
                "(more for clips with camera cuts). For each prompted landmark, click that spot "
                "on the frame (left); the pitch diagram (right) shows exactly which point it "
                "wants. Aim for **>= 6 well-spread points** and a reprojection under 10px. If a "
                "frame doesn't show enough of the pitch, **scrub the slider** to a clearer moment "
                "or **skip the frame** entirely -- you're never stuck on one frame."
            )
            up_video = gr.Video(label="Upload clip", sources=["upload"])
            up_start = gr.Button("Start calibration", variant="primary")
            up_status = gr.Markdown()   # prominent, right under the button -- not buried below the previews
            up_slider = gr.Slider(0, 1, value=0, step=0.5, label="Frame time (scrub to find a clear view)",
                                  interactive=False)
            with gr.Row():
                up_frame = gr.Image(label="Click the landmark on the frame", interactive=False)
                up_ref = gr.Image(label="Pitch reference (red = current target)", interactive=False)
            up_prompt = gr.Markdown()
            with gr.Row():
                up_skip = gr.Button("Skip landmark", interactive=False)
                up_undo = gr.Button("Undo last", interactive=False)
                up_skip_frame = gr.Button("Skip this frame (nothing usable)")
                up_save = gr.Button("Save anchor")
                up_finish = gr.Button("Finish & analyze", variant="primary")

        with gr.Tab("Dashboard"):
            sbs_video = gr.Video(label="Footage + bird's-eye minimap")
            dash_gallery = gr.Gallery(label="Tactical visualizations", columns=2, height=520, object_fit="contain")
            dash_file = gr.File(label="Download full dashboard (self-contained HTML)")

        with gr.Tab("Episodes"):
            with gr.Row():
                with gr.Column(scale=2):
                    episodes_df = gr.Dataframe(headers=_EPISODE_HEADERS, interactive=False,
                                               label="Tactical episodes (click a row)")
                with gr.Column(scale=1):
                    detail_md = gr.Markdown("Analyze a match, then click an episode.")
                    evidence_md = gr.Markdown()
                    gr.Markdown("**Preceding possession:**")
                    preceding_md = gr.Markdown()
                    watch_btn = gr.Button("Watch Clip")
                    episode_video = gr.Video(label="Episode Clip")

    # Results sink shared in SHAPE by both entry points (gallery, dashboard file,
    # side-by-side video, episodes, states) but each targets its OWN status
    # component -- on_finish's failures land in the Upload tab the user is
    # actually looking at, not a status line on the Analyze tab.
    _results_common = [dash_gallery, dash_file, sbs_video, episodes_df,
                       bundle_state, clip_path_state, episode_ids_state]

    analyze_btn.click(fn=on_analyze, inputs=[clip_dd], outputs=_results_common + [analyze_status])

    up_start.click(fn=on_upload_start, inputs=[up_video],
                   outputs=[up_status, up_frame, up_ref, up_prompt, wiz_state,
                            up_skip, up_undo, up_slider])
    up_frame.select(fn=on_click, inputs=[wiz_state], outputs=[up_frame, up_ref, up_prompt, wiz_state])
    up_skip.click(fn=on_skip_landmark, inputs=[wiz_state], outputs=[up_frame, up_ref, up_prompt, wiz_state])
    up_undo.click(fn=on_undo, inputs=[wiz_state], outputs=[up_frame, up_ref, up_prompt, wiz_state])
    up_slider.release(fn=on_scrub, inputs=[up_slider, wiz_state],
                      outputs=[up_frame, up_ref, up_prompt, wiz_state])
    up_skip_frame.click(fn=on_skip_frame, inputs=[wiz_state],
                        outputs=[up_frame, up_ref, up_slider, up_prompt, wiz_state, up_status])
    up_save.click(fn=on_save_anchor, inputs=[wiz_state],
                  outputs=[up_frame, up_ref, up_slider, up_prompt, wiz_state, up_status])
    up_finish.click(fn=on_finish, inputs=[wiz_state], outputs=_results_common + [up_status])

    episodes_df.select(fn=on_select_episode, inputs=[bundle_state, episode_ids_state],
                       outputs=[selected_episode_state, detail_md, evidence_md, preceding_md])
    watch_btn.click(fn=on_watch_clip, inputs=[bundle_state, clip_path_state, selected_episode_state],
                    outputs=[episode_video])


if __name__ == "__main__":
    demo.launch(allowed_paths=[str(config.OUTPUTS_DIR.resolve()), str(config.DATA_DIR.resolve())])
