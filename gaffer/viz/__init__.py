"""
gaffer/viz — v4.0 visualization layer.

Static, publication-style match visuals rendered from a cached MatchBundle's
timelines (no video re-run needed): team/player heatmaps, pass networks,
possession strip, pressure map, space-control charts, episode minimaps.
mplsoccer/matplotlib for the analyst-style PNGs; cv2 (PitchModel) where we
composite onto the existing pitch template. Every renderer returns None
instead of fabricating a figure when the bundle lacks the needed data.
"""
