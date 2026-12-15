"""Replay: offline simulation of recorded data. The well is run once
through the same cached pipeline as Predict well (common.cached_run, same cache key), and core.replay turns that run
into one payload (cached). Playback, the chart, the status at the bit and the scores above the bit all run in the
browser player (ui/replay_player.py); this script reruns only when the well changes and once at the end of the
well, when it writes the one history row (mode: replay)."""
import streamlit as st

from core import export, pipeline, texts, validation
from ui import chart_guide, common, page_art, replay_player, replay_style

pkg = common.package()
NBH = texts.NBH
K = pkg.K
st.html(replay_style.CSS)  # sent on its own: st.html drops a <style> mixed with markup
st.html(page_art.CSS)  # the page illustration in the header
st.html(chart_guide.CSS)  # the key row and "How to read this chart" inside the player (UAT C-10, C-32)

_INFO = ('<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
         'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" '
         'cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>')
with st.container(key="rp_hero"):  # header card: text | illustration (ui/page_art.py)
    with st.container(key="pa_text"):
        st.title("Replay")
        # UAT C-28
        st.markdown(f'<p class="rp-lead">Watch a recorded well being drilled, depth by depth. A switches on after the '
                    f'first {K:g} m; B follows the bit.</p><span class="rp-offline">{_INFO}{texts.REPLAY_BANNER}</span>',
                    unsafe_allow_html=True)
    with st.container(key="pa_art"):
        page_art.hero_art("replay")  # drilled above the bit, not yet below; the bit moves down metre by metre
# UAT C-29: no "How replay works" - the drawing, the slider marker and the chart guide (in the player) cover it


def _demo():
    raw = common.read_csv_bytes(common.demo_bytes())
    md5 = common.file_md5(common.demo_bytes())
    mapping = {x: x for x in validation.TEMPLATE_COLUMNS}
    # same cache key as the Predict well demo (identity mapping, default units)
    key = (md5, tuple(sorted(mapping.items())))
    units_t, bin_1m = tuple(sorted(validation.DEFAULT_UNITS.items())), False
    return dict(key=key, units_t=units_t, bin_1m=bin_1m, frame=pipeline.apply_mapping(raw, mapping),
                file_name="f4_demo.csv", kind="demo")


# wells: the demo, plus the last well run on Predict well in this session when it has actual ROP
WELLS = {f"Demo F{NBH}4": _demo()}
skipped = None
if st.session_state.get("pw_last"):
    last = dict(st.session_state["pw_last"], kind="upload")
    r = common.cached_run(last["key"], last["units_t"], last["bin_1m"], last["frame"])  # same entry as Predict well
    if r is not None and r.ok and r.adapt.has_actual:
        WELLS[f"Last uploaded well: {last['file_name']}"] = last
    else:
        skipped = last["file_name"]

chosen = (st.session_state.get("rp_player") or {}).get("well")
well = chosen if chosen in WELLS else next(iter(WELLS))
w = WELLS[well]
key, units_t, bin_1m = w["key"], w["units_t"], w["bin_1m"]
md5 = key[0]
# While the well is predicted and the replay prepared (more than 0.25 s), the skeleton of the player
with common.skeleton("player", st.empty(), label="Preparing the replay…"):
    run = common.cached_run(key, units_t, bin_1m, w["frame"])
    ok = run is not None and run.ok and run.adapt.has_actual
    payload = replay_player.cached_payload(key, units_t, bin_1m, run, pkg) if ok else None
if not ok:
    st.warning("Warning: replay disabled. This well has no actual ROP, so there is nothing to reveal above the bit.",
               icon=":material/warning:")
    st.stop()
run_id = f"{md5}|{common.file_md5(repr((key, units_t, bin_1m)).encode())[:10]}"
res = replay_player.player(payload, WELLS, well, run_id)
if skipped:
    st.caption(f"The last uploaded well ({skipped}) has no actual ROP, so it cannot be replayed.")

# end of the well: the player sends "ended" once; one history row per well and session (mode: replay)
done_key = f"rp_ended_{run_id}"
if res.get("ended") == run_id:
    done = st.session_state.setdefault("history_written", set())
    hk = ("replay", md5, units_t, bin_1m)
    if hk not in done:
        rec = pipeline.history_record(run, pkg, common.session_id(), "replay", file_name=w["file_name"], file_md5=md5)
        common.write_history(rec)
        done.add(hk)
    st.session_state[done_key] = True
if st.session_state.get(done_key):
    with st.container(key="rp_end"):
        c1, c2, c3 = st.columns([5, 1.6, 1.6], vertical_alignment="center")
        c1.markdown('<p class="rp-end-t">End of well. Results match Predict well ROP. One history row saved.</p>',
                    unsafe_allow_html=True)
        c2.download_button("Predictions CSV", export.predictions_csv(run.result), file_name="rop_replay_predictions.csv",
                           mime="text/csv", icon=":material/download:", width="stretch", on_click="ignore",
                           help="One row per depth: inputs, actual ROP, both predictions and the reliability flags.")
        c3.page_link("app_pages/history.py", label="Open history →", width="stretch")
