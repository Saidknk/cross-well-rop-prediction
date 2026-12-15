"""Layout pieces and browser components of the shared Streamlit layer (the pages and tests
import it through ui.common): the column-width
sensor, the view switch, the loading skeleton, the track-view size, cards, section headers, tables, messages, the
error summary and the sidebar status."""
import sys

sys.dont_write_bytecode = True  # never write bytecode next to scripts_v3

import contextlib  # noqa: E402
import functools  # noqa: E402
import html  # noqa: E402
import threading  # noqa: E402

import streamlit as st  # noqa: E402

from core import charts, loading, texts  # noqa: E402
from ui.state import package  # noqa: E402


NOT_MAPPED = "— not mapped —"


# ------------------------------------------------------------------ page-column width
# A Streamlit components v2 element (built into Streamlit 1.65, no package; runs on this page only) measures the
# width of the page column and reports it, in 16 px steps, only when the Standard track view does not fit it.
# Each report reruns the page once; at widths where the chart fits nothing is sent and nothing reruns.
_WIDTH_JS = """
export default function(component) {
  const { parentElement, data, setStateValue } = component;
  const host = parentElement;
  host._ropNeed = data.need;
  host._ropSent = data.fit;
  if (host._ropObs) { host._ropReport(); return; }
  let timer = null;
  host._ropReport = () => {
    if (window.matchMedia('print').matches) return;  // printing reflows the page; never rerun for it
    const w = Math.floor(host.getBoundingClientRect().width);
    if (!w) return;
    const fit = w >= host._ropNeed ? 0 : Math.floor(w / 16) * 16;
    if (fit !== host._ropSent) { host._ropSent = fit; setStateValue('fit', fit); }
  };
  host._ropObs = new ResizeObserver(() => { clearTimeout(timer); timer = setTimeout(host._ropReport, 200); });
  host._ropObs.observe(host);
  host._ropReport();
}
"""
_width_sensor = st.components.v2.component("rop_column_width", html="<div></div>", js=_WIDTH_JS,
                                           isolate_styles=False)


# ------------------------------------------------------------------ Predict well toggles in the browser
# "Show all drilling inputs", "Show rolling and trailing mean" and "Show input effects (SHAP)" stay Streamlit's own
# st.toggle widgets (same label, switch, help "?" and place), but a click on them never reaches Streamlit: this
# script (a components v2 element, installed once per browser tab) takes the click in the capture phase, before
# Streamlit's handlers, keeps the three states in the tab and shows them on the page:
# - <html data-pw-i / data-pw-r / data-pw-w>: the switches drawn on or off (ui/predict_style.py, Streamlit's own
#   "on" look: track in the primary colour, thumb 14 px to the right), and the checkbox's checked state;
# - <html data-pw-v="irw">: the track view on screen (one view per toggle state, .st-key-pw_view_irw) and with it the
#   parts that go with it (input effects in sections 3 and 4, the rolling caveat, the matching download buttons).
# A view already in the page is shown at once (CSS only, no message to the server). Only the first time a state
# has no view yet (or after the track width or a zoom reset) the script asks the server for it once (trigger "need"):
# that reruns the chart section, which builds and sends the view; the old view stays on screen until the new one is
# drawn. The "?" help keeps its tooltip; a disabled toggle is left alone. Never sends a toggle value, so a toggle
# never reruns anything and never writes the history.
_SWITCH_JS = """
export default function(component) {
  const { data, setTriggerValue } = component;
  const W = window.__ropSwitch || (window.__ropSwitch = { i: false, r: false, w: false, wm: '', asked: '', at: 0,
                                                          timer: 0 });
  W.data = data; W.ask = setTriggerValue;
  const doc = document.documentElement;
  // as Streamlit's own widget state did: the SHAP toggle starts off for each file shown, and all three start off
  // again once the chart section has left the page (another page, or the upload step before a run)
  const state = () => ({ i: W.i, r: W.r && W.data.rl_ok, w: W.w && W.wm === W.data.md5 });
  const code = (s) => `${+s.i}${+s.r}${+s.w}`;
  const view = (c) => document.querySelector('.st-key-pw_view_' + c);
  const drawn = (c) => { const v = c && view(c); return !!(v && v.querySelector('canvas')); };
  const running = () => !!document.querySelector('[data-testid="stStatusWidget"]');
  const show = (c) => { if (doc.getAttribute('data-pw-v') !== c) doc.setAttribute('data-pw-v', c); };  // changes only
  const paint = () => {
    const s = state(), k = W.data.keys;
    doc.setAttribute('data-pw-i', +s.i); doc.setAttribute('data-pw-r', +s.r); doc.setAttribute('data-pw-w', +s.w);
    [[k.i, s.i], [k.r, s.r], [k.w, s.w]].forEach(([n, on]) => {
      const inp = document.querySelector(`.st-key-${n} [data-testid="stCheckbox"] input`); if (inp) inp.checked = on; });
  };
  const follow = () => {
    clearTimeout(W.timer);
    // another page: nothing to follow (the chart card, not the track view: an empty container is not in the page)
    if (!document.querySelector('.st-key-pwc_explore')) { W.i = W.r = W.w = false; doc.removeAttribute('data-pw-v'); return; }
    const c = code(state());
    // keeps watching while the chart card is in the page: a view drawn now may be an old one that the end of the
    // current run removes (a new track width), and then the new one is asked for
    if (drawn(c)) { show(c); W.timer = setTimeout(follow, 100); return; }
    // A view in the page but not drawn yet shows its skeleton (same place and size) until it is drawn
    if (view(c)) show(c);
    else if (!running()) {
      const now = performance.now(), tag = c + '|' + W.data.base;
      if (!view(c) && (W.asked !== tag || now - W.at > 5000)) { W.asked = tag; W.at = now; W.ask('need', c); }
      const shown = doc.getAttribute('data-pw-v');
      if (!drawn(shown)) { const b = W.data.built.find(drawn); if (b) show(b); }
    }
    W.timer = setTimeout(follow, 50);
  };
  if (!W.on) {
    W.on = true;
    const which = (e) => {
      const k = W.data && W.data.keys; const t = e.target;
      if (!k || !t || !t.closest || t.closest('[data-testid="stTooltipIcon"]')) return null;
      const cb = t.closest('[data-testid="stCheckbox"]');  // the switch itself (the rolling card has the same key)
      if (!cb) return null;
      for (const n of ['i', 'r', 'w']) { const el = cb.closest('.st-key-' + k[n]);
        if (el) return cb.querySelector('input:disabled') ? null : n; }
      return null;
    };
    const flip = (n) => { if (n === 'w') { W.w = !state().w; W.wm = W.data.md5; } else W[n] = !W[n]; paint(); follow(); };
    document.addEventListener('click', (e) => { const n = which(e); if (!n) return;
      e.preventDefault(); e.stopPropagation(); flip(n); setTimeout(paint, 0); }, true);
    for (const t of ['pointerdown', 'pointerup', 'mousedown', 'mouseup', 'touchstart', 'touchend'])
      document.addEventListener(t, (e) => { if (which(e)) e.stopPropagation(); }, true);
    document.addEventListener('keydown', (e) => { if (e.key !== ' ') return; const n = which(e); if (!n) return;
      e.preventDefault(); e.stopPropagation(); if (!e.repeat) flip(n); }, true);
    document.addEventListener('keyup', (e) => { if (e.key === ' ' && which(e)) { e.preventDefault(); e.stopPropagation(); } }, true);
  }
  paint(); follow();
}
"""
_view_switch = st.components.v2.component("rop_view_switch", html="<div></div>", js=_SWITCH_JS,
                                          isolate_styles=False)


def view_switch(md5, rl_ok, built, base):
    """The browser side of the three Predict well toggles (see _SWITCH_JS). built: the toggle states whose view is in
    the page ("irw" codes, the first one shown until the script says otherwise); base: an id of the file and track
    width the views are drawn for. Returns the state the browser asks a view for (one run after its trigger), else
    None."""
    with st.container(key="sensor_pw_switch"):
        res = _view_switch(key="pw_switch", data={"md5": md5, "rl_ok": bool(rl_ok), "built": list(built),
                                                   "base": base, "keys": {"i": "pw_inputs", "r": "pw_rolling",
                                                                          "w": "pw_shap"}},
                           on_need_change=lambda: None)
    need = res.get("need")
    return need if isinstance(need, str) and len(need) == 3 and set(need) <= {"0", "1"} else None


SKELETON_DELAY = 0.25  # s: a wait shorter than this shows nothing (no flash of a skeleton)


@contextlib.contextmanager
def skeleton(kind, slot, *, label=None, now=False, **geo):
    """The one loading display of the app (no spinner, no box in a corner): the skeleton of the content
    being prepared, in its own place and size (ui/skeleton.py render: kind and its sizes). slot: where the content
    will be drawn. now=True (a track view): drawn at once into the view's container, in front of the chart; the CSS
    hides it as soon as the chart is drawn, so it also covers the browser's own drawing time. Otherwise (a wait on
    the server) slot is an st.empty just above the content: the skeleton appears only when the work lasts more
    than SKELETON_DELAY (drawn from a timer thread, as Streamlit's own spinner is), hides the older content after it
    meanwhile, and goes as soon as the work ends. label: a muted line shown inside the skeleton after 3 s. The
    pages use this, never st.spinner (UT-89)."""
    from ui import skeleton as sk

    if now:
        slot.html(sk.render(kind, label=label, **geo))
        yield
        return
    from streamlit.runtime.scriptrunner import add_script_run_ctx

    markup = sk.render(kind, label=label, wait=True, **geo)
    lock, state = threading.Lock(), {"done": False, "shown": False}

    def draw():
        with lock:
            if not state["done"]:
                slot.html(markup)
                state["shown"] = True
    timer = threading.Timer(SKELETON_DELAY, draw)
    add_script_run_ctx(timer)
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        with lock:
            state["done"] = True
            if state["shown"]:
                slot.html(sk.WAIT_DONE)


# the SHAP legend of a view whose input effects are not computed yet (a long well): the usual top 3 of the demo
_WHY_GUESS = ("depth_m", "torque", "inclination")


def track_geometry(run, preset, fit, inputs=True, rolling=False, why=False, top=None):
    """The size of a Predict well track view, for its skeleton: its tracks (kind, width) from the
    track widths of charts.build_track_view, its plot height and the rows of its legend (charts._legend, the same
    call), so the skeleton is exactly as tall as the chart. top: the top inputs of the SHAP track (why=True).
    run=None (before a prediction): a well with actual ROP, first scored depth unknown."""
    feats = list(top or _WHY_GUESS)[:3] if why else None
    P = charts.fit_preset(preset, fit, bool(feats))
    if not inputs:
        P = dict(P, rop=P["rop"] + 8 * (P["input"] + charts.SPACING), input=0)
    widths = charts._widths(P, feats)
    kinds = ["brush", "axis"] + ["input"] * (8 if P["input"] else 0) + ["rop"] + (["contrib"] if feats else []) + ["rel"]
    if run is None:
        show_em, d0 = True, 0.0
    else:
        has_actual = bool(run.result["rop"].notna().any()) if "rop" in run.result else False
        show_em, d0 = has_actual and run.adapt.early_mean_value is not None, float(run.adapt.d0)
    rows = _legend_rows(show_em, int(sum(widths)), d0, float(package().K), tuple(feats or ()), bool(rolling))
    return dict(widths=list(zip(kinds, widths[:len(kinds)])), plot_h=P["height"], legend_rows=rows, why=bool(feats),
                wide=preset == "wide")


@functools.lru_cache(maxsize=256)
def _legend_rows(show_em, total, d0, K, feats, rolling):
    """The rows of the legend inside the page chart: since UAT C-10 only the input-effect key (with SHAP); the
    series key and the guide are HTML above the chart."""
    if not feats:
        return 0
    legend = charts._legend(charts.TOKENS["light"], show_em, total, d0, K, why_feats=list(feats),
                            rolling=rolling, groups_on=False)
    return int(legend.height) // charts.LEGEND_ROW_PX


def column_fit(key, preset, with_contrib):
    """Page-column width in px when the track view preset does not fit it, else None. both
    presets are fitted, and the sensor is placed inside the chart card (it measures the width the chart has).
    The sensor always measures against the wider Why-on chart, so turning "Why this
    prediction" on or off does not change what it reports (no second rerun), and the fitted width of the other
    view is known in advance (fit_for, used to prepare that view in the background)."""
    sense = charts.total_width(charts.PRESETS[preset], True)
    last = st.session_state.get(f"_{key}_fit", -1)  # -1: not measured yet (the sensor then reports once, even 0)
    with st.container(key=f"sensor_{key}"):
        res = _width_sensor(key=key, data={"need": sense, "fit": last}, default={"fit": -1},
                            on_fit_change=lambda: None)
    v = res.get("fit")
    st.session_state[f"_{key}_fit"] = int(v) if v is not None else -1
    return fit_for(key, preset, with_contrib)


def fit_for(key, preset, with_contrib):
    """The fitted width of the track view (with or without the Why track) for the last measured column width."""
    fit = max(0, st.session_state.get(f"_{key}_fit", -1))
    need = charts.total_width(charts.PRESETS[preset], with_contrib)
    return fit if (fit and fit < need) else None  # both presets are fitted


def new_run():
    st.session_state["_card_n"] = 0


def card(name=None):
    """A white card: st.container(border=True) with a key, so the card CSS can find it. Unnamed cards
    are numbered in page order; cards inside a fragment pass a fixed name."""
    if name is None:
        st.session_state["_card_n"] = st.session_state.get("_card_n", 0) + 1
        name = str(st.session_state["_card_n"])
    return st.container(border=True, key=f"card_{name}")


def section(number, title, description):
    """Numbered section title with a one-line plain description (Predict well guided layout). the
    number sits in a filled accent circle; the heading text still reads "1 Choose data"."""
    st.markdown(f'<h3 class="rop-section"><span class="rop-num">{number}</span> {html.escape(title)}</h3>',
                unsafe_allow_html=True)
    st.caption(description)


def summary_card(sentences, title="Summary"):
    """Result summary card."""
    with st.container(key="summary_card"):
        st.markdown(f"**{title}**")
        st.markdown(" ".join(sentences))


def package_error_page(err):
    """Full-page package error. Nothing else renders."""
    if isinstance(err, loading.PackageError):
        body = (f"File: {err.file}  \nExpected MD5: `{err.expected}`  \nFound MD5: `{err.found}`  \n\n"
                "The app will not run with a changed model package. Restore the files in results_v3/package/ "
                "and restart.")
    else:
        body = f"{err}  \n\nThe app will not run with these library versions. Install requirements.txt and restart."
    st.error(body, icon=":material/error:", title="Error: package check failed")


# ------------------------------------------------------------------ compact table
def html_table(view, tips=None, right=(), mark=(), key="tbl"):
    """A compact HTML table that always fits its column: headers wrap, cells wrap, no horizontal scroll (used where
    st.dataframe would need it, e.g. History at 1366 px). tips: {column: tooltip} (title attribute, dotted
    underline); right: right-aligned (numeric) columns; mark: row positions to highlight with the accent tint.
    Every value is escaped. The block scrolls vertically past about 12 rows, with the header kept on top."""
    tips = tips or {}

    def th(c):
        tip = f' title="{html.escape(tips[c])}"' if c in tips else ""
        return (f'<th class="{"r" if c in right else ""}"{tip}><span class="{"rop-tip" if c in tips else ""}">'
                f'{html.escape(str(c))}</span></th>')
    rows = []
    for i, (_, r) in enumerate(view.iterrows()):
        cells = "".join(f'<td class="{"r" if c in right else ""}">{html.escape(str(v))}</td>' for c, v in r.items())
        rows.append(f'<tr class="{"sel" if i in mark else ""}">{cells}</tr>')
    st.markdown(f'<div class="rop-tbl-wrap" data-key="{html.escape(key)}"><table class="rop-tbl"><thead><tr>'
                f'{"".join(th(c) for c in view.columns)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ visible validation
def msg(kind, text_html):
    """One message under a field: kind "err" (red, must fix), "warn" (amber, valid but outside the typical
    data), "req" (accent hint) or "note". text_html is built by the caller with html.escape on every user value."""
    st.markdown(f'<p class="rop-msg rop-msg-{kind}">{text_html}</p>', unsafe_allow_html=True)


# Error summary with links that move the keyboard focus to the field (st.components.v2, part of Streamlit 1.65;
# runs on the page only). Texts are set with textContent, never as HTML.
_ERRSUM_JS = """
export default function(component) {
  const { parentElement, data } = component;
  parentElement.textContent = '';
  if (!data || !data.items || !data.items.length) return;
  const box = document.createElement('div');
  box.className = 'rop-errsum'; box.setAttribute('role', 'alert');
  const head = document.createElement('strong'); head.textContent = data.title; box.appendChild(head);
  const ul = document.createElement('ul');
  for (const it of data.items) {
    const li = document.createElement('li'); const a = document.createElement('a');
    a.href = '#'; a.textContent = it.text;
    a.addEventListener('click', ev => { ev.preventDefault();
      const f = document.querySelector('.st-key-' + it.key + ' input');
      if (f) { f.scrollIntoView({ block: 'center' }); f.focus(); } });
    li.appendChild(a); ul.appendChild(li);
  }
  box.appendChild(ul); parentElement.appendChild(box);
}
"""
_error_summary = st.components.v2.component("rop_error_summary", html="<div></div>", js=_ERRSUM_JS,
                                            isolate_styles=False)


def error_summary(items, key):
    """items: [(widget key, text)]. Shows "1 value needs fixing:" / "N values need fixing:" with one link per item."""
    n = len(items)
    title = f"{n} value{'s' if n != 1 else ''} need{'s' if n == 1 else ''} fixing:"
    _error_summary(key=key, data={"title": title, "items": [{"key": k, "text": t} for k, t in items]})


# Auto-scroll once to an anchor (UAT C-6 / C-34). st.components.v2 runs on the page itself (no iframe), so it can reach
# the anchor; the caller draws it only in the run right after the action (a flag popped from st.session_state), so a
# later rerun never scrolls again. Reduced motion: an instant jump.
_SCROLL_JS = """
export default function(component) {
  const { data } = component;
  if (!data || !data.target) return;
  const go = () => {
    const el = document.getElementById(data.target);
    if (!el) return false;
    const smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    el.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'start' });
    return true;
  };
  if (!go()) setTimeout(go, 300);
}
"""
_scroll = st.components.v2.component("rop_scroll_to", html="<div></div>", js=_SCROLL_JS, isolate_styles=False)


def anchor(name):
    """An empty element with id=name, the target of scroll_to."""
    st.html(f'<div id="{html.escape(name)}" class="rop-anchor"></div>')


def scroll_to(name, key):
    """Scroll the page to anchor(name) once (call it only in the run that should scroll)."""
    _scroll(key=key, data={"target": name})


# ------------------------------------------------------------------ sidebar status (replaces the header strip and footer)
def sidebar_status(ok):
    """Status block at the top of the sidebar, under the logo (CSS moves it above the page list): section line,
    then chips for the model type (adaptation_config.json model_type, v3), the freeze date (frozen_on) and the
    start-up package check (ok = the MD5 / version check in app.py passed)."""
    p = package() if ok else None
    # sidebar: one status card (dot + "Model ready" / "Model check failed", then model and freeze date from
    # adaptation_config.json) instead of the chips; the section name is in the logo only
    if p is not None:
        cfg = p.config
        sub = (f'<span>{html.escape(str(cfg.get("model_type", "")))} v3 ·</span> '
               f'<span>{html.escape(texts.fixed_on(str(cfg.get("frozen_on", ""))))}</span>')  # UAT section 2
        card = (f'<div class="rop-side-status ok" role="status" title="All model files passed their check at start-up '
                f'(details on Model &amp; limitations)."><span class="rop-dot" aria-hidden="true"></span><div>'
                f'<p class="rop-side-t">{texts.MODEL_READY}</p><p class="rop-side-s">{sub}</p></div></div>')
    else:
        card = ('<div class="rop-side-status err" role="status"><span class="rop-dot" aria-hidden="true"></span><div>'
                '<p class="rop-side-t">Model check failed</p></div></div>')
    with st.sidebar:
        with st.container(key="side_status"):
            st.markdown(card, unsafe_allow_html=True)
        with st.container(key="side_footer"):
            st.markdown('<div class="rop-side-foot"><p>Final Year Project · APU</p>'
                        '<p><span>Saeid Abdulbasit Saeid Jummah ·</span> <span>TP080107</span></p>'
                        '<p class="rop-side-foot-s"><span>Offline desk tool ·</span> <span>not a rig connection</span>'
                        '</p></div>',
                        unsafe_allow_html=True)
