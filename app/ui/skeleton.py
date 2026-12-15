"""Skeleton loaders (flat pulse, line-art status icon). Standard
library only, so app.py can draw the cold-start screen before numpy / pandas / scikit-learn / LightGBM / Altair are
imported.

- loading_screen: a skeleton of the Home page (header bar, title block, chart, 4 KPI cards, 4 step cards) with a
  step list ("Loading libraries…" -> "Checking the model files…" -> "Preparing the demo well…") and the elapsed time.
- render(kind, ...): the skeleton of one piece of content that is being prepared, drawn in the exact place and size
  of that content (ui.common.skeleton puts it on the page): "tracks" (a track view: one column per track, the
  title and legend bars above them, and a thin "drilling" line in the first column), "results" (Predict well,
  everything a prediction draws), "card" (a card with text bars), "point" (Single point's result cards),
  "player" (the Replay player).
- RIG_RULES: Streamlit's running icon at the top right becomes a line-art drilling rig (30 px).

Pulse: the grey blocks fade between 0.45 and 0.9 opacity (1.6 s loop), flat colours, no gradient or sweep; none
under prefers-reduced-motion (static blocks and a static icon). No text by default; after 3 s a small muted line
("Building the chart…" or the wait's own message) appears inside the skeleton's own box, so nothing moves.
The elapsed seconds of the cold-start screen count up in CSS (an @property integer animated in 1 s steps, started
at the server-measured time), so no script is needed. st.html drops a <style> that is mixed with markup, so CSS is
sent on its own: app.py on a cold start, ui.common.inject_css on every run."""
import html
import time

STEPS = ("Loading libraries…", "Checking the model files…", "Preparing the demo well…")

# the app's primary blue (.streamlit/config.toml primaryColor) and the skeleton greys
PRIMARY = "#1F3A5F"
SK_FILL, SK_LINE = "#E1E6EC", "#C8D0D9"

# No "<" inside the rules (UT-37: the CSS block is never dropped), so the @property syntax "<integer>" is written
# with the CSS escape \3C
RULES = r"""
@property --rop-sk-s { syntax: '\3C integer>'; initial-value: 0; inherits: false; }
@keyframes rop-sk-pulse { 0%, 100% { opacity: .45; } 50% { opacity: .9; } }
@keyframes rop-sk-count { from { --rop-sk-s: 0; } to { --rop-sk-s: 3600; } }
.rop-sk-b { display: block; border-radius: 6px; background-color: #E1E6EC; border: .5px solid #C8D0D9;
  box-sizing: border-box; animation: rop-sk-pulse 1.6s ease-in-out infinite; }
.rop-sk { display: grid; gap: 16px; margin: 0 0 8px; }
.rop-sk-card { background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 8px; padding: 16px 18px;
  display: grid; gap: 10px; align-content: start; }
.rop-sk-head { height: 48px; }
.rop-sk-hero { display: grid; grid-template-columns: 5fr 6fr; gap: 32px; align-items: start; }
.rop-sk-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; }
.rop-sk-t1 { height: 40px; width: 85%; }
.rop-sk-t2 { height: 18px; width: 95%; }
.rop-sk-t3 { height: 18px; width: 70%; }
.rop-sk-btns { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.rop-sk-btn { height: 40px; }
.rop-sk-l1 { height: 14px; width: 55%; }
.rop-sk-l2 { height: 28px; width: 40%; }
.rop-sk-l3 { height: 12px; width: 80%; }
.rop-sk-steps { margin: 4px 0 0; padding: 12px 16px; list-style: none; background: #FFFFFF;
  border: 1px solid #E4E7EC; border-left: 4px solid #1F3A5F; border-radius: 8px; font-size: 14px; line-height: 22px;
  color: #1A1A1A; }
.rop-sk-steps li { margin: 0; padding: 0; display: flex; gap: 8px; }
.rop-sk-steps .rop-sk-mk { width: 16px; flex: 0 0 auto; text-align: center; font-weight: 600; color: #1F3A5F; }
.rop-sk-steps .todo { color: #4D4D4D; }
.rop-sk-steps .rop-sk-t { color: #4D4D4D; font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; }
.rop-sk-el { margin: 6px 0 0; color: #4D4D4D; font-size: 13px; }
.rop-sk-el .rop-sk-n::after { counter-reset: s var(--rop-sk-s); content: counter(s) " s";
  animation: rop-sk-count 3600s steps(3600) forwards; animation-delay: inherit; }
@media (max-width: 1199.98px) {
  .rop-sk-hero { grid-template-columns: minmax(0, 1fr); }
  .rop-sk-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (forced-colors: active) { .rop-sk-b, .rop-skl-b { forced-color-adjust: none; border: 1px solid GrayText; } }

@keyframes rop-skl-drill { from { height: 0; } to { height: 100%; } }
@keyframes rop-skl-late { to { visibility: visible; } }
.rop-skl { position: relative; box-sizing: border-box; width: 100%; max-width: 100%; overflow: hidden; }
.rop-skl-b { position: absolute; box-sizing: border-box; border-radius: 6px; background-color: #E1E6EC;
  border: .5px solid #C8D0D9; animation: rop-sk-pulse 1.6s ease-in-out infinite; }
.rop-skl-card { position: absolute; box-sizing: border-box; background: #FFFFFF; border: 1px solid #E4E7EC;
  border-radius: 8px; }
.rop-skl-well { position: absolute; }
.rop-skl-drill { position: absolute; left: 50%; top: 0; width: 2px; margin-left: -1px; height: 0;
  background: #1F3A5F; animation: rop-skl-drill 2.4s linear infinite; }
.rop-skl-drill::after { content: ""; position: absolute; left: -3px; bottom: -6px; width: 0; height: 0;
  border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 6px solid #1F3A5F; }
.rop-skl-msg { position: absolute; left: 8px; bottom: 4px; margin: 0; color: #667085; font-size: 13px;
  line-height: 18px; visibility: hidden; animation: rop-skl-late 0s linear 3s forwards; }
@media (prefers-reduced-motion: reduce) {
  .rop-sk-b, .rop-skl-b { animation: none; opacity: .7; }
  .rop-skl-drill { animation: none; height: 50%; }
}
[class*="st-key-pw_view_"] { gap: 0 !important; }
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] canvas)
  > [data-testid="stElementContainer"]:has(.rop-skl-chart) { display: none !important; }
[data-testid="stElementContainer"]:has(.rop-skl-done) { display: none !important; }
[data-testid="stElementContainer"]:has(.rop-skl-wait) ~ [data-stale="true"],
[data-testid="stElementContainer"]:has(.rop-skl-wait)
  ~ :not([data-testid="stElementContainer"]):not(:has([data-testid="stElementContainer"]:not([data-stale="true"]))),
[data-testid="stElementContainer"]:has(.rop-skl-wait):has(~ [data-testid="stElementContainer"]:not([data-stale="true"])),
[data-testid="stElementContainer"]:has(.rop-skl-wait):has(~ * [data-testid="stElementContainer"]:not([data-stale="true"]))
  { display: none !important; }
"""
# ---------------------------------------------------------------- status icon
# A thin line-art drilling rig in the style of the sidebar's Material outline icons (inline SVG in a data URI, no
# file): a narrow A-frame derrick with 3 cross bars and a base line, and a drill string from the crown down to a
# small triangular bit. Stroke only (1.5 px, round caps and joins) in the primary blue; only the bit tip is filled.
# Only the string and bit move: down 10 px and back up, 1.4 s loop, ease-in-out; the derrick stays still.


def rig_svg(animated=True):
    """The rig as SVG markup (viewBox 30 x 30, drawn at 30 px); animated=False: the still version."""
    move = ("<style>.s{animation:m 1.4s ease-in-out infinite}"
            "@keyframes m{0%,100%{transform:translateY(0)}50%{transform:translateY(10px)}}</style>") if animated else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 30 30" fill="none" stroke="{PRIMARY}" '
            'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">' + move
            + '<defs><clipPath id="c"><rect x="0" y="3.2" width="30" height="26.8"/></clipPath></defs>'
            '<path d="M9 26L13.5 4h3L21 26M12.27 10h5.46M11.05 16h7.9M9.82 22h10.36M4.5 26h21"/>'
            '<g clip-path="url(#c)"><g class="s"><path d="M15 -6v20.5"/>'
            f'<path d="M13.6 14.5h2.8L15 17.5z" fill="{PRIMARY}" stroke-width="1"/></g></g></svg>')


def _data_uri(svg):
    from urllib.parse import quote

    return 'url("data:image/svg+xml,' + quote(svg, safe="") + '")'


# No "<" in these rules either (the SVG is percent-encoded). Streamlit 1.65: the running icon is
# [data-testid=stStatusWidgetRunningIcon] holding the running-man SVG; the Stop button next to it is untouched.
RIG_RULES = f"""
:root {{ --rop-rig: {_data_uri(rig_svg())}; --rop-rig-still: {_data_uri(rig_svg(False))}; }}
[data-testid="stStatusWidgetRunningManIcon"] {{ display: none !important; }}
[data-testid="stStatusWidgetRunningIcon"] {{ display: inline-block; flex: none; width: 30px !important;
  height: 30px !important; background: var(--rop-rig) center / contain no-repeat; }}
@media (prefers-reduced-motion: reduce) {{
  [data-testid="stStatusWidgetRunningIcon"] {{ background-image: var(--rop-rig-still); }}
}}
"""
RULES += RIG_RULES
CSS = f"<style>{RULES}</style>"


def _b(cls, style=""):
    return f'<span class="rop-sk-b {cls}"{f" style={chr(34)}{style}{chr(34)}" if style else ""}></span>'


def _card(*parts):
    return '<div class="rop-sk-card">' + "".join(parts) + "</div>"


def loading_screen(done, t0, times=()):
    """done: number of STEPS finished; times: seconds each finished step took; t0: time.time() at the start of the
    run (the elapsed counter starts there)."""
    elapsed = max(0.0, time.time() - t0)
    items = []
    for i, label in enumerate(STEPS):
        if i < done:
            t = f' <span class="rop-sk-t">{times[i]:.1f} s</span>' if i < len(times) else ""
            items.append(f'<li><span class="rop-sk-mk">✓</span><span>{html.escape(label)}{t}</span></li>')
        elif i == done:
            items.append(f'<li><span class="rop-sk-mk" aria-hidden="true">›</span><span>{html.escape(label)}</span>'
                         '</li>')
        else:
            items.append(f'<li class="todo"><span class="rop-sk-mk" aria-hidden="true"></span>'
                         f'<span>{html.escape(label)}</span></li>')
    steps = (f'<div role="status"><ul class="rop-sk-steps">{"".join(items)}</ul>'
             f'<p class="rop-sk-el">Starting the app · elapsed '
             f'<span class="rop-sk-n" style="animation-delay:-{int(elapsed)}s"></span></p></div>')
    kpi = _card(_b("rop-sk-l1"), _b("rop-sk-l2"), _b("rop-sk-l3"))
    step = _card(_b("rop-sk-l1", "width:28px;height:28px;border-radius:50%"), _b("rop-sk-l1", "width:70%"),
                 _b("rop-sk-l3"))
    left = ('<div style="display:grid;gap:12px">' + _b("rop-sk-t1") + _b("rop-sk-t2") + _b("rop-sk-t3")
            + '<div class="rop-sk-btns">' + _b("rop-sk-btn") + _b("rop-sk-btn") + "</div>" + steps + "</div>")
    right = _card(_b("", "height:300px"), _b("rop-sk-l3", "width:60%"))
    return ('<div class="rop-sk" aria-busy="true">'
            + '<div aria-hidden="true">' + _b("rop-sk-head") + "</div>"
            + f'<div class="rop-sk-hero">{left}<div aria-hidden="true">{right}</div></div>'
            + f'<div class="rop-sk-row" aria-hidden="true">{kpi * 4}</div>'
            + f'<div class="rop-sk-row" aria-hidden="true">{step * 4}</div></div>')


# ---------------------------------------------------------------- skeleton loaders
# Every piece is placed absolutely inside a box of the content's own height, so the skeleton is exactly as tall as
# what replaces it. Sizes in px are measured on the real page at 1366 px (Predict well with F-4, Replay, Single
# point); the track view's size is computed from its track widths and legend rows (ui.common.track_geometry).
GAP = 14  # Streamlit's gap between blocks (1rem at the 14 px base font)
PAD = 20  # padding inside a card
# track view: px beyond the plot height and the legend rows (padding, title, track titles, axes), measured on all
# 8 toggle states of F-4 in Chrome, Standard and Wide: 125 px, 128 px with the SHAP track (its axis labels)
TRACK_TOP = (125, 128)
CONTROLS = (24, 78)  # the chart's own controls above it: none / the SHAP Show and Smooth rows

# Predict well after a prediction (measured, F-4 uploaded, 1366 px): (kind, height) from the chips card down to the
# end of section 4; "chips" is the checks card (its box starts 16 px down), "chart" the chart card (its track view
# height is given), "f4" only for the demo well
RESULTS = [("chips", 74), ("f4", 33), ("bar", 38), ("head", 44), ("text", 22), ("card3", 279), ("card4", 436),
           ("head", 44), ("text", 22), ("chart", 0), ("bar", 33), ("head", 44), ("text", 22), ("card4", 799)]
CHART_CONTROLS = 83  # the toolbar of the chart card (track width, the three toggles, reset zoom)


def _r(top, height, left="0px", width="100%", cls="rop-skl-b", style=""):
    w = width if isinstance(width, str) else f"{width}px"
    x = left if isinstance(left, str) else f"{left}px"
    return (f'<span class="{cls}" style="top:{top:.0f}px;height:{height:.0f}px;left:{x};width:{w};{style}">'
            "</span>")


def _bars(top, height, n, left=PAD, widths=("40%", "85%", "70%", "55%")):
    """n text bars (14 px tall) spread over a card's inside height."""
    out, step = [], max(22.0, (height - 2 * PAD) / max(n, 1))
    for i in range(n):
        y = top + PAD + i * step
        if y + 14 > top + height - PAD + 1:
            break
        out.append(_r(y, 14, left, f"calc({widths[i % len(widths)]} - {2 * left}px)"))
    return out


def _cardbox(top, height, n):
    return [_r(top, height, cls="rop-skl-card")] + _bars(top, height, n)


def tracks_height(plot_h, legend_rows, why, wide=False):
    """The height of a drawn track view element: plot, legend rows, titles and axes, and the controls above it."""
    return plot_h + TRACK_TOP[bool(why)] + 24 * legend_rows + CONTROLS[bool(why)]


def _tracks(top, widths, plot_h, legend_rows, why, left=0):
    """The pieces of a track view skeleton starting at top: controls bars (SHAP views), the title bar, two legend
    bars, one column per track (the depth axis keeps its space) and the drilling line in the first column."""
    out = []
    c = CONTROLS[bool(why)]
    if why:
        out += [_r(top + 10, 16, left + 8, 320), _r(top + 44, 16, left + 8, 150)]
    y = top + c + 8
    out.append(_r(y, 14, left + 8, 170))
    legend_top = y + 30
    out += [_r(legend_top + 5, 14, left + 8, 420), _r(legend_top + 24 + 5, 14, left + 8, 300)]
    col_top = legend_top + 24 * legend_rows + 6
    col_h = plot_h + 42
    x = left + 8
    for i, (kind, w) in enumerate(widths):
        if kind != "axis":
            out.append(_r(col_top, col_h, x, w))
            if i == 0:
                out.append(f'<span class="rop-skl-well" style="top:{col_top}px;height:{col_h}px;left:{x}px;'
                           f'width:{w}px"><span class="rop-skl-drill"></span></span>')
        x += w + 8
    return out


def _wrap(pieces, height, label, wait, extra_cls=""):
    msg = (f'<p class="rop-skl-msg" style="animation-delay:{"2.75s" if wait else "3s"}">{html.escape(label)}</p>'
           if label else "")
    cls = "rop-skl " + ("rop-skl-wait " if wait else "") + extra_cls
    return (f'<div class="{cls.strip()}" role="status" aria-busy="true" aria-label="{html.escape(label or "Loading")}"'
            f' style="height:{height:.0f}px">' + "".join(pieces) + msg + "</div>")


def render(kind, label=None, wait=False, widths=(), plot_h=600, legend_rows=4, why=False, wide=False, demo=False,
           height=None, lines=3):
    """The skeleton markup of one kind (see the module text). wait=True: a skeleton shown during a wait on the
    server (ui.common.skeleton draws it after a short delay); it hides the page's older content after it and
    disappears once new content follows it."""
    if kind == "tracks":
        h = tracks_height(plot_h, legend_rows, why, wide)
        return _wrap(_tracks(0, widths, plot_h, legend_rows, why), h, label, wait, "rop-skl-chart")
    if kind == "results":
        pieces, y = [], 0.0
        for part, h in RESULTS:
            if part == "f4" and not demo:
                continue
            if part == "chart":
                th = tracks_height(plot_h, legend_rows, why, wide)
                h = PAD + CHART_CONTROLS + th + PAD
                pieces += [_r(y, h, cls="rop-skl-card"), _r(y + PAD + 10, 20, PAD, 300), _r(y + PAD + 46, 20, PAD, 380)]
                pieces += _tracks(y + PAD + CHART_CONTROLS, widths, plot_h, legend_rows, why, left=PAD)
            elif part == "head":
                pieces.append(_r(y + 10, 24, 0, 220))
            elif part == "text":
                pieces.append(_r(y + 4, 14, 0, "55%"))
            elif part == "chips":
                pieces += _cardbox(y + 16, h - 16, 1)
            elif part == "bar":
                pieces.append(_r(y + 6, h - 12, 0, 200))
            else:
                pieces += _cardbox(y, h, int(part[-1]))
            y += h + GAP
        return _wrap(pieces, y - GAP, label, wait)
    if kind == "point":  # Single point: the prediction card and the "Why this prediction" card (measured)
        return _wrap(_cardbox(0, 172, 3) + _cardbox(172 + GAP, 499, 6), 172 + GAP + 499, label, wait)
    if kind in ("card", "player"):
        h = height or (1581 if kind == "player" else 160)
        return _wrap(_cardbox(0, h, lines), h, label, wait)
    raise ValueError(kind)


# what is left in a wait skeleton's place once the wait is over: hidden, and it keeps the older content after it
# hidden until the new content has replaced it
WAIT_DONE = '<span class="rop-skl-wait rop-skl-done"></span>'
