"""SIITec Hackathon 2569, round 2: the notebook's screen (ipywidgets), laid out like round 1's code editor.

App() gets everything ready (GPU, OWLv2, camera, Arduino) and app.show() draws the screen: the guide and
the team's two files (prompts.txt, script.py) on the left, the live camera picture and the Arduino panel
on the right, the output panel and a status bar below. Run (or Ctrl+Enter in a file) reads both files and
starts the loop on every new picture:  OWLv2 -> my_filter -> my_control -> Arduino,  and my_draw draws
what was found on the picture shown. Stop stops the AI and the commands; the picture keeps coming.

On your own computer Python opens the camera and the port (siitec_io). On Colab the browser does: a loop
in the page grabs a picture, reads the sensors, hands both to Python (google.colab.kernel.invokeFunction)
and sends the board the commands Python gives back.
"""
import base64
import collections
import html
import io
import inspect
import json
import re
import sys
import threading
import time
import traceback
import unicodedata
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import cv2
try:                                    # a camera that cannot be opened is tried again later: no warning flood
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass
import ipywidgets as W
import numpy as np
from IPython.display import HTML, Javascript, display

import siitec_io as sio

AUTOSAVE = "siitec_round2_autosave.json"
BROWSER_KEY = "siitec_round2_work"   # the same work kept in the browser: Colab hands out a new machine after a long idle
EDITOR_H = 420        # height of a file in the editor, px (as round 1: the screen fits a laptop)
LIVE_H = 270          # height of the camera picture, px
DETECT_MIN = 0.05     # OWLv2 boxes below this never reach my_filter
MAX_DETECTIONS = 50
SENSORS = ["A0", "A1", "A2", "D2", "D3", "D6"]
SENSOR_TH = {"A0": "ปุ่มหมุน", "A1": "แสง", "A2": "อุณหภูมิ", "D2": "ปุ่ม D2", "D3": "ปุ่ม D3", "D6": "อินฟราเรด"}
PALETTE = [(255, 140, 0), (60, 200, 255), (120, 255, 120), (255, 80, 160), (255, 220, 50), (190, 120, 255)]

ICONS = {  # Lucide line icons (lucide.dev, ISC licence, see below): the inside of each 24x24 SVG
    "play": '<polygon points="6 3 20 12 6 21 6 3"/>',
    "camera": '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/> <circle cx="12" cy="13" r="3"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "x": '<path d="M18 6 6 18"/> <path d="m6 6 12 12"/>',
    "triangle-alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/> <path d="M12 9v4"/> <path d="M12 17h.01"/>',
    "layout-grid": '<rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/>'
                   '<rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/>',
    "image": '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/>'
             '<path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>',
    "loader-circle": '<path d="M21 12a9 9 0 1 1-6.219-8.56"/>',
    "arrow-up": '<path d="m5 12 7-7 7 7"/> <path d="M12 19V5"/>',
    "arrow-down": '<path d="M12 5v14"/> <path d="m19 12-7 7-7-7"/>',
    "save": '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/> <path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/> <path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
    "folder-open": '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
    "rotate-ccw": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/> <path d="M3 3v5h5"/>',
    "circle-check": '<circle cx="12" cy="12" r="10"/> <path d="m9 12 2 2 4-4"/>',
    "circle-x": '<circle cx="12" cy="12" r="10"/> <path d="m15 9-6 6"/> <path d="m9 9 6 6"/>',
    "circle-help": '<circle cx="12" cy="12" r="10"/> <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/> <path d="M12 17h.01"/>',
    "chevron-left": '<path d="m15 18-6-6 6-6"/>',
    "chevron-right": '<path d="m9 18 6-6-6-6"/>',
}
# Lucide ISC licence: Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of
# Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022. Permission to use,
# copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted,
# provided that the above copyright notice and this permission notice appear in all copies.
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE.
ICONS.update({
    "square": '<rect width="14" height="14" x="5" y="5" rx="1"/>',
    "send": '<path d="M14.536 21.686a.5.5 0 0 0 .937-.024l6.5-19a.496.496 0 0 0-.635-.635l-19 6.5a.5.5 0 0 0-.024.937l7.93 3.18a2 2 0 0 1 1.112 1.11z"/> <path d="m21.854 2.147-10.94 10.939"/>',
    "bell": '<path d="M10.268 21a2 2 0 0 0 3.464 0"/> <path d="M3.262 15.326A1 1 0 0 0 4 17h16a1 1 0 0 0 .74-1.673C19.41 13.956 18 12.499 18 8A6 6 0 0 0 6 8c0 4.499-1.411 5.956-2.738 7.326"/>',
    "usb": '<circle cx="10" cy="7" r="1"/> <circle cx="4" cy="20" r="1"/> <path d="M4.7 19.3 19 5"/> <path d="m21 3-3 1 2 2Z"/> <path d="M9.26 7.68 5 12l2 5"/> <path d="m10 14 5 2 3.5-3.5"/> <path d="m18 12 1-1 1 1-1 1Z"/>',
})

def _svg(name, size=14):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def _ic(name, cls=""):
    """An icon inline with text."""
    return f'<span class="ic {cls}">{_svg(name)}</span>'


def _icon_css(cls, name):
    """CSS that puts an icon before a button's text (buttons hold plain text only)."""
    uri = urllib.parse.quote(_svg(name).replace("currentColor", "black"))
    return (f".siitec .{cls}::before{{content:'';display:inline-block;width:14px;height:14px;margin-right:6px;"
            f"vertical-align:-2px;background:currentColor;-webkit-mask:url(\"data:image/svg+xml,{uri}\") center/contain no-repeat;"
            f"mask:url(\"data:image/svg+xml,{uri}\") center/contain no-repeat}}")



STYLE = """<style>
@import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
.siitec{--bg:#ffffff;--side:#f8f8f8;--bar:#f8f8f8;--tab:#f8f8f8;--line:#e5e5e5;--ink:#3b3b3b;--muted:#767676;
  --field:#ffffff;--fieldline:#cecece;--accent:#005fb8;--on-accent:#ffffff;--hover:#e8e8e8;--sel:#add6ff;
  --status:#005fb8;--status-bad:#c72e0f;--glow:rgba(0,0,0,.10);--good:#388a34;--bad:#c72e0f;--warn:#8a6a00;--gutter:#6e7681}
@media (prefers-color-scheme: dark){.siitec{--bg:#1f1f1f;--side:#181818;--bar:#181818;--tab:#181818;--line:#2b2b2b;--ink:#cccccc;
  --muted:#9d9d9d;--field:#313131;--fieldline:#3c3c3c;--accent:#0078d4;--on-accent:#ffffff;--hover:#2a2d2e;--sel:#264f78;
  --status:#0078d4;--status-bad:#c72e0f;--glow:rgba(255,255,255,.35);--good:#89d185;--bad:#f48771;--warn:#cca700;--gutter:#6e7681}}
.siitec{color:var(--ink);background:var(--bg);border:1px solid var(--line);box-sizing:border-box;width:100%;
  font-family:'Sarabun',system-ui,sans-serif;font-size:14px;line-height:1.45;
  --jp-widgets-color:var(--ink);--jp-widgets-label-color:var(--ink);--jp-widgets-input-color:var(--ink);
  --jp-widgets-input-background-color:var(--field);--jp-widgets-input-border-color:var(--fieldline);
  --jp-widgets-input-focus-border-color:var(--accent);--jp-widgets-font-size:14px;--jp-layout-color1:var(--bg);--jp-border-color1:var(--line)}
.siitec *{font-family:inherit;box-sizing:border-box}
.siitec .widget-label,.siitec label{color:var(--ink)!important}
.siitec input[type=text],.siitec select{background:var(--field)!important;color:var(--ink)!important;
  border:1px solid var(--fieldline)!important;border-radius:2px!important;font-size:13px!important;height:26px!important}
.siitec input:focus,.siitec select:focus,.siitec textarea:focus{outline:1px solid var(--accent)!important;outline-offset:-1px;border-color:var(--accent)!important}
.siitec button,.siitec .jupyter-button{border-radius:2px!important;font-weight:400!important;border:1px solid var(--fieldline)!important;
  background:transparent!important;color:var(--ink)!important;height:26px!important;line-height:24px!important;padding:0 10px!important;
  box-shadow:none!important;font-size:13px!important}
.siitec button:hover{background:var(--hover)!important}
.siitec button.primary{background:var(--accent)!important;color:var(--on-accent)!important;border-color:var(--accent)!important}
.siitec button.primary:hover{filter:brightness(1.1)}
/* title bar */
.siitec .titlebar{background:var(--bar);border-bottom:1px solid var(--line);padding:6px 10px}
.siitec .hdr{display:flex;align-items:center;gap:8px}
.siitec .logo{height:36px;display:flex;align-items:center;padding:0 4px}
.siitec .logo img{height:32px;display:block;filter:drop-shadow(0 0 2px var(--glow))}
.siitec .logo.txt{font-weight:700;font-size:11px;color:var(--muted)}
.siitec .t1{font-weight:600} .siitec .t2{color:var(--muted)}
.siitec .score{font-family:'JetBrains Mono','Sarabun',monospace;font-size:20px;font-weight:600;color:var(--ink);line-height:1}
.siitec .k{font-size:12px;color:var(--muted)}
/* panes */
.siitec .pane{min-width:0;overflow:hidden}
.siitec .side{background:var(--side);border-left:1px solid var(--line)}
.siitec .tabs{background:var(--tab);border-bottom:1px solid var(--line);height:35px;flex:none!important;align-items:stretch!important}
.siitec .tabs button{height:35px!important;line-height:33px!important;border:none!important;border-right:1px solid var(--line)!important;
  border-top:1px solid transparent!important;padding:0 14px!important;color:var(--muted)!important;font-family:'JetBrains Mono','Sarabun',monospace!important;font-size:12.5px!important}
.siitec .tabs button.on{background:var(--bg)!important;color:var(--ink)!important;border-top-color:var(--accent)!important}
.siitec .tabs .grow{flex:1}
.siitec .pane{position:relative}
.siitec .ask{position:absolute;left:50%;top:90px;transform:translateX(-50%);width:380px;max-width:90%;z-index:5;
  background:var(--bg);border:1px solid var(--fieldline);border-radius:4px;padding:14px 16px 12px;box-shadow:0 6px 24px rgba(0,0,0,.35);gap:10px}
.siitec .ask .ask-t{font-weight:600;font-size:14.5px;margin-bottom:4px}
.siitec .ask .ask-d{font-size:13px;color:var(--muted);line-height:1.55}
.siitec .tabs .tool{display:flex;align-items:center;gap:6px;padding:0 8px}
.siitec .siitec-code{width:100%;flex:none!important}
.siitec .siitec-code > textarea{font-family:'JetBrains Mono','Sarabun',ui-monospace,monospace!important;font-size:13px!important;line-height:19px!important;
  background:var(--bg)!important;color:var(--ink)!important;border:none!important;border-radius:0!important;padding:6px 10px!important;
  tab-size:4;white-space:pre;overflow:auto;resize:none;height:100%!important}
.siitec .siitec-code > textarea::selection{background:var(--sel)}
.siitec .gutter{font-family:'JetBrains Mono','Sarabun',monospace;font-size:13px;line-height:19px;color:var(--gutter);text-align:right;
  padding:6px 8px 0 10px;white-space:pre;overflow:hidden;user-select:none;min-width:44px;flex:none;background:var(--bg)}
.siitec .viewbar{padding:4px 8px;border-bottom:1px solid var(--line);min-height:35px;flex:none!important;align-items:center;flex-wrap:wrap;row-gap:4px}
.siitec .view{overflow:auto;padding:8px}
.siitec .seg button{border-radius:0!important;margin:0!important}
.siitec .seg button+button{border-left:none!important}
.siitec .seg button.on{background:var(--accent)!important;color:var(--on-accent)!important;border-color:var(--accent)!important}
.siitec .guide{height:100%;overflow:auto;padding:10px 18px 18px;font-size:14px;line-height:1.6}
.siitec .guide h3{font-size:14.5px;margin:12px 0 4px;color:var(--accent)}
.siitec .guide p,.siitec .guide ul,.siitec .guide ol{margin:2px 0 6px}
.siitec .guide li{margin:2px 0}
.siitec .guide code{background:var(--field);padding:0 4px;border-radius:2px;white-space:nowrap}
.siitec .legend{display:flex;gap:10px;align-items:center;font-size:12.5px;color:var(--muted);white-space:nowrap;padding-left:4px}
.siitec .legend span{display:inline-flex;align-items:center;gap:4px}
.siitec .legend .sw{display:inline-block;width:12px;height:10px;border:2px solid;box-sizing:border-box}
.siitec .legend .ans{border-color:rgb(40,200,120);outline:1px solid #fff}
.siitec .legend .got{border-color:rgb(255,140,0)}
.siitec .ic{display:inline-flex;vertical-align:-2px;margin-right:1px}
.siitec .ic svg{display:block}
.siitec .spin svg{animation:siitec-spin 1s linear infinite}
@keyframes siitec-spin{to{transform:rotate(360deg)}}
.siitec .icon-only::before{margin-right:0!important}
/* code colours: VS Code Light Modern / Dark Modern */
.siitec{--hl-kw:#0000ff;--hl-ctl:#af00db;--hl-str:#a31515;--hl-num:#098658;--hl-com:#008000;--hl-fn:#795e26;--hl-const:#0070c1;--hl-bi:#267f99;--hl-head:#0070c1;--hl-neg:#c72e0f}
@media (prefers-color-scheme: dark){.siitec{--hl-kw:#569cd6;--hl-ctl:#c586c0;--hl-str:#ce9178;--hl-num:#b5cea8;--hl-com:#6a9955;--hl-fn:#dcdcaa;--hl-const:#4fc1ff;--hl-bi:#4ec9b0;--hl-head:#4fc1ff;--hl-neg:#f48771}}
.siitec .siitec-code{align-items:stretch!important}
.siitec .siitec-code > .gutter{align-self:stretch;height:100%}
.siitec .edwrap{position:relative;flex:1 1 auto;min-width:0;height:100%;overflow:hidden;background:var(--bg)}
.siitec .edwrap > textarea,.siitec .edwrap > pre.hl{position:absolute;inset:0;margin:0;width:100%!important;height:100%!important;
  font-family:'JetBrains Mono','Sarabun',ui-monospace,monospace!important;font-size:13px!important;line-height:19px!important;
  padding:6px 10px!important;border:none!important;tab-size:4;white-space:pre!important;overflow:auto;box-sizing:border-box!important;letter-spacing:0}
.siitec .edwrap > pre.hl{color:var(--ink);pointer-events:none;overflow:hidden;background:transparent}
.siitec .edwrap > textarea{color:transparent!important;background:transparent!important;caret-color:var(--ink);z-index:1;resize:none}
.siitec .edwrap > textarea::selection{background:var(--sel);color:transparent}
.siitec .hc{color:var(--hl-com)} .siitec .hs{color:var(--hl-str)} .siitec .hk{color:var(--hl-ctl)} .siitec .hk2{color:var(--hl-kw)}
.siitec .hn{color:var(--hl-num)} .siitec .hb{color:var(--hl-bi)} .siitec .hv{color:var(--hl-const)} .siitec .hf{color:var(--hl-fn)}
.siitec .hh{color:var(--hl-head);font-weight:600} .siitec .hneg{color:var(--hl-neg);font-weight:700} .siitec .hnegt{color:var(--hl-neg)}
/* output panel and status bar */
.siitec .panel{border-top:1px solid var(--line);padding:4px 12px 8px}
.siitec .ptitle{font-size:11px;letter-spacing:.6px;color:var(--muted);text-transform:uppercase;padding:2px 0 4px}
.siitec .f1grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));column-gap:22px;font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px}
.siitec .f1grid div{display:flex;gap:8px;align-items:center;white-space:nowrap;line-height:20px}
.siitec .f1grid .c{overflow:hidden;text-overflow:ellipsis;flex:1}
.siitec .statusbar{background:var(--status);color:#fff;font-size:12px;padding:0 10px;height:22px;display:flex;align-items:center;gap:16px;white-space:nowrap;overflow:hidden}
.siitec .statusbar.bad{background:var(--status-bad)}
.siitec .statusbar .r{margin-left:auto}
/* text marks */
.siitec .up{color:var(--good)} .siitec .down{color:var(--bad)} .siitec .muted{color:var(--muted)}
.siitec .ok{color:var(--good)} .siitec .miss{color:var(--bad)} .siitec .fa{color:var(--warn)}
.siitec .err{color:var(--bad)}
.siitec .noteline{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px;color:var(--warn);white-space:pre-wrap}
.siitec .printed{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px;white-space:pre-wrap;max-height:160px;overflow:auto;
  border-left:2px solid var(--line);padding-left:8px;margin-bottom:6px}
.siitec .titlebar > *,.siitec .viewbar > *{flex-shrink:0}
.siitec .titlebar .hdr{white-space:nowrap}
.siitec .viewbar .widget-html{white-space:nowrap}
.siitec .errline{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px;color:var(--bad);white-space:pre-wrap}
.siitec .dot{width:9px;height:9px;border-radius:50%;flex:none;display:inline-block}
.siitec .ckey{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12px}
.siitec code{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px}
/* pictures */
.siitec .gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:6px}
.siitec .shot{border:1px solid var(--line);background:var(--bg);cursor:pointer}
.siitec .shot:hover{outline:1px solid var(--accent)}
.siitec .shot img{width:100%;display:block;aspect-ratio:1/1;object-fit:cover;background:#000}
.siitec .shot .cap{display:flex;gap:6px;align-items:center;padding:2px 6px;font-size:11.5px;font-family:'JetBrains Mono','Sarabun',monospace}
.siitec .shot .fn{color:var(--muted);margin-right:auto}
.siitec .one img{width:100%;display:block;margin-bottom:8px}
.siitec table.dbg{border-collapse:collapse;width:100%;font-size:12.5px;margin-bottom:6px}
.siitec table.dbg th{color:var(--muted);font-weight:400;text-align:left;padding:3px 6px;border-bottom:1px solid var(--line);font-size:11.5px}
.siitec table.dbg td{padding:3px 6px;border-bottom:1px solid var(--line)}
.siitec .num{font-family:'JetBrains Mono','Sarabun',monospace;text-align:right;white-space:nowrap}
.siitec .prog{height:2px;background:var(--line);overflow:hidden;max-width:360px;margin:4px 0 0 26px}
.siitec .prog i{display:block;height:100%;background:var(--accent)}
.siitec .setup{padding:10px 14px}
.siitec .jump{display:none!important}
</style>"""

STYLE = STYLE.replace("</style>", """
.siitec .side{display:flex;flex-direction:column}
.siitec .live{position:relative;background:#000;height:%dpx;flex:none;display:flex;align-items:center;justify-content:center;overflow:hidden}
.siitec .live img{max-width:100%%;max-height:%dpx;display:block;object-fit:contain}
.siitec .live .live-msg{position:absolute;left:0;right:0;bottom:0;padding:6px 10px;background:rgba(0,0,0,.65);color:#fff;font-size:13px}
.siitec .live .live-msg:empty{display:none}
.siitec .live button.live-port{position:absolute;top:30px;left:10px;background:var(--accent)!important;color:#fff!important;border:none!important}
.siitec .live button.live-cam{position:absolute;top:30px;right:10px;background:rgba(0,0,0,.6)!important;color:#fff!important;border:1px solid rgba(255,255,255,.5)!important}
.siitec .live .vb{position:relative;line-height:0;max-width:100%%;flex:none}
.siitec .live .vb video{max-width:100%%;max-height:%dpx;display:block}
.siitec .live .vb img.ovl{position:absolute;left:0;top:0;width:100%%;height:100%%;max-width:none;max-height:none}
.siitec .live .snap{display:none!important}
.siitec .live.snapmode{justify-content:space-between;gap:2px}
.siitec .live .half{flex:1 1 0;min-width:0;height:100%%;display:flex;align-items:center;justify-content:center}
.siitec .live.snapmode > .widget-image,.siitec .live.snapmode img.snap{width:calc(50%% - 1px)!important;max-width:none!important;height:100%%!important;max-height:none!important;object-fit:contain;flex:none}
.siitec .live.snapmode .snap{display:block!important}
.siitec .live .tags{display:none}
.siitec .live > .tagbox{position:absolute!important;left:0;right:0;top:0;margin:0!important;pointer-events:none}
.siitec .live.snapmode .tags{display:flex;position:absolute;left:0;right:0;top:0;pointer-events:none}
.siitec .live .tags span{flex:1;padding:3px 8px;font-size:12px;color:#fff}
.siitec .live .tags span b{background:rgba(0,0,0,.6);padding:1px 6px;border-radius:2px;font-weight:600}
.siitec .live .tags span+span b{background:var(--accent)}
.siitec .live.snapmode .snap{outline:2px solid var(--accent);outline-offset:-2px}
.siitec .live-wrap{height:%dpx;flex:none!important}
.siitec .live-wrap > .widget-image, .siitec .live-wrap img{max-width:100%%;max-height:%dpx;object-fit:contain;margin:auto;display:block}
.siitec .chips{display:flex;gap:14px;align-items:center;white-space:nowrap;font-size:12.5px;color:var(--muted)}
.siitec .chips span{display:inline-flex;align-items:center;gap:5px}
.siitec .dot.on{background:var(--good)} .siitec .dot.off{background:var(--bad)} .siitec .dot.wait{background:var(--warn)}
.siitec .board{border-top:1px solid var(--line);padding:6px 8px 6px;flex:1 1 auto;overflow:hidden}
.siitec .board .row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.siitec .board .lab{font-size:12px;color:var(--muted);min-width:54px}
.siitec .board button.lit{background:var(--accent)!important;color:var(--on-accent)!important;border-color:var(--accent)!important}
.siitec .board .row{flex-wrap:nowrap;margin-bottom:4px}\n.siitec .board .widget-slider .slider-container{flex:1}
.siitec .board .widget-readout{color:var(--ink)!important;font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px}
.siitec .sens{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:2px 14px;font-size:12px;color:var(--muted);padding-top:4px}
.siitec .tabs,.siitec .board .row,.siitec .board{overflow:hidden!important}
.siitec .sens div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.siitec .sens b{display:block;color:var(--ink);font-family:'JetBrains Mono','Sarabun',monospace;font-size:14px;font-weight:600}
.siitec .cmdlog{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px;white-space:pre;overflow:hidden}
.siitec .out2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);column-gap:22px}
.siitec .found{font-family:'JetBrains Mono','Sarabun',monospace;font-size:12.5px;line-height:20px}
.siitec .found div{display:flex;gap:8px;align-items:center;white-space:nowrap}
.siitec button.run-btn:disabled{opacity:.6}
.siitec button.busy:disabled{opacity:.85}
.siitec button.busy::before{animation:siitec-spin 1s linear infinite}
</style>""" % (LIVE_H, LIVE_H, LIVE_H, LIVE_H, LIVE_H))

ASSETS = "https://raw.githubusercontent.com/SIITec-Hackathon-2026/round2/main/assets/"
PICTURES = "https://raw.githubusercontent.com/SIITec-Hackathon-2026/round2/main/pictures/"
STYLE = STYLE.replace("</style>", f"""
.siitec .seg.src button{{padding:0 8px!important}}
.siitec .seg.src button::before{{margin-right:0!important}}
.siitec .livebox{{position:relative;flex:none;width:100%;overflow:hidden!important}}
.siitec .livebox > .widget-html,.siitec .livebox > .widget-html > .widget-html-content{{width:100%}}
.siitec .live .vb img.pic{{display:none;max-width:100%;max-height:{LIVE_H}px}}
.siitec .live.pics .vb video{{display:none}}
.siitec .live.pics .vb img.pic{{display:block}}
.siitec .picnav{{position:absolute!important;left:50%;bottom:8px;transform:translateX(-50%);z-index:3;gap:4px;align-items:center;
  background:rgba(0,0,0,.6);border-radius:3px;padding:2px 4px!important}}
.siitec .picnav button{{background:transparent!important;color:#fff!important;border:none!important;padding:0 6px!important}}
.siitec .picnav button::before{{margin-right:0!important}}
.siitec .picnav .widget-html,.siitec .picnav .widget-html-content{{color:#fff!important;font-size:12.5px;min-width:44px;text-align:center}}
</style>""")


def _logo(name, text):
    """A logo from assets/ beside this file; on Colab (only the .py files there) from the repo."""
    p = Path(__file__).with_name("assets") / name
    data = None
    try:
        data = p.read_bytes() if p.exists() else urllib.request.urlopen(ASSETS + name, timeout=5).read()
    except Exception:
        pass
    if data:
        return f'<span class="logo"><img alt="{text}" src="data:image/png;base64,{base64.b64encode(data).decode()}"></span>'
    return f'<span class="logo txt">{text}</span>'


HEADER = (f'<div class="hdr">{_logo("kmitl.png", "KMITL")}{_logo("siitec.png", "SIITec")}'
          '<span class="t1">SIITec Hackathon 2569</span><span class="t2">· รอบชิงชนะเลิศ</span></div>')

CAMERA_FILE = ".siitec_camera"      # the camera number picked with สลับกล้อง on this computer
BUTTON_ICONS = {"run-btn": "play", "ic-stop": "square", "ic-save": "save", "ic-open": "folder-open",
                "ic-reset": "rotate-ccw", "ic-send": "send", "ic-bell": "bell", "ic-usb": "usb",
                "ic-snap": "camera", "ic-cam": "camera", "ic-pic": "image", "ic-prev": "chevron-left",
                "ic-next": "chevron-right", "busy": "loader-circle"}
STYLE = STYLE.replace("</style>", "\n".join(_icon_css(c, n) for c, n in BUTTON_ICONS.items()) + "\n</style>")


def _html(s=""):
    return W.HTML(s)


def _button(text, primary=False, icon=None):
    b = W.Button(description=text, layout=W.Layout(width="auto"))
    if primary:
        b.add_class("primary")
    if icon:
        b.add_class(icon)
    return b


PROMPTS_TEMPLATE = """# คำค้นภาษาอังกฤษ บรรทัดละแบบ ใต้ [ชื่อแบบ] (หลายคำต่อแบบได้ AI ใช้คำที่ได้คะแนนสูงสุด)
# ขึ้นต้นด้วย -  = "ไม่ใช่สิ่งนี้"    ·    หลัง # = หมายเหตุ ไม่ถูกใช้
# เกณฑ์ความมั่นใจตั้งใน script.py

[grille]                  # ตะแกรงเซนเซอร์อัลตราโซนิก
a speaker grille

[board]                   # ตัวแผงวงจร
a circuit board
"""

SCRIPT_TEMPLATE = '''import time
import numpy as np
import cv2

# เกณฑ์ความมั่นใจของแต่ละแบบ (0 ถึง 1) — กรอบที่คะแนนต่ำกว่านี้ถูกตัดทิ้ง
THRESHOLD = {
    "grille": 0.2,
    "board":  0.3,
}
DEFAULT_THRESHOLD = 0.2   # แบบที่ไม่มีใน THRESHOLD (เพิ่ม [ชื่อแบบ] ใหม่ใน prompts.txt)


# ตัวเลขสำหรับ my_filter — ลองปรับแล้วกด Run ดูผล
MIN_SIZE = 0.001    # กรอบเล็กกว่านี้ ตัดทิ้ง (สัดส่วนของพื้นที่ภาพ 0 ถึง 1)
MAX_SIZE = 0.9      # กรอบใหญ่กว่านี้ ตัดทิ้ง
MAX_BOXES = 10      # แต่ละภาพเก็บไม่เกินกี่กรอบ (คะแนนสูงก่อน)
OVERLAP = 1.0       # กรอบที่ทับกรอบที่เก็บแล้วเกินนี้ (IoU 0 ถึง 1) ตัดทิ้ง · 1.0 = ปิดไว้
                    # แต่ละแบบคิดคะแนนแยกกัน จุดเดียวกันจึงขึ้นได้หลายแบบ ลอง 0.5 = จุดเดียวเหลือแบบเดียว


def iou(a, b):
    \"\"\"กรอบ a กับ b ทับกันแค่ไหน: 0 = ไม่ทับเลย, 1 = ทับกันพอดี\"\"\"
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def my_preprocess(image):
    \"\"\"ใหม่รอบนี้: ปรับภาพก่อนให้ AI ดู — เรียกทุกภาพที่ AI ดู (ไม่อยากปรับ: return image เฉย ๆ)
    image  : ภาพจากกล้อง (numpy RGB  สูง x กว้าง x 3)
    คืนค่า : ภาพที่ให้ AI ดู  ขาวดำก็ได้ · ย่อหรือขยายทั้งภาพ กรอบจะถูกปรับกลับให้ตรงภาพจริงเอง
             ตัดเฉพาะส่วน: return image[y0:y1, x0:x1], x0, y0   (บอกจุดที่ตัด กรอบจะถูกเลื่อนกลับให้ตรงภาพจริง)
    ตัวอย่าง:  return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)                 # ขาวดำ
              return cv2.convertScaleAbs(image, alpha=1.5, beta=10)           # เพิ่มความต่างและความสว่าง
    \"\"\"
    return image


def my_filter(image, detections):
    \"\"\"เลือกกรอบที่จะเก็บไว้ — เรียกทีละภาพ (เหมือนรอบคัดเลือก)
    image      : ภาพ (numpy RGB  สูง x กว้าง x 3)
    detections : [{"label": "grille", "score": 0.31, "box": [x1, y1, x2, y2]}, ...]   label = [ชื่อแบบ] ใน prompts.txt
    คืนค่า     : list ของกรอบที่เก็บ (หน้าตาเหมือน detections · ใส่ค่าเพิ่มในกรอบได้ เช่น d["bright"] = ...)
    \"\"\"
    h, w = image.shape[:2]
    keep = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / (w * h)       # กรอบนี้ใหญ่แค่ไหน เทียบกับทั้งภาพ

        if d["score"] < THRESHOLD.get(d["label"], DEFAULT_THRESHOLD):   # 1) คะแนนต่ำกว่าเกณฑ์ของแบบนั้น
            continue
        if size < MIN_SIZE:                          # 2) กรอบเล็กจิ๋ว
            continue
        if size > MAX_SIZE:                          # 3) กรอบใหญ่เกือบทั้งภาพ
            continue
        keep.append(d)

    keep.sort(key=lambda d: d["score"], reverse=True)    # 4) คะแนนมากก่อน

    final = []
    for d in keep:                                       # 5) ทับกรอบที่เก็บแล้ว (คนละแบบก็นับ)
        if any(iou(d["box"], k["box"]) > OVERLAP for k in final):
            continue                                     #    แปลว่าเป็นจุดเดิม ตัดทิ้ง
        final.append(d)
    return final[:MAX_BOXES]                             # 6) เก็บแค่ MAX_BOXES กรอบแรก

    # ไอเดียต่อ: ดูสีในกรอบ image[int(y1):int(y2), int(x1):int(x2)] · ตำแหน่งของกรอบในบอร์ด
    #           · หาตัวบอร์ดก่อน แล้วดูชิ้นส่วนในกรอบบอร์ดด้วย OpenCV


def my_control(found, sensors):
    \"\"\"ใหม่รอบนี้: ตัดสิน OK / NG แล้วสั่งไฟ Arduino — เรียกต่อจาก my_filter ทุกภาพ
    found   : กรอบที่ my_filter เก็บไว้ (แต่ละกรอบมี "label" "score" "box" และค่าที่ my_filter ใส่เพิ่ม)
    sensors : ค่าจากบอร์ด  sensors["A0"] ปุ่มหมุน 0-1023 · sensors["D2"] ปุ่มกด 0/1 ...
    คืนค่า  : list ของคำสั่ง (คำสั่งเดิมซ้ำ ไม่ส่งซ้ำ · กด Run / Stop ไฟดับให้เอง)
    รหัสไฟ  : OK  ไฟแดงดับ "LED R 0" + "RGB 0 255 0" (เขียว)
              NG  ไฟแดงติด "LED R 1" + RGB บอกชิ้นที่หาย: ตะแกรงเซนเซอร์ 255 0 0 · ชิป IC 0 0 255
                  trimpot / หลอด IR 255 255 0 · ช่อง micro USB 255 0 255
    \"\"\"
    grilles = [d for d in found if d["label"] == "grille"]
    if len(grilles) >= 2:                       # ตัวอย่างเท่านั้น: ดูแค่ตะแกรง 2 อัน (ยังไม่พอสำหรับโจทย์จริง)
        return ["LED R 0", "RGB 0 255 0"]       # OK
    return ["LED R 1", "RGB 255 0 0"]           # NG


def my_draw(image, found, answers):
    \"\"\"วาดผลลัพธ์ด้วย OpenCV แล้วคืนภาพ (RGB) — เหมือนรอบคัดเลือก ไม่มีผลกับการสั่ง Arduino
    found : กรอบที่เก็บไว้    answers : คำตอบ (รอบนี้เป็นภาพสด จึงว่างเสมอ)
    \"\"\"
    img = image.copy()
    t = max(2, img.shape[0] // 300)                  # ความหนาเส้นตามขนาดภาพ
    for d in found:                                  # ที่หาเจอ: กรอบส้ม + ชื่อ + คะแนน
        x1, y1, x2, y2 = map(int, d["box"])
        color = (255, 140, 0)                        # (R, G, B)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        text = d["label"] + f' {d["score"]:.2f}'
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    t / 4, color, max(1, t // 2), cv2.LINE_AA)
    return img
'''

GUIDE = """<div class="guide">
<h3>โจทย์รอบชิง</h3>
<p>ภาพแผงวงจร 4 แบบ: ตัดสินว่าชิ้นส่วน<b>ครบ (OK)</b> หรือ<b>ขาด (NG)</b> แล้วบอกด้วยไฟบน Arduino ·
ฝึกกับรูปตัวอย่าง 20 รูป (ปุ่มรูปภาพเหนือภาพ) · วันแข่งกรรมการวางกระดาษที่พิมพ์ใต้กล้อง</p>
<table class="dbg">
<tr><th>ผล</th><th>ไฟแดง</th><th>ไฟ RGB</th></tr>
<tr><td>OK ชิ้นส่วนครบ</td><td><code>LED R 0</code></td><td><code>RGB 0 255 0</code> เขียว</td></tr>
<tr><td>NG ตะแกรงเซนเซอร์อัลตราโซนิกหาย</td><td><code>LED R 1</code></td><td><code>RGB 255 0 0</code> แดง</td></tr>
<tr><td>NG ชิป IC หาย (หลังบอร์ดอัลตราโซนิก)</td><td><code>LED R 1</code></td><td><code>RGB 0 0 255</code> น้ำเงิน</td></tr>
<tr><td>NG trimpot สีฟ้า หรือหลอด IR หาย</td><td><code>LED R 1</code></td><td><code>RGB 255 255 0</code> เหลือง</td></tr>
<tr><td>NG ช่อง micro USB หาย</td><td><code>LED R 1</code></td><td><code>RGB 255 0 255</code> ม่วง</td></tr>
</table>

<h3>หน้าจอนี้ทำอะไร</h3>
<p>ทุกภาพจากกล้อง: AI ชื่อ <b>OWLv2</b> หาสิ่งที่ตรงกับคำใน <b>prompts.txt</b> →
(<code>my_preprocess</code> ปรับภาพก่อนได้) → <code>my_filter</code> เลือกกรอบที่จะเก็บ → <code>my_control</code> สั่ง <b>Arduino</b> →
<code>my_draw</code> วาดผลบนภาพทางขวา</p>

<h3>เริ่ม</h3>
<ol>
<li><b>prompts.txt</b> — เหมือนรอบคัดเลือก: <code>[ชื่อ]</code> แล้วตามด้วยคำค้นภาษาอังกฤษ บรรทัดละคำ (หลายคำต่อหัวข้อได้
  AI ใช้คำที่ได้คะแนนสูงสุด) · ขีดหน้าคำ <code>- ...</code> = ไม่ใช่สิ่งนี้ · <code>label</code> ของกรอบ = ชื่อหัวข้อ</li>
<li><b>script.py</b> — แก้ <code>my_preprocess</code>, <code>my_filter</code>, <code>my_control</code>, <code>my_draw</code> (มีตัวอย่างให้แก้ต่อ) ·
  โหมด<b>ถ่ายทีละภาพ</b> ภาพที่ถ่ายคือภาพที่ AI เห็นหลัง <code>my_preprocess</code></li>
<li>กด <b>Run</b> หรือ <b>Ctrl+Enter</b> — เริ่มทำงานด้วยโค้ดล่าสุด · แก้โค้ดแล้วกด Run อีกครั้งได้เลย ·
  <b>Stop</b> หยุด AI และหยุดสั่งบอร์ด (ภาพยังขึ้น)</li>
</ol>

<h3>คำสั่ง Arduino (รอบนี้ใช้ไฟ LED และไฟ RGB)</h3>
<table class="dbg">
<tr><th>คำสั่ง</th><th>ทำอะไร</th></tr>
<tr><td><code>LED R 1</code> · <code>LED B 0</code></td><td>ไฟแดง / ไฟน้ำเงิน ติด 1 ดับ 0</td></tr>
<tr><td><code>RGB 255 0 0</code></td><td>ไฟ RGB แดง เขียว น้ำเงิน (0–255)</td></tr>
<tr><td><code>SERVO 90</code></td><td>หมุน servo ไปที่มุม 0–180 องศา</td></tr>
<tr><td><code>BUZZ 200</code></td><td>บัซเซอร์ดัง 200 มิลลิวินาที</td></tr>
</table>
<p>ค่าจากบอร์ดอยู่ใน <code>sensors</code>: <code>A0</code> ปุ่มหมุน · <code>A1</code> แสง · <code>A2</code> อุณหภูมิ (0–1023) ·
<code>D2</code> <code>D3</code> ปุ่มกด · <code>D6</code> อินฟราเรด (0 หรือ 1)</p>

<h3>ทริค</h3>
<ul>
<li>แผงด้านขวาล่าง: กดทดสอบไฟ เลื่อน servo กดบัซเซอร์ พิมพ์คำสั่งเองได้ และดูค่าจากบอร์ดสด ๆ</li>
<li>เขียน <code>print(...)</code> ในฟังก์ชันได้ ผลขึ้นในแถบ Output ด้านล่าง พร้อมสิ่งที่ AI เจอและคำสั่งที่ส่งไป</li>
<li>คำสั่งเดิมซ้ำกันไม่ถูกส่งซ้ำ (บอร์ดไม่ต้องทำงานซ้ำ) ยกเว้น <code>BUZZ</code> · ไฟค้างตามคำสั่งล่าสุด
  ให้ <code>my_control</code> สั่งทั้งไฟแดงและ RGB ทุกครั้ง · กด <b>Run</b> หรือ <b>Stop</b> ไฟดับหมดให้เอง</li>
<li>อยากจำอะไรข้ามภาพ ใช้ตัวแปรนอกฟังก์ชัน + <code>global</code> หรือ <code>time.time()</code> จับเวลา</li>
<li>เหนือภาพมีสองแบบ: <b>ต่อเนื่อง</b> AI ดูภาพไปเรื่อย ๆ · <b>ทีละภาพ</b> AI ดูเฉพาะตอนกดปุ่ม <b>ถ่าย</b> ภาพสดยังขึ้นให้เล็ง ผลของภาพที่ถ่ายขึ้นข้าง ๆ และคำสั่งถูกส่งทุกครั้งที่ถ่าย</li>
<li>AI ช้า (ไม่มีการ์ดจอ หรือบน Colab): ภาพสดยังลื่น กรอบที่เห็นมาจากภาพที่ AI ดูล่าสุด ค้างไว้จนผลใหม่มา</li>
<li>แก้พังไม่ต้องกลัว: ข้อผิดพลาดขึ้นในแถบ Output พร้อมเลขบรรทัด · ปุ่ม <b>โค้ดตั้งต้น</b> เอา script.py แบบแรกกลับมา</li>
<li>แต่ละหัวข้อคิดคะแนนแยกกัน ที่เดียวกันอาจขึ้นได้หลายหัวข้อ · ชิ้นเล็ก ๆ AI อาจหาไม่เจอ ลองให้ AI หาตัวบอร์ด
  แล้วใช้ numpy / OpenCV ดูภาพในกรอบนั้นเอง</li>
<li><code>my_filter</code> ใส่ค่าเพิ่มในกรอบได้ เช่น <code>d["bright"] = ...</code> แล้วใช้ต่อใน <code>my_control</code> ได้</li>
<li><code>my_preprocess</code> ตัดเฉพาะส่วน: <code>return image[y0:y1, x0:x1], x0, y0</code> กรอบจะถูกเลื่อนกลับให้ตรงภาพจริง</li>
<li>เช็กกับรูปฝึกให้ครบทั้ง 20 รูป และลองกับกระดาษที่พิมพ์ด้วย (แสงจริงต่างจากรูป)</li>
</ul>

<h3>บันทึกงาน</h3>
<p>ใส่<b>ชื่อทีม</b> → กด <b>บันทึก</b> ได้ไฟล์ <code>.json</code> (คำค้น + script) · ปุ่ม <b>เปิด</b> โหลดไฟล์นั้นกลับมาทำต่อ ·
งานถูกเก็บอัตโนมัติทุกครั้งที่กด Run ด้วย</p>
</div>"""


def parse_prompts(text):
    """prompts.txt, as in round 1 -> (Prompts, [(line, message), ...]).
    [label] starts a heading; the words under it are that label's (the AI uses the best one at each spot);
    "- words" = not this (for every label); a word outside any heading is a label of its own."""
    classes, negs, errors, cur = {}, [], [], None
    for n, raw in enumerate(text.split("\n"), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\[\s*([A-Za-z0-9_][A-Za-z0-9_ -]*?)\s*\]", line)
        if m:
            cur = m.group(1)
            classes.setdefault(cur, [])
            continue
        if line.startswith("["):
            errors.append((n, "หัวข้อต้องเป็น [ชื่อ] ภาษาอังกฤษ ตัวเลข หรือ _"))
            continue
        neg = line.startswith("-")
        word = line[1:].strip() if neg else line
        if not word:
            continue
        if any("\u0e00" <= ch <= "\u0e7f" for ch in word):
            errors.append((n, f"ใช้ภาษาอังกฤษ AI ไม่รู้จักภาษาไทย: {word}"))
        if neg:
            if word not in negs:
                negs.append(word)
            continue
        label = cur if cur is not None else word
        ws = classes.setdefault(label, [])
        if word in ws:
            errors.append((n, f"ซ้ำกับบรรทัดก่อนหน้า: {word}"))
            continue
        ws.append(word)
    for label, ws in classes.items():
        if not ws:
            errors.append((0, f"หัวข้อ [{label}] ยังไม่มีคำค้น"))
    return Prompts({k: v for k, v in classes.items() if v}, negs), errors


class Prompts(dict):
    """{label: [word, ...]} plus .negatives (the "- not this" words)."""

    def __init__(self, classes, negatives):
        super().__init__(classes)
        self.negatives = negatives


EDITOR_JS = r'''
<script>
(function(){
  if (window.__siitecEditor) return; window.__siitecEditor = 1;
  // Colours come from a highlighted copy of the text drawn under a see-through textarea
  // (no library, nothing to download): same font, same padding, same scroll.
  var PY = new RegExp([
    /(#.*)/.source,                                                        // 1 comment
    /("{3}[\s\S]*?(?:"{3}|$)|'{3}[\s\S]*?(?:'{3}|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)/.source,  // 2 string
    /(\b(?:def|class|return|if|elif|else|for|while|in|not|and|or|is|import|from|as|continue|break|pass|try|except|finally|with|lambda|global|raise|yield|del|assert)\b)/.source, // 3
    /(\b(?:True|False|None)\b)/.source,                                    // 4
    /(\b\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\b)/.source,                         // 5 number
    /(\b(?:print|len|range|int|float|str|list|dict|tuple|set|max|min|abs|sorted|round|sum|enumerate|zip|map|any|all|isinstance)\b)/.source, // 6
    /(\b[A-Z][A-Z0-9_]+\b)/.source,                                        // 7 CONSTANT
    /(\b[A-Za-z_]\w*(?=\())/.source                                        // 8 call / def name
  ].join('|'), 'g');
  var CLS = [null, 'c', 's', 'k', 'k2', 'n', 'b', 'v', 'f'];
  function esc(x){ return x.replace(/&/g, '&amp;').replace(/</g, '&lt;'); }
  function py(src){
    var out = '', last = 0, m;
    PY.lastIndex = 0;
    while ((m = PY.exec(src))){
      if (!m[0]){ PY.lastIndex++; continue; }
      var k = 1; while (m[k] === undefined) k++;
      out += esc(src.slice(last, m.index)) + '<span class="h' + CLS[k] + '">' + esc(m[0]) + '</span>';
      last = PY.lastIndex;
    }
    return out + esc(src.slice(last));
  }
  function prompts(src){
    return src.split('\n').map(function(line){
      var note = '', i = line.indexOf('#');
      if (i >= 0){ note = '<span class="hc">' + esc(line.slice(i)) + '</span>'; line = line.slice(0, i); }
      var m = line.match(/^(\s*)(\[[^\]]*\]?)(.*)$/);
      if (m) return esc(m[1]) + '<span class="hh">' + esc(m[2]) + '</span>' + esc(m[3]) + note;
      m = line.match(/^(\s*)(-)(.*)$/);
      if (m) return esc(m[1]) + '<span class="hneg">-</span><span class="hnegt">' + esc(m[3]) + '</span>' + note;
      return esc(line) + note;
    }).join('\n');
  }
  function runFrom(t){
    t.dispatchEvent(new Event('input', {bubbles: true}));
    var b = t.closest('.siitec').querySelector('button.run-btn');
    if (b) setTimeout(function(){ b.click(); }, 60);
  }
  function setup(t){
    var isPy = !!t.closest('.lang-python');
    var g = document.createElement('div'); g.className = 'gutter';
    var wrap = document.createElement('div'); wrap.className = 'edwrap';
    var pre = document.createElement('pre'); pre.className = 'hl'; pre.setAttribute('aria-hidden', 'true');
    t.parentElement.style.alignItems = 'stretch';  // the widget row lines items up by baseline
    t.parentElement.insertBefore(g, t);
    t.parentElement.insertBefore(wrap, t);
    wrap.appendChild(pre); wrap.appendChild(t);
    var shown = null;
    function draw(){
      var v = t.value;
      if (v !== shown){
        pre.innerHTML = (isPy ? py(v) : prompts(v)) + '\n ';
        var n = v.split('\n').length;
        if (g.dataset.n != n){ var a = []; for (var i = 1; i <= n; i++) a.push(i); g.textContent = a.join('\n'); g.dataset.n = n; }
        shown = v;
      }
      pre.scrollTop = t.scrollTop; pre.scrollLeft = t.scrollLeft; g.scrollTop = t.scrollTop;
    }
    t.addEventListener('input', draw); t.addEventListener('scroll', draw); draw();
    setInterval(draw, 300);                     // the text can also change from Python (Open, reset)
    t.addEventListener('keydown', function(e){
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)){ e.preventDefault(); runFrom(t); return; }
      if (e.key === 'Enter' && isPy && !e.shiftKey){          // keep the line's indent, one more after ':'
        var s0 = t.selectionStart, v0 = t.value, ls = v0.lastIndexOf('\n', s0 - 1) + 1;
        var ind = v0.slice(ls, s0).match(/^[ \t]*/)[0];
        if (/:\s*$/.test(v0.slice(ls, s0))) ind += '    ';
        e.preventDefault();
        t.setRangeText('\n' + ind, s0, t.selectionEnd, 'end');
        t.dispatchEvent(new Event('input', {bubbles: true}));
        return;
      }
      if (e.key !== 'Tab') return;
      e.preventDefault();
      t.setRangeText('    ', t.selectionStart, t.selectionEnd, 'end');
      t.dispatchEvent(new Event('input', {bubbles: true}));
    });
  }
  function hook(){
    document.querySelectorAll('.siitec-code > textarea:not([data-ed])').forEach(function(t){
      t.dataset.ed = 1; t.spellcheck = false; setup(t);
    });
  }
  document.addEventListener('click', function(e){
    var s = e.target.closest && e.target.closest('.siitec .shot[data-i]');
    if (!s) return;
    var inp = s.closest('.siitec').querySelector('.jump input');
    if (!inp) return;
    inp.value = s.dataset.i + ':' + Date.now();
    inp.dispatchEvent(new Event('input', {bubbles: true}));
  });
  setInterval(hook, 500);                      // new screens appear when a cell runs
  hook();
})();
</script>
'''


def _script_line(e):
    """Line number inside the team's script for an error raised there (or None)."""
    if isinstance(e, SyntaxError) and e.filename == "<script>":
        return e.lineno
    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "<script>"]
    return lines[-1] if lines else None


def _err_text(e):
    line = _script_line(e)
    msg = e.msg if isinstance(e, SyntaxError) else str(e)
    return f"{type(e).__name__}: {msg}" + (f"  (บรรทัด {line})" if line else "")


class _Printed:
    """What the team's code prints (the last lines), for the output panel. Safe from several threads."""

    def __init__(self, keep=30):
        self.lines = collections.deque(maxlen=keep)
        self.n = 0

    def print(self, *args, sep=" ", end="\n", **_):
        text = sep.join(str(a) for a in args) + end
        for line in text.rstrip("\n").split("\n"):
            self.lines.append(line)
        self.n += 1


def default_draw(image, found):
    """Built-in drawing, used when the script has no my_draw (or it fails)."""
    img = image.copy()
    labels = []
    for d in found:
        if d["label"] not in labels:
            labels.append(d["label"])
        c = PALETTE[labels.index(d["label"]) % len(PALETTE)]
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, f'{d["label"]} {d.get("score", 0):.2f}', (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, c, 2, cv2.LINE_AA)
    return img


def _jpeg(rgb, quality=80):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


_BLACK = base64.b64encode(_jpeg(np.zeros((480, 640, 3), np.uint8), 50)).decode()   # the snapshot side before the first shot


def _overlay_png(img, drawn):
    """What my_draw changed on the picture, as a PNG that is see-through elsewhere ('' = nothing drawn).
    Colab lays it over the browser's own live picture."""
    changed = np.any(drawn != img, axis=2)
    if not changed.any():
        return ""
    rgba = np.dstack([drawn, (changed * 255).astype(np.uint8)])
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return base64.b64encode(buf.tobytes()).decode()


def _cmd_key(cmd):
    """What a command sets, for not sending the same thing twice: 'LED R', 'SERVO', 'RGB'.
    None = always send (BUZZ, READ, anything else)."""
    p = cmd.upper().split()
    if not p:
        return None
    if p[0] == "LED" and len(p) > 1:
        return "LED " + p[1]
    if p[0] in ("SERVO", "RGB"):
        return p[0]
    return None


class Sensors:
    """sensors["A0"] -> 512. On your computer a value is read from the board when the script first asks for it
    in a loop; on Colab the page has read them all with the picture. None when there is no board."""

    def __init__(self, read):
        self._read, self._got = read, {}

    def __getitem__(self, k):
        k = str(k).upper()
        if k not in self._got:
            self._got[k] = self._read(k)
        return self._got[k]

    def get(self, k, default=None):
        v = self[k]
        return default if v is None else v

    def __contains__(self, k):
        return self[k] is not None

    def __repr__(self):
        return repr({k: self[k] for k in SENSORS})


def _parse_read(k, reply):
    p = (reply or "").split()
    if len(p) == 2 and p[0] == k:
        try:
            return int(p[1])
        except ValueError:
            pass
    return None


# ------------------------------------------------------------------ the board: on this computer or in the browser

class LocalBoard:
    """The Arduino through pyserial; one command at a time (the loop, the panel and the sensors share it)."""

    def __init__(self, port=None):
        self.ard = sio.open_arduino(port)
        self.name = self.ard.port
        self.lock = threading.Lock()
        self.log = collections.deque(maxlen=8)
        self.ok = True

    def send(self, cmd, log=True):
        with self.lock:
            if not self.ok:
                r = "ไม่ได้ต่อ Arduino"
            else:
                try:
                    r = self.ard.send(cmd)
                except Exception as e:            # the cable came out: the App finds the board again when it is back
                    r = f"ERR {e}"
                    self.ok = False
                    self.close()
        if log:
            self.log.append((cmd, r))
        return r

    def read(self, k):
        return _parse_read(k, self.send("READ " + k, log=False))

    def close(self):
        try:
            self.ard.close()
        except Exception:
            pass


class BrowserBoard:
    """Colab: commands wait here until the page's next call takes them; the page sends back the replies."""

    def __init__(self):
        self.outbox, self.lock = [], threading.Lock()
        self.log = collections.deque(maxlen=8)
        self.values, self.name, self.ok = {}, "", False

    def send(self, cmd, log=True):
        with self.lock:
            self.outbox.append(cmd)
        return None

    def take(self):
        with self.lock:
            out, self.outbox = self.outbox, []
        return out

    def read(self, k):
        return self.values.get(k)

    def close(self):
        pass


class NoBoard:
    ok, name = False, ""

    def __init__(self):
        self.log = collections.deque(maxlen=8)

    def send(self, cmd, log=True):
        if log:
            self.log.append((cmd, "ไม่ได้ต่อ Arduino"))

    def read(self, k):
        return None

    def close(self):
        pass


# ------------------------------------------------------------------ the AI loop

def _n_params(fn):
    try:
        return len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return 2


def _as_picture(out):
    """my_preprocess's answer as an RGB picture for the AI: (picture, None) or (None, the problem in Thai)."""
    if out is None:
        return None, "my_preprocess ไม่ได้ return ภาพ — ลืม return image หรือเปล่า"
    a = np.asarray(out)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim == 2:                           # black and white: the AI wants three colour channels
        a = np.stack([a] * 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = a[:, :, :3]
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 16:
        return None, f"my_preprocess ต้อง return ภาพ (สูง x กว้าง x 3 หรือขาวดำ) แต่ได้ {'×'.join(map(str, a.shape)) or type(out).__name__}"
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating) and a.size and float(np.nanmax(a)) <= 1.0:
            a = a * 255
        a = np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a), None


class Brain:
    """OWLv2 and the team's code on the newest picture, in a thread of its own: the picture on the screen never
    waits for the AI, and the AI always looks at the newest picture (older ones are skipped)."""

    def __init__(self, owl, get_board):
        self.owl, self.get_board = owl, get_board
        self.cv = threading.Condition()
        self.frame, self.frame_n, self.seen_n = None, 0, 0
        self.read_sensor = lambda k: None
        self.running, self.alive = False, True
        self.prompts, self.fns = [], {}
        self.found, self.n_dets = [], 0
        self.errors = {}               # function name -> error text (cleared when it works again)
        self.printed = _Printed()
        self.ai_ms, self.loops, self.sent = None, 0, {}
        self.mode, self.snap_after, self.snap_img, self.snap_n = "live", None, None, 0
        self.req, self.pending = 0, 0.0   # the newest request (Run / snapshot) and since when it waits for the AI
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def start(self, prompts, fns, printed):
        with self.cv:
            self.prompts, self.fns, self.printed = prompts, fns, printed
            self.errors, self.found, self.n_dets, self.loops, self.sent = {}, [], 0, 0, {}
            self.running = True
            self.req += 1
            self.pending = time.time() if self.mode == "live" else 0.0
            self.cv.notify_all()

    def stop(self):
        with self.cv:
            self.running = False
            self.found = []
            self.pending = 0.0

    def close(self):
        with self.cv:
            self.alive = self.running = False
            self.cv.notify_all()

    def set_mode(self, mode):
        """'live' = the AI looks at every newest picture; 'snap' = only at the picture after snap()."""
        with self.cv:
            self.mode, self.snap_after, self.found = mode, None, []
            self.pending = 0.0
            self.cv.notify_all()

    def snap(self):
        """Snapshot mode: look once, at the next picture."""
        with self.cv:
            self.snap_after = self.frame_n
            self.req += 1
            self.pending = time.time()
            self.cv.notify_all()

    @property
    def busy(self):
        """A Run or snapshot is still waiting for the AI (given up after 20 s: no picture came)."""
        return bool(self.pending) and time.time() - self.pending < 20

    def _ready(self):
        if not self.running:
            return False
        if self.mode == "snap":
            return self.snap_after is not None and self.frame_n > self.snap_after
        return self.frame_n != self.seen_n

    def feed(self, img, read_sensor):
        with self.cv:
            self.frame, self.read_sensor = img, read_sensor
            self.frame_n += 1
            self.cv.notify_all()

    def _call(self, name, *args):
        fn = self.fns.get(name)
        try:
            out = fn(*args)
            self.errors.pop(name, None)
            return out, True
        except Exception as e:
            self.errors[name] = _err_text(e)
            return None, False

    def _work(self):
        while True:
            with self.cv:
                while self.alive and not self._ready():
                    self.cv.wait(0.5)
                if not self.alive:
                    return
                img, self.seen_n, read = self.frame, self.frame_n, self.read_sensor
                is_snap = self.mode == "snap"
                self.snap_after = None
                req = self.req
                prompts, fns = self.prompts, self.fns
            t = time.time()
            seen = img                        # what the AI looks at: the team's my_preprocess, if any
            offset = None
            if "my_preprocess" in fns:
                out, ok = self._call("my_preprocess", img.copy())
                if ok and isinstance(out, tuple) and len(out) == 3:   # a crop: (picture, x0, y0)
                    try:
                        offset = (float(out[1]), float(out[2]))
                        out = out[0]
                    except (TypeError, ValueError):
                        ok = False
                        self.errors["my_preprocess"] = "ตัดภาพ: return image[y0:y1, x0:x1], x0, y0  (x0 และ y0 ต้องเป็นตัวเลข)"
                if ok:
                    seen, err = _as_picture(out)
                    if err:
                        self.errors["my_preprocess"] = err
                        seen = img
            try:
                dets = self.owl.find(seen, prompts, prompts.negatives, threshold=DETECT_MIN)[:MAX_DETECTIONS] if prompts else []
                if offset is not None:                     # a crop: boxes moved back to where it was cut
                    for d in dets:
                        x1, y1, x2, y2 = d["box"]
                        d["box"] = [x1 + offset[0], y1 + offset[1], x2 + offset[0], y2 + offset[1]]
                elif seen.shape[:2] != img.shape[:2]:     # a whole picture made smaller or larger: scaled back
                    sx, sy = img.shape[1] / seen.shape[1], img.shape[0] / seen.shape[0]
                    for d in dets:
                        x1, y1, x2, y2 = d["box"]
                        d["box"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
                self.errors.pop("AI", None)
            except Exception as e:
                dets = []
                self.errors["AI"] = f"{type(e).__name__}: {e}"
            ms = (time.time() - t) * 1000
            self.ai_ms = ms if self.ai_ms is None else 0.7 * self.ai_ms + 0.3 * ms
            found = [d for d in dets if d["score"] >= 0.2]
            if "my_filter" in fns:
                out, ok = self._call("my_filter", img, [dict(d, box=list(d["box"])) for d in dets])
                if ok:
                    if isinstance(out, (list, tuple)) and all(isinstance(d, dict) and "box" in d for d in out):
                        found = list(out)
                    else:
                        self.errors["my_filter"] = "my_filter ต้อง return list ของกรอบ (เหมือน detections) — ลืม return หรือเปล่า"
            cmds = []
            if "my_control" in fns:
                out, ok = self._call("my_control", found, Sensors(read))
                if ok:
                    if out is None:
                        out = []
                    if isinstance(out, str):
                        out = [out]
                    if isinstance(out, (list, tuple)) and all(isinstance(c, str) for c in out):
                        cmds = [c.strip() for c in out if c.strip()]
                    else:
                        self.errors["my_control"] = "my_control ต้อง return list ของคำสั่ง (ข้อความ) เช่น [\"LED R 1\"]"
            with self.cv:
                if not self.running:          # Stop was pressed while the AI was looking
                    continue
                self.found, self.n_dets = found, len(dets)
                self.loops += 1
                if is_snap:
                    self.sent = {}            # every snapshot sends its commands, even the same as last time
            if is_snap and offset is not None:   # a crop: shown in its place, the rest dimmed
                canvas = (img * 0.35).astype(np.uint8)
                ox, oy = int(offset[0]), int(offset[1])
                h, w = min(seen.shape[0], img.shape[0] - oy), min(seen.shape[1], img.shape[1] - ox)
                if h > 0 and w > 0:
                    canvas[oy:oy + h, ox:ox + w] = seen[:h, :w]
                seen = canvas
            if is_snap:                       # the snapshot shows the picture the AI saw
                if seen.shape[:2] != img.shape[:2]:
                    seen = cv2.resize(seen, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
                self.snap_img = self._draw(seen, found)
                self.snap_n += 1
            if self.req == req:                # the answer to the newest Run / snapshot is on the screen
                self.pending = 0.0
            board = self.get_board()
            for c in cmds:
                key = _cmd_key(c)
                if key and self.sent.get(key) == c.upper():
                    continue
                if key:
                    self.sent[key] = c.upper()
                self.unsent(c, board.send(c))

    def unsent(self, cmd, reply):
        """A command the board did not take (cable out, no board) is sent again next time."""
        if reply is not None and not str(reply).startswith("OK"):
            key = _cmd_key(cmd)
            if key and self.sent.get(key) == cmd.upper():
                self.sent.pop(key, None)

    def draw(self, img):
        """The live picture: my_draw (or the built-in drawing) with the latest boxes; none in snapshot mode."""
        if self.mode == "snap":
            return img
        return self._draw(img, self.found if self.running else [])

    def _draw(self, img, found):
        fn = self.fns.get("my_draw") if self.running else None
        if fn:
            try:
                args = [img.copy(), [dict(d, box=list(d["box"])) for d in found]]
                if _n_params(fn) >= 3:                # round 1's my_draw(image, found, answers): no answers live
                    args.append([])
                res = fn(*args)
                a = None if res is None else np.asarray(res)
                if a is None:
                    self.errors["my_draw"] = "my_draw ไม่ได้ return ภาพ — ลืม return img หรือเปล่า"
                elif a.ndim != 3 or a.shape[2] != 3 or a.shape[:2] != img.shape[:2]:
                    self.errors["my_draw"] = (f"my_draw ต้อง return ภาพสีขนาดเดิม {img.shape[0]}×{img.shape[1]}×3 "
                                              f"แต่ได้ {'×'.join(map(str, a.shape)) or type(res).__name__}")
                else:
                    self.errors.pop("my_draw", None)
                    return np.clip(a, 0, 255).astype(np.uint8)
            except Exception as e:
                self.errors["my_draw"] = _err_text(e)
        return default_draw(img, found)


# ------------------------------------------------------------------ Colab: the page's loop

COLAB_JS = r"""
<script>
(async () => {
  const ID = '%(id)s', FN = 'siitec.frame.' + ID, KEYS = %(keys)s;
  let root = null;
  for (let i = 0; i < 100 && !root; i++) { root = document.querySelector('.live[data-id="' + ID + '"]'); if (!root) await new Promise(r => setTimeout(r, 100)); }
  if (!root) return;
  const ovl = root.querySelector('img.ovl'), snap = root.querySelector('img.snap'), msg = root.querySelector('.live-msg'),
        pic = root.querySelector('img.pic'),
        pbtn = root.querySelector('.live-port'), cbtn = root.querySelector('.live-cam');
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const S = { lines: [], waiters: [], buf: '', cam: 'wait', port: 'wait' };
  const say = t => { msg.textContent = t; };
  // camera: the live picture comes straight from it and never waits for Python
  const INSIDE = /integrated|built-?in|facetime|internal|front|\bir\b|infrared|hello|macbook|imac|studio display|iphone|ipad|desk ?view|ในตัว|ด้านหน้า/i;
  // a Mac names its own camera 'MacBook Air Camera' or, in Thai, 'กล้อง MacBook Air'; iPhone = Continuity Camera
  // the camera on a USB cable first, the laptop's own if there is none (labels need the camera allowed once)
  const bestCam = async () => {
    const ds = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput' && d.deviceId);
    if (!ds.length) return null;
    const ext = ds.filter(d => !INSIDE.test(d.label));
    let saved = ''; try { saved = localStorage.getItem('siitec-camera') || ''; } catch (e) {}
    const mine = saved && ds.find(d => d.label === saved);          // the camera picked with the switch button
    const d = mine || ((ext.length === ds.length && ds.length > 1) ? ds[ds.length - 1] : (ext[0] || ds[0]));
    return { id: d.deviceId, ext: !!mine || ext.includes(d), n: ds.length, all: ds };
  };
  const v = S.video = root.querySelector('video');
  v.muted = true; v.playsInline = true; S.canvas = document.createElement('canvas');
  const camOpen = async (id, ext) => {
    S.camOpening = true;
    try {
      const size = { width: 640, height: 480 };
      const stream = await navigator.mediaDevices.getUserMedia({ video: id ? { ...size, deviceId: { exact: id } } : size });
      if (S.stream) S.stream.getTracks().forEach(t => t.stop());
      S.stream = stream; v.srcObject = stream; await v.play();
      const tr = stream.getVideoTracks()[0];
      S.camId = tr.getSettings().deviceId; S.camExt = !!ext; S.camLabel = tr.label || ''; S.cam = 'ok';
      tr.onended = () => { S.cam = 'lost'; };
    } catch (e) { if (S.cam !== 'lost') S.cam = String(e.message || e); }
    S.camOpening = false;
  };
  // plug and play: a camera that comes out is found again, a camera plugged in on a cable is taken over the laptop's
  const camCheck = async () => {
    if (S.camOpening) return;
    let b = null;
    try { b = await bestCam(); } catch (e) {}
    const live = S.stream && S.stream.getVideoTracks()[0].readyState === 'live';
    cbtn.style.display = (b && b.n > 1) ? 'block' : 'none';
    if (!b) { if (S.cam === 'ok' && !live) S.cam = 'lost'; return; }
    if (!live || (b.id !== S.camId && b.ext && !S.camExt)) await camOpen(b.id, b.ext);
    cbtn.title = S.camLabel;
  };
  // more than one camera: the button takes the next one and remembers it (by name) for the next time
  cbtn.onclick = async () => {
    let b = null;
    try { b = await bestCam(); } catch (e) {}
    if (!b || b.n < 2 || S.camOpening) return;
    const i = b.all.findIndex(d => d.deviceId === S.camId), d = b.all[(i + 1) %% b.all.length];
    try { localStorage.setItem('siitec-camera', d.label); } catch (e) {}
    await camOpen(d.deviceId, true);
    cbtn.title = S.camLabel;
  };
  await camOpen(null, false);               // asks for the camera the first time; then the right one is chosen
  if (S.cam === 'ok') await camCheck();
  try { navigator.mediaDevices.addEventListener('devicechange', camCheck); } catch (e) {}
  // serial
  const pump = async (dev, gen) => {
    const dec = new TextDecoder();
    try {
      while (true) {
        const { value, done } = await S.reader.read();
        if (done) break;
        S.buf += dec.decode(value);
        let i;
        while ((i = S.buf.indexOf('\n')) >= 0) {
          const l = S.buf.slice(0, i).trim(); S.buf = S.buf.slice(i + 1);
          const w = S.waiters.shift(); if (w) w(l); else S.lines.push(l);
        }
      }
    } catch (e) {}
    if (S.gen !== gen) return;               // the pump of an earlier opening (the same port object comes back)
    S.writer = null; S.port = 'lost';         // the cable came out: plug() opens it again when it is back
    try { S.reader.releaseLock(); } catch (e) {}
    try { await dev.close(); } catch (e) {}
    S.dev = null;
  };
  const line = ms => new Promise(res => {
    if (S.lines.length) return res(S.lines.shift());
    const t = setTimeout(() => { S.waiters = S.waiters.filter(x => x !== f); res('TIMEOUT'); }, ms);
    const f = l => { clearTimeout(t); res(l); };
    S.waiters.push(f);
  });
  const send = async (cmd, ms) => {
    if (!S.writer || S.port !== 'ok') return 'ไม่ได้ต่อ Arduino';   // also while a board is starting up
    S.lines = [];
    try { await S.writer.write(new TextEncoder().encode(cmd + '\n')); } catch (e) { return 'ERR ' + e.message; }
    return await line(ms);
  };
  const openPort = async p => {
    if (S.opening || S.writer) return;
    S.opening = true;
    try {
      await p.open({ baudRate: 9600 });
      const gen = S.gen = (S.gen || 0) + 1;
      S.dev = p; S.buf = ''; S.lines = [];
      S.writer = p.writable.getWriter(); S.reader = p.readable.getReader(); pump(p, gen);
      pbtn.style.display = 'none';
      await line(3000);                      // an Uno restarts when its port opens, then says READY
      if (S.gen === gen && S.writer) S.port = 'ok';
    } catch (e) { S.writer = null; if (S.port !== 'lost') S.port = String(e.message || e); }
    S.opening = false;
  };
  // plug and play: a board this page was allowed before is opened again as soon as it is plugged back in
  const plug = async () => {
    if (S.writer || S.opening) return;
    try { const ps = await navigator.serial.getPorts(); if (ps.length) await openPort(ps[0]); } catch (e) {}
  };
  try { navigator.serial.addEventListener('connect', plug); } catch (e) {}
  const plugTimer = setInterval(() => { if (!document.body.contains(root)) clearInterval(plugTimer); else { plug(); if (S.cam === 'ok' || S.cam === 'lost') camCheck(); } }, 2000);
  try {
    const ports = await navigator.serial.getPorts();
    if (ports.length) await openPort(ports[0]);
    else {
      try { await navigator.serial.requestPort({ filters: [] }).catch(() => null); } catch (e) {}  // asks Colab for permission
      S.port = 'none'; pbtn.style.display = 'block';
    }
  } catch (e) {                            // Colab has not been allowed the USB port yet: this asks it (Accept, run again)
    S.port = 'perm';
    try { await navigator.serial.requestPort({ filters: [] }).catch(() => null); } catch (e2) {}
  }
  pbtn.onclick = async () => {
    try { const p = await navigator.serial.requestPort(); await openPort(p); } catch (e) { S.port = String(e.message || e); }
  };
  // the loop: picture + sensors to Python, commands back to the board. Up to 3 pictures are on their way at once,
  // so the trip to Colab and back (often most of a second) does not set the pace.
  let replies = [], cmds = [], inflight = 0, sent = 0, shown = 0, done = false, failed = 0;
  const apply = (n, d) => {
    if (!d) { done = true; return; }          // this screen was replaced by a newer one
    for (const c of d.cmds || []) cmds.push(c);
    if (n < shown) return;                     // an older answer that came late
    shown = n;
    if (d.ovl) { ovl.src = 'data:image/png;base64,' + d.ovl; ovl.style.visibility = 'visible'; }   // kept until the next one
    else ovl.style.visibility = 'hidden';
    if (d.snap) snap.src = 'data:image/jpeg;base64,' + d.snap;
    root.classList.toggle('snapmode', d.mode === 'snap');
    S.src = d.src; root.classList.toggle('pics', d.src === 'pics');   // the practice pictures instead of the camera
    if (d.pic) pic.src = 'data:image/jpeg;base64,' + d.pic;
    say(d.msg || '');
  };
  while (!done && document.body.contains(root)) {
    while (cmds.length) { const c = cmds.shift(); replies.push([c, await send(c, 2000)]); }
    if (inflight >= 3) { await sleep(15); continue; }
    if (Date.now() - failed < 1000) { await sleep(200); continue; }   // Python did not answer: try again slowly
    let b64 = '';
    if (S.cam === 'ok' && S.video.videoWidth && S.src !== 'pics') {
      const v = S.video, c = S.canvas;
      c.width = 640; c.height = Math.round(640 * v.videoHeight / v.videoWidth);
      c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
      b64 = c.toDataURL('image/jpeg', 0.75).split(',')[1];
    }
    const sens = {};
    if (S.port === 'ok') for (const k of KEYS) { const r = (await send('READ ' + k, 500)).split(' '); sens[k] = (r.length === 2 && r[0] === k) ? parseInt(r[1]) : null; }
    const n = ++sent, rep = replies; replies = [];
    inflight++;
    google.colab.kernel.invokeFunction(FN, [b64, sens, rep, S.cam, S.port, (S.camExt ? 'usb' : 'inside') + '|' + (S.camLabel || '')], {})
      .then(res => apply(n, res.data['application/json']))
      .catch(e => { failed = Date.now(); say('ต่อกับ Python ไม่ได้ (Colab หลุด?) — รันเซลล์นี้ใหม่'); })
      .finally(() => { inflight--; });
    await sleep(b64 ? 60 : (S.src === 'pics' ? 100 : 300));
  }
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  try { await S.reader.cancel(); S.reader.releaseLock(); S.writer.releaseLock(); } catch (e) {}
})();
</script>
"""

LIGHTS_OFF = ("LED R 0", "LED B 0", "RGB 0 0 0")
_CURRENT = None   # the App on screen: a new one (the cell run again) closes the old one's camera and port first


class App:
    def __init__(self, camera=None, port=None, folder="."):
        global _CURRENT
        if _CURRENT is not None:
            _CURRENT.close()
        _CURRENT = self
        self.folder = Path(folder)
        self.colab = sio.ON_COLAB
        self.id = uuid.uuid4().hex[:8]
        self.cam, self.board = None, NoBoard()
        self._switching = False
        self.cam_msg, self.board_msg = "", ""
        self.alive = True
        box = _html()
        box.add_class("setup")
        self.setup_view = W.VBox([_html(STYLE), box])
        self.setup_view.add_class("siitec")
        display(self.setup_view)
        lines = []

        def show():
            box.value = "<br>".join(lines)

        def step(label, fn, fatal=True):
            lines.append(_ic("loader-circle", "spin") + f" {label}")
            show()
            try:
                v = fn()
            except Exception as e:
                lines[-1] = (_ic("circle-x", "err") if fatal else _ic("triangle-alert", "fa")) + \
                            f' {label} — <span class="{"err" if fatal else "fa"}">{html.escape(str(e))}</span>'
                show()
                if fatal:
                    raise
                return None
            lines[-1] = _ic("circle-check", "ok") + f" {label}"
            show()
            return v

        import torch
        if torch.cuda.is_available():
            self.device = torch.cuda.get_device_name(0)
            step(f"GPU {self.device}", lambda: None)
        else:
            self.device = "CPU"
            lines.append(_ic("triangle-alert", "fa") + " ไม่มี GPU — AI ช้า (หลายวินาทีต่อภาพ)"
                         + (" · Colab: <b>Runtime ▸ Change runtime type ▸ T4 GPU</b>" if self.colab else ""))
        try:                                  # no download bars or token warnings above the screen
            import logging
            import warnings
            from transformers.utils import logging as tl
            tl.disable_progress_bar()
            tl.set_verbosity_error()
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
            warnings.filterwarnings("ignore", message=".*unauthenticated.*")
        except Exception:
            pass
        self.owl = step("โหลดโมเดล OWLv2 (ครั้งแรกดาวน์โหลดราว 600 MB)", sio.load_owl)
        if self.colab:
            self.board = BrowserBoard()
            lines.append(_ic("circle-help", "muted") + " กล้องและ Arduino เปิดผ่านเบราว์เซอร์ในหน้าจอด้านล่าง"
                         " (ครั้งแรก Colab ถามสิทธิ์: กด <b>Accept</b> แล้วรันเซลล์นี้ใหม่)")
        else:
            self._camera = camera
            self.cam = step("เปิดกล้อง", lambda: self._open_camera_first(camera), fatal=False)
            if self.cam is None:
                self.cam_msg = "เปิดกล้องไม่ได้ — เสียบกล้องแล้วหน้าจอจะเปิดให้เอง"
            threading.Thread(target=self._camera_watch, daemon=True).start()
            b = step("เชื่อมต่อ Arduino", lambda: LocalBoard(port), fatal=False)
            if b is not None:
                self.board = b
            else:
                self.board_msg = "ไม่ได้ต่อ Arduino"
                lines.append(_ic("circle-help", "muted") + " เสียบ Arduino ทีหลังได้ หน้าจอจะต่อให้เอง")
            self._port = port
            threading.Thread(target=self._board_watch, daemon=True).start()
        lines.append("พร้อมแล้ว")
        show()
        self.brain = Brain(self.owl, lambda: self.board)
        self.js_out = W.Output(layout=W.Layout(display="none"))
        saved = self._load_autosave()
        self.first_run_done = bool(saved)
        self.team = saved.get("team", "")
        self.prompts_text = saved.get("prompts_text") or PROMPTS_TEMPLATE
        self.script = saved.get("script") or SCRIPT_TEMPLATE
        self.problems, self.printed = [], _Printed()
        self.view_fps, self._last_frame, self._last_panel = None, None, 0.0
        self.mode, self._snap_shown = "live", 0
        self.source, self.pics, self.pic_i, self.pic_img, self._pic_sent = "camera", [], 0, None, -1
        self.sensor_values, self._last_sensors = {}, 0.0
        self.cam_state, self.port_state = ("ok" if self.cam else "off"), ("ok" if self.board.ok else "off")

    # ------------------------------------------------------------ state
    def _load_autosave(self):
        try:
            return json.loads((self.folder / AUTOSAVE).read_text())
        except Exception:
            pass
        try:                                  # a new Colab machine: the copy the browser kept, if any
            from google.colab import output
            got = output.eval_js("(()=>{try{return localStorage.getItem(%s)||''}catch(e){return ''}})()"
                                 % json.dumps(BROWSER_KEY), timeout_sec=5)
            data = json.loads(got) if got else {}
            if isinstance(data, dict) and isinstance(data.get("script", ""), str):
                return data
        except Exception:
            pass
        return {}

    def _autosave(self):
        data = json.dumps({"round": 2, "team": self.team_box.value, "prompts_text": self.prompt_area.value,
                           "script": self.script_area.value}, ensure_ascii=False, indent=1)
        try:
            (self.folder / AUTOSAVE).write_text(data)
        except Exception:
            pass
        if self.colab:
            try:
                with self.js_out:
                    self.js_out.clear_output()
                    display(Javascript("try{localStorage.setItem(%s,%s)}catch(e){}" % (json.dumps(BROWSER_KEY), json.dumps(data))))
            except Exception:
                pass

    # ------------------------------------------------------------ Run / Stop
    def _press(self):
        """Read both files and (re)start the loop with them."""
        if self.brain.busy:                   # pressed again before the AI answered the last press
            return
        prompts, perr = parse_prompts(self.prompt_area.value)
        self.problems = [f"prompts.txt บรรทัด {n}: {m}" if n else f"prompts.txt: {m}" for n, m in perr]
        if not prompts:
            self.problems.append("prompts.txt ยังไม่มีคำให้ AI หา")
        printed = _Printed()
        fns = {}
        try:
            ns = {"np": np, "cv2": cv2, "time": time, "print": printed.print, "__name__": "script"}
            exec(compile(self.script_area.value, "<script>", "exec"), ns)
            fns = {k: ns[k] for k in ("my_preprocess", "my_filter", "my_control", "my_draw") if callable(ns.get(k))}
            for k in ("my_filter", "my_control", "my_draw"):
                if k not in fns:
                    self.problems.append(f"script.py ไม่มี def {k}")
        except Exception as e:
            self.problems.append("script.py  " + _err_text(e) + "  → ยังไม่เริ่ม แก้แล้วกด Run ใหม่")
            self.printed = printed
            self.brain.stop()
            self._lights_off()
            self._set_running(False)
            self._autosave()
            self._panels(force=True)
            return
        self.printed = printed
        self._lights_off()
        self.brain.start(prompts, fns, printed)
        if self.source == "pics":             # the practice pictures: Run looks at the picture on the screen
            self.brain.snap()
        self._set_running(True)
        self._autosave()
        self._panels(force=True)

    def _stop(self):
        self.brain.stop()
        self._lights_off()
        self._set_running(False)
        self._panels(force=True)

    def _lights_off(self):
        """Run and Stop start from dark lights: a light the team's code no longer sets does not stay on."""
        if self.board.ok:
            for c in LIGHTS_OFF:
                self.board.send(c)

    def _set_mode(self, mode):
        if mode == "live" and self.source == "pics":   # a still picture: one look is enough
            return
        self.mode = mode
        self.brain.set_mode(mode)
        for m, b in self.mode_buttons.items():
            (b.add_class if m == mode else b.remove_class)("on")
        self.snap_button.layout.display = "" if mode == "snap" else "none"
        if not self.colab:
            (self.live.add_class if mode == "snap" else self.live.remove_class)("snapmode")
        self._panels(force=True)

    def _load_pics(self):
        """The practice pictures: pictures/ beside the notebook (or this file); on Colab fetched from the repo."""
        if self.pics:
            return True
        for d in (self.folder / "pictures", Path(__file__).resolve().parent / "pictures"):
            if d.is_dir() and not self.colab:     # Colab: always the repo's list, below
                self.pics = sorted(d.glob("*.jpg"))
                if self.pics:
                    return True
        if self.colab:
            import urllib.request
            d = self.folder / "pictures"
            try:
                d.mkdir(exist_ok=True)
                names = urllib.request.urlopen(PICTURES + "list.txt", timeout=15).read().decode().split()
                for n in names:
                    if not (d / n).exists():
                        urllib.request.urlretrieve(PICTURES + n, d / n)
                self.pics = [d / n for n in names]   # only the repo's list (older names may lie beside them)
            except Exception as e:
                self.file_msg.value = f'<span class="err">{_ic("circle-x")} โหลดรูปไม่ได้: {html.escape(str(e))}</span>'
        return bool(self.pics)

    def _show_pic(self, i):
        self.pic_i = i % len(self.pics)
        p = self.pics[self.pic_i]
        self.pic_img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        self.pic_label.value = f"{p.stem.replace('_', ' ')}  ·  {self.pic_i + 1}/{len(self.pics)}"
        self.brain.set_mode(self.mode)       # drop the boxes of the last picture
        if self.brain.running:               # the AI looks at the new picture at once
            self.brain.snap()
            self._panels(force=True)

    def _set_source(self, src):
        if src == "pics" and not self._load_pics():
            self.file_msg.value = f'<span class="err">{_ic("circle-x")} ไม่มีรูปในโฟลเดอร์ pictures</span>'
            return
        if src == "pics" and self.source != "pics":    # the practice pictures are still: snapshot only
            self.cam_mode = self.mode
            self._set_mode("snap")
        self.source = src
        self.mode_buttons["live"].disabled = src == "pics"
        self.mode_buttons["live"].tooltip = "รูปตัวอย่างเป็นภาพนิ่ง ใช้ได้แค่ทีละภาพ" if src == "pics" else ""
        if src == "camera" and getattr(self, "cam_mode", None):
            self._set_mode(self.cam_mode)
            self.cam_mode = None
        for m, b in self.src_buttons.items():
            (b.add_class if m == src else b.remove_class)("on")
        self.picnav.layout.display = "" if src == "pics" else "none"
        if src == "pics":
            self._show_pic(self.pic_i)
        else:
            self.brain.set_mode(self.mode)
        if not self.colab:
            (self.live.add_class if src == "pics" else self.live.remove_class)("pics")
        self._panels(force=True)

    def _snap(self):
        if self.brain.busy:
            return
        if not self.brain.running:
            self._press()
            if self.source == "pics":         # Run already asked for this picture
                self._panels(force=True)
                return
        self.brain.snap()
        self._panels(force=True)

    def _set_running(self, on):
        self.stop_button.disabled = not on
        self.run_button.description = "Run ใหม่" if on else "Run"

    # ------------------------------------------------------------ the picture
    def _frame(self, img):
        """A new camera picture: to the AI, then drawn for the screen."""
        now = time.time()
        if self._last_frame:
            dt = now - self._last_frame
            self.view_fps = 1 / dt if self.view_fps is None else 0.8 * self.view_fps + 0.2 / max(dt, 1e-3)
        self._last_frame = now
        self.brain.feed(img, self.board.read)
        return self.brain.draw(img)

    def _local_loop(self):
        """On this computer: the camera thread of the screen."""
        while self.alive:
            if self.source == "pics" and self.pic_img is not None:
                shown = self._frame(self.pic_img)
                self.image.value = _jpeg(shown)
                if self.brain.snap_n != self._snap_shown and self.brain.snap_img is not None:
                    self._snap_shown = self.brain.snap_n
                    self.snap_image.value = _jpeg(self.brain.snap_img)
                self._sensors_now()
                self._panels()
                time.sleep(0.1)
                continue
            if self.cam is None:
                self._sensors_now()
                self._panels()
                time.sleep(0.3)
                continue
            try:
                img = self.cam.read()
                self.cam_msg = ""
                shown = self._frame(img)
                self.image.value = _jpeg(shown)
                if self.brain.snap_n != self._snap_shown and self.brain.snap_img is not None:
                    self._snap_shown = self.brain.snap_n
                    self.snap_image.value = _jpeg(self.brain.snap_img)
            except Exception as e:
                self.cam_msg = "กล้องหลุด — เสียบสายกลับ แล้วหน้าจอจะเปิดให้เอง"
                time.sleep(0.5)
            self._sensors_now()
            self._panels()

    def _open_camera_first(self, camera):
        """The camera picked last time with สลับกล้อง (its number is kept in CAMERA_FILE), else the usual choice."""
        if camera is None:
            try:
                saved = int((self.folder / CAMERA_FILE).read_text().strip())
                cam = sio.open_camera(saved)
                self._camera = saved
                return cam
            except Exception:
                pass
        return sio.open_camera(camera)

    def _switch_camera(self):
        """On this computer: open the next camera number (0-4, round), keep to it and remember it. A Mac does not
        tell which camera is on a cable, so this is how a USB camera is chosen over the MacBook's."""
        if self.colab or self._switching:
            return
        self._switching = True
        self.cam_msg = "กำลังสลับกล้อง…"
        self._panels(force=True)

        def work():
            try:
                old = self.cam
                cur = old.index if old is not None else -1
                self.cam = None
                if old is not None:
                    old.close()                       # a camera can be open once: let it go before trying others
                for k in range(1, 6):
                    i = (cur + k) % 5
                    try:
                        new = sio.open_camera(i)
                    except Exception:
                        continue
                    self.cam, self._camera, self.cam_msg = new, i, ""
                    try:
                        (self.folder / CAMERA_FILE).write_text(str(i))
                    except OSError:
                        pass
                    break
                else:
                    self.cam_msg = "ไม่เจอกล้อง — เสียบกล้องแล้วกดสลับกล้องอีกครั้ง"
            finally:
                self._switching = False
                self._panels(force=True)
        threading.Thread(target=work, daemon=True).start()

    def _camera_watch(self):
        """On this computer: plug and play for the camera. One that stops sending is opened again (or another
        one), and a camera plugged in on a USB cable is taken over the laptop's own (when no number was given)."""
        every = 5 if sys.platform == "win32" else 2      # asking Windows for its cameras takes a moment
        while self.alive:
            time.sleep(every)
            if self._switching:
                continue
            cam = self.cam
            if (cam is None or not cam.alive) and self._camera is None and sys.platform.startswith("linux") \
                    and not sio.list_cameras():
                continue                              # no camera plugged in: nothing to open
            try:
                if cam is not None and cam.alive:
                    if self._camera is not None or cam.external is not False:
                        continue
                    best = sio.pick_camera()
                    if not best[2] or best[0] == cam.index:
                        continue
                new = sio.open_camera(self._camera)
            except Exception:
                if cam is not None and not cam.alive:
                    self.cam_msg = "กล้องหลุด — เสียบสายกลับ แล้วหน้าจอจะเปิดให้เอง"
                continue
            if not self.alive:
                new.close()
                return
            self.cam, self.cam_msg = new, ""
            if cam is not None:
                cam.close()
            self._panels(force=True)

    def _board_watch(self):
        """On this computer: plug and play. When the board is not there (never was, or its cable came out),
        look for it every 2 seconds and open it when it comes back."""
        while self.alive:
            time.sleep(2)
            if self.board.ok or not self.alive:
                continue
            try:
                from serial.tools import list_ports as lp
                if self._port is None and not any(p.vid in sio.KNOWN_USB for p in lp.comports()):
                    continue
                b = LocalBoard(self._port)
            except Exception as e:
                busy = "busy" in str(e).lower() or "access is denied" in str(e).lower() or "เปิดพอร์ต" in str(e)
                self.board_msg = "busy" if busy else "ไม่ได้ต่อ Arduino"
                continue
            if not self.alive:
                b.close()
                return
            b.log = self.board.log
            self.board, self.board_msg = b, ""
            self.brain.sent = {}              # the board restarted: send the team's commands again
            self._panels(force=True)

    def _sensors_now(self):
        """The sensor row of the panel, read once a second."""
        if self.board.ok and not self.colab and time.time() - self._last_sensors > 1.0:
            self._last_sensors = time.time()
            self.sensor_values = {k: self.board.read(k) for k in SENSORS}

    def _colab_frame(self, b64, sens, replies, cam, port, kind=""):
        """Colab: the page's loop calls this with a picture, the sensors and the replies to the last commands."""
        from IPython.display import JSON
        if not self.alive:
            return JSON(None)
        if port == "ok" and self.port_state != "ok":
            self.brain.sent = {}              # the board (re)connected and restarted: send the commands again
        self.cam_state, self.port_state, self.cam_kind = cam, port, kind
        self.board.ok = port == "ok"
        self.board.values = {k: v for k, v in (sens or {}).items()}
        if self.board.values:
            self.sensor_values = dict(self.board.values)
        for c, r in replies or []:
            self.board.log.append((c, r))
            self.brain.unsent(c, r)
        out, msg = "", ""
        if self.source == "pics":
            cam = "ok"                        # the camera does not matter while the pictures are used
        if cam == "lost":
            msg = "กล้องหลุด — เสียบสายกลับ แล้วหน้าจอจะเปิดให้เอง"
        elif cam != "ok":
            msg = (f"เปิดกล้องไม่ได้: {cam} — ถ้ามีกล่อง \"This cell is requesting browser permissions\" กด Accept "
                   "แล้วรันเซลล์นี้ใหม่ (เปิด Colab ด้วย Chrome หรือ Edge)") if cam != "wait" else "กำลังเปิดกล้อง…"
        elif port == "perm" or "permissions policy" in port:
            msg = ("Colab ยังไม่ได้รับอนุญาตให้ใช้พอร์ต USB: ถ้ามีกล่อง \"This cell is requesting browser permissions\" "
                   "กด Accept แล้วรันเซลล์นี้ใหม่")
        elif port == "lost":
            msg = "Arduino หลุด — เสียบสายกลับ แล้วหน้าจอจะต่อให้เอง"
        elif port not in ("ok", "none", "wait"):
            msg = f"Arduino: {port}"
        pic = ""
        if self.source == "pics" and self.pic_img is not None:
            img = self.pic_img
            out = _overlay_png(img, self._frame(img))
            if self._pic_sent != self.pic_i:
                self._pic_sent = self.pic_i
                pic = base64.b64encode(_jpeg(img, 90)).decode()
        elif b64:
            try:
                img = sio._jpeg_to_rgb(base64.b64decode(b64))
                out = _overlay_png(img, self._frame(img))
            except Exception as e:
                msg = f"แสดงภาพไม่ได้: {e}"
        self._panels()
        snap = ""
        if self.brain.snap_n != self._snap_shown and self.brain.snap_img is not None:
            self._snap_shown = self.brain.snap_n
            snap = base64.b64encode(_jpeg(self.brain.snap_img, 80)).decode()
        return JSON({"ovl": out, "snap": snap, "mode": self.mode, "cmds": self.board.take(), "msg": msg,
                     "src": self.source, "pic": pic})

    # ------------------------------------------------------------ panels
    def _chips(self):
        def chip(state, text):
            cls = "on" if state == "ok" else ("wait" if state in ("wait", "none") else "off")
            return f'<span><i class="dot {cls}"></i>{text}</span>'
        if self.colab:
            kind = getattr(self, "cam_kind", "")
        else:
            kind = {True: "usb", False: "inside"}.get(getattr(self.cam, "external", None), "")
        kind, _, label = (kind or "").partition("|")
        if not self.colab and self.cam is not None:
            label = self.cam.name
        cam_ok = self.cam_state if self.colab else ("ok" if self.cam and self.cam.alive else "off")
        cam = chip(cam_ok, {"usb": "กล้อง USB", "inside": "กล้องในเครื่อง"}.get(kind, "กล้อง") if cam_ok in ("ok", "wait")
                   else ("กล้องหลุด" if (self.cam is not None or cam_ok == "lost") else "ไม่มีกล้อง"))
        if label:
            cam = cam.replace("<span>", f'<span title="{html.escape(label)}">', 1)
        if self.colab:
            ard = chip(self.port_state, {"none": "Arduino: กดเชื่อมต่อ", "lost": "Arduino หลุด"}.get(self.port_state, "Arduino"))
        else:
            ard = chip("ok" if self.board.ok else "off", f"Arduino {html.escape(self.board.name)}" if self.board.ok
                       else ("Arduino: พอร์ตถูกโปรแกรมอื่นใช้อยู่ (ปิด Serial Monitor / notebook อื่น)" if self.board_msg == "busy"
                             else "Arduino หลุด" if isinstance(self.board, LocalBoard) else "ไม่ได้ต่อ Arduino"))
        ai = chip("ok" if self.device != "CPU" else "wait", "AI: GPU" if self.device != "CPU" else "AI: CPU")
        ai = ai.replace("<span>", f'<span title="{html.escape(self.device)}">', 1)
        return f'<div class="chips">{cam}{ard}{ai}</div>'

    def _panels(self, force=False):
        """Output panel, status bar, chips and sensors; at most a few times a second."""
        now = time.time()
        if not force and now - self._last_panel < 0.4:
            return
        self._last_panel = now
        b = self.brain
        problems = list(self.problems) + [f"{k}  {v}" for k, v in list(b.errors.items())]
        err = "".join(f'<div class="errline">{_ic("circle-x")} {html.escape(p)}</div>' for p in problems)
        if self.cam_msg and not self.colab:
            err += f'<div class="noteline">{_ic("triangle-alert")} {html.escape(self.cam_msg)}</div>'
        if b.running:
            rows = "".join(f'<div><span class="dot" style="background:rgb{PALETTE[i % len(PALETTE)]}"></span>'
                           f'<span>{html.escape(str(d.get("label", "")))}</span><b>{float(d.get("score", 0)):.2f}</b>'
                           f'<span class="muted">{list(map(int, d["box"]))}</span></div>'
                           for i, d in enumerate(b.found[:8]))
            found = rows or '<span class="muted">ยังไม่เจอ</span>'
            found_t = f"AI เจอ (เก็บ {len(b.found)} จาก {b.n_dets} กรอบ)"
        else:
            found, found_t = '<span class="muted">กด Run เพื่อเริ่ม</span>', "AI เจอ"
        log = "\n".join(f"{c}  →  {r}" for c, r in list(self.board.log)[-6:]) or "—"
        printed = list(self.printed.lines)
        pr = ('<div class="ptitle" style="padding-top:6px">print</div><div class="printed">'
              + html.escape("\n".join(printed[-12:])) + "</div>") if printed else ""
        value = (f'{err}<div class="out2"><div><div class="ptitle">{found_t}</div><div class="found">{found}</div></div>'
                 f'<div><div class="ptitle">คำสั่งที่ส่งไป Arduino ล่าสุด</div><div class="cmdlog">{html.escape(log)}</div></div></div>{pr}')
        if value != self.output.value:
            self.output.value = value

        busy = b.busy
        if busy:
            state = _ic("loader-circle", "spin") + " AI กำลังดูภาพ…"
        elif b.running and self.mode == "snap":
            state = _ic("camera") + " พร้อม · กด ถ่าย" + (" หรือเปลี่ยนรูป" if self.source == "pics" else "")
        elif b.running:
            state = _ic("loader-circle", "spin") + " กำลังทำงาน"
        else:
            state = _ic("square") + " หยุดอยู่"
        for btn in (self.run_button, self.snap_button):
            if btn.disabled != busy:
                btn.disabled = busy
                (btn.add_class if busy else btn.remove_class)("busy")
        fps = "" if self.colab else (f"ภาพ {self.view_fps:.1f}/วินาที" if self.view_fps else "ภาพ –")
        ai = f"AI {b.ai_ms:.0f} ms/ภาพ" if (b.running and b.ai_ms) else ""
        bad = bool(problems)
        status = (f'<div class="statusbar{" bad" if bad else ""}"><span>{state}</span>'
                  + (f'<span>{_ic("circle-x")} {len(problems)} ปัญหา</span>' if bad else "")
                  + (f'<span>{fps}</span>' if fps else "") + (f'<span>{ai}</span>' if ai else "")
                  + f'<span class="r">{b.loops} รอบ</span></div>')
        if status != self.statusbar.value:
            self.statusbar.value = status
        chips = self._chips()
        if chips != self.chips.value:
            self.chips.value = chips
        sv = self.sensor_values
        sens = "".join(f'<div title="{SENSOR_TH[k]}">{k} {SENSOR_TH[k]}<b>{"–" if sv.get(k) is None else sv[k]}</b></div>' for k in SENSORS)
        sens = f'<div class="sens">{sens}</div>'
        if sens != self.sens.value:
            self.sens.value = sens

    # ------------------------------------------------------------ screen
    def show(self):
        run = _button("Run", primary=True)
        run.add_class("run-btn")
        run.tooltip = "Ctrl+Enter"
        run.on_click(lambda _: self._press())
        stop = _button("Stop", icon="ic-stop")
        stop.disabled = True
        stop.on_click(lambda _: self._stop())
        self.run_button, self.stop_button = run, stop
        self.team_box = W.Text(value=self.team, placeholder="ชื่อทีม", layout=W.Layout(width="160px"))
        save, load, self.file_msg = self._file_tools()
        title = W.HBox([_html(HEADER), W.HBox(layout=W.Layout(flex="1")), self.team_box, save, load, stop, run],
                       layout=W.Layout(align_items="center", grid_gap="8px"))
        title.add_class("titlebar")

        self.prompt_area = self._code(self.prompts_text)
        self.script_area = self._code(self.script, "python")
        guide = _html(GUIDE)
        guide.layout = W.Layout(width="100%", height=f"{EDITOR_H}px")
        files = {"วิธีใช้": guide, "prompts.txt": self.prompt_area, "script.py": self.script_area}
        tab_buttons = {}

        def open_file(name):
            for n, b in tab_buttons.items():
                files[n].layout.display = "flex" if n == name else "none"
                (b.add_class if n == name else b.remove_class)("on")

        for name in files:
            b = W.Button(description=name, layout=W.Layout(width="auto"))
            b.on_click(lambda _, n=name: open_file(n))
            tab_buttons[name] = b
        reset = _button("โค้ดตั้งต้น", icon="ic-reset")
        reset.tooltip = "ใส่ script.py ตั้งต้นกลับ"
        yes, no = _button("ใส่โค้ดตั้งต้น", primary=True), _button("ยกเลิก")
        ask = W.VBox([_html('<div class="ask-t">ใส่ script.py ตั้งต้นกลับ?</div>'
                            '<div class="ask-d">โค้ดที่แก้ไว้ใน script.py จะหายไป (prompts.txt ไม่เปลี่ยน)<br>'
                            'ถ้าอยากเก็บไว้ กด <b>บันทึก</b> ก่อน</div>'),
                      W.HBox([no, yes], layout=W.Layout(justify_content="flex-end", grid_gap="8px"))],
                     layout=W.Layout(display="none"))
        ask.add_class("ask")

        def ask_reset(_):
            open_file("script.py")
            ask.layout.display = "flex"

        def do_reset(_):
            ask.layout.display = "none"
            self.script_area.value = SCRIPT_TEMPLATE
            self._press()

        reset.on_click(ask_reset)
        yes.on_click(do_reset)
        no.on_click(lambda _: setattr(ask.layout, "display", "none"))
        tool = W.HBox([reset])
        tool.add_class("tool")
        bar = W.HBox(list(tab_buttons.values()) + [W.HBox(layout=W.Layout(flex="1")), tool])
        bar.add_class("tabs")
        editor = W.VBox([bar, guide, self.prompt_area, self.script_area, ask],
                        layout=W.Layout(flex="1 1 0", height=f"{EDITOR_H + 35}px"))
        editor.add_class("pane")
        open_file("prompts.txt" if self.first_run_done else "วิธีใช้")

        # right: the picture and the board
        self.chips = _html(self._chips())
        self.mode_buttons = {"live": _button("ต่อเนื่อง"), "snap": _button("ทีละภาพ")}
        for m, b in self.mode_buttons.items():
            b.on_click(lambda _, m=m: self._set_mode(m))
        self.mode_buttons["live"].add_class("on")
        seg = W.HBox(list(self.mode_buttons.values()))
        seg.add_class("seg")
        self.snap_button = _button("ถ่าย", primary=True, icon="ic-snap")
        self.snap_button.on_click(lambda _: self._snap())
        self.snap_button.layout.display = "none"
        self.src_buttons = {"camera": _button("", icon="ic-cam"), "pics": _button("", icon="ic-pic")}
        self.src_buttons["camera"].tooltip = "ภาพจากกล้อง"
        self.src_buttons["pics"].tooltip = "รูปตัวอย่าง (ไม่ต้องมีกล้อง)"
        for m, b in self.src_buttons.items():
            b.on_click(lambda _, m=m: self._set_source(m))
        self.src_buttons["camera"].add_class("on")
        srcseg = W.HBox(list(self.src_buttons.values()))
        srcseg.add_class("seg")
        srcseg.add_class("src")
        prev, nxt = _button("", icon="ic-prev"), _button("", icon="ic-next")
        prev.on_click(lambda _: self._show_pic(self.pic_i - 1))
        nxt.on_click(lambda _: self._show_pic(self.pic_i + 1))
        self.pic_label = _html("")
        self.picnav = W.HBox([prev, self.pic_label, nxt], layout=W.Layout(display="none"))
        self.picnav.add_class("picnav")
        camswitch = _button("สลับกล้อง")
        camswitch.on_click(lambda _: self._switch_camera())
        camswitch.layout.display = "none" if self.colab else ""   # Colab has its own on the live picture
        vbar = W.HBox([self.chips, W.HBox(layout=W.Layout(flex="1")), camswitch, srcseg, seg, self.snap_button],
                      layout=W.Layout(grid_gap="6px"))
        vbar.add_class("viewbar")
        if self.colab:
            live = _html(f'<div class="live" data-id="{self.id}"><div class="half"><div class="vb"><video></video><img class="pic" alt=""><img class="ovl" alt=""></div></div>'
                         f'<img class="snap" alt="" src="data:image/jpeg;base64,{_BLACK}"><div class="tags"><span><b>สด</b></span><span><b>ภาพที่ถ่าย</b></span></div><div class="live-msg">กำลังเปิดกล้อง…</div>'
                         f'<button class="live-port" style="display:none">เชื่อมต่อ Arduino</button>'
                         f'<button class="live-cam" style="display:none">สลับกล้อง</button></div>')
            live.layout = W.Layout(height=f"{LIVE_H}px", flex="none")
            live = W.Box([live, self.picnav])
            live.add_class("livebox")
        else:
            self.image = W.Image(format="jpeg", layout=W.Layout(max_height=f"{LIVE_H}px", max_width="100%"))
            self.snap_image = W.Image(value=base64.b64decode(_BLACK), format="jpeg")
            self.snap_image.add_class("snap")
            tags = _html('<div class="tags"><span><b>สด</b></span><span><b>ภาพที่ถ่าย</b></span></div>')
            tags.add_class("tagbox")
            live = W.Box([self.image, self.snap_image, tags, self.picnav], layout=W.Layout(height=f"{LIVE_H}px", justify_content="center",
                                                        align_items="center"))
            live.add_class("live")
            self.live = live
        board = self._board_panel()
        side = W.VBox([vbar, live, board], layout=W.Layout(flex="1 1 0", height=f"{EDITOR_H + 35}px"))
        side.add_class("pane")
        side.add_class("side")
        main = W.HBox([editor, side])

        self.output = _html()
        out = W.VBox([self.file_msg, self.output])
        out.add_class("panel")
        self.statusbar = _html('<div class="statusbar">พร้อม</div>')

        self.setup_view.layout.display = "none"
        root = W.VBox([_html(STYLE), title, main, out, self.statusbar, self.js_out])
        root.add_class("siitec")
        display(root)
        display(HTML(EDITOR_JS))
        if self.colab:
            from google.colab import output
            output.register_callback("siitec.frame." + self.id, self._colab_frame)
            display(HTML(COLAB_JS % {"id": self.id, "keys": json.dumps(SENSORS)}))
        else:
            if self.cam is None and self._load_pics():
                self._set_source("pics")      # no camera: practise on the pictures
            threading.Thread(target=self._local_loop, daemon=True).start()
        self._panels(force=True)

    def _board_panel(self):
        led = {}

        def toggle(w):
            on = "lit" not in w._dom_classes
            (w.add_class if on else w.remove_class)("lit")
            self.board.send(f"LED {w.description[-1]} {1 if on else 0}")

        for c, text in (("R", "ไฟแดง R"), ("B", "ไฟน้ำเงิน B")):
            b = _button(text)
            b.on_click(toggle)
            led[c] = b
        buzz = _button("BUZZ", icon="ic-bell")
        buzz.on_click(lambda _: self.board.send("BUZZ 200"))
        servo = W.IntSlider(value=90, min=0, max=180, step=5, continuous_update=False, readout=True,
                            layout=W.Layout(flex="1 1 auto", min_width="0"))
        servo.observe(lambda ch: self.board.send(f"SERVO {ch['new']}"), "value")
        cmd = W.Text(placeholder="พิมพ์คำสั่ง เช่น RGB 0 80 0", layout=W.Layout(flex="1 1 auto", min_width="0"))
        go = _button("ส่ง", icon="ic-send")

        def send_cmd(_=None):
            c = cmd.value.strip()
            if c:
                self.board.send(c)
                cmd.value = ""
                self._panels(force=True)
        go.on_click(send_cmd)
        self.sens = _html()
        row1 = W.HBox([_html('<span class="lab">ทดสอบบอร์ด</span>'), led["R"], led["B"], buzz])
        row2 = W.HBox([_html('<span class="lab">SERVO</span>'), servo])
        row3 = W.HBox([_html('<span class="lab">คำสั่ง</span>'), cmd, go])
        for r in (row1, row2, row3):
            r.add_class("row")
        box = W.VBox([row1, row2, row3, self.sens])
        box.add_class("board")
        return box

    @staticmethod
    def _code(text, lang="text"):
        area = W.Textarea(value=text, layout=W.Layout(width="100%", height=f"{EDITOR_H}px"))
        area.add_class("siitec-code")
        area.add_class(f"lang-{lang}")
        return area

    def _file_tools(self):
        save = _button("บันทึก", icon="ic-save")
        save.tooltip = "ดาวน์โหลดไฟล์คำค้น + script ของทีม"
        load = W.FileUpload(accept=".json", multiple=False, description="เปิด", icon="",
                            layout=W.Layout(width="auto"))
        load.add_class("ic-open")
        msg = _html()

        def do_save(_):
            team = self.team_box.value.strip()
            if not team:
                msg.value = '<span class="err">ใส่ชื่อทีมก่อน</span>'
                return
            data = {"round": 2, "team": team, "prompts_text": self.prompt_area.value, "script": self.script_area.value,
                    "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
            safe = "".join(ch if ch.isalnum() or unicodedata.category(ch).startswith("M") else "_"
                           for ch in team)[:40] or "team"
            path = self.folder / f"siitec_round2_{safe}.json"
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
            self._autosave()
            msg.value = f'<span class="ok">{_ic("check")} {path.name}</span>'
            try:
                from google.colab import files
                files.download(str(path))
            except Exception:
                msg.value += f' <span class="muted">(อยู่ในโฟลเดอร์เดียวกับ notebook)</span>'

        def do_load(change):
            got = change["new"]
            item = got[0] if isinstance(got, (list, tuple)) else next(iter(got.values()), None)
            if not item:
                return
            try:
                load.value = ()
            except Exception:
                pass
            try:
                data = json.loads(bytes(item["content"]).decode("utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get("script", ""), str) \
                        or not isinstance(data.get("prompts_text", ""), str):
                    raise ValueError
            except Exception:
                msg.value = f'<span class="err">{_ic("circle-x")} ไฟล์นี้ไม่ใช่ไฟล์ที่ปุ่ม “บันทึก” ทำไว้</span>'
                return
            if data.get("prompts_text"):
                self.prompt_area.value = data["prompts_text"]
            if data.get("script"):
                self.script_area.value = data["script"]
            self.team_box.value = data.get("team", self.team_box.value)
            msg.value = f'<span class="ok">{_ic("check")} เปิดไฟล์แล้ว</span>'
            self._press()

        save.on_click(do_save)
        load.observe(do_load, "value")
        return save, load, msg

    def close(self):
        """Stop the loops and let go of the camera and the port (a new screen needs them)."""
        self.alive = False
        self.brain.close()
        time.sleep(0.2)
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
        self.board.close()


def start(**kw):
    """The notebook's one cell: app = siitec_app.start()"""
    app = App(**kw)
    app.show()
    return app
