"""SIITec Hackathon 2569, round 2: camera + Arduino from a notebook, the same code on Colab and on your own computer.

    from siitec_io import open_camera, open_arduino, Screen

    cam = open_camera()            # webcam -> picture as numpy RGB (height x width x 3)
    ard = open_arduino()           # Arduino over USB (finds the port by itself)
    screen = Screen()              # shows pictures in the notebook, one after another

    img = cam.read()
    print(ard.send("LED R 1"))     # one command, one reply line, e.g. "OK LED R 1"
    screen.show(img)

On Colab the browser does the camera and the USB port (Chrome or Edge; the first time Colab asks
for permission: press Accept and run the cell again). On your own computer it uses OpenCV and pyserial.
"""
import base64
import io
import os
import sys
import threading
import time

import numpy as np

try:
    from google.colab import output as _colab_output  # noqa: F401
    ON_COLAB = True
except ImportError:
    ON_COLAB = False

BAUD = 9600
REPLY_TIMEOUT = 2.0  # seconds to wait for the Arduino's reply line


def _jpeg_to_rgb(data):
    from PIL import Image
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


# ------------------------------------------------------------------ on your own computer

class _LocalCamera:
    """Reads the newest picture: a thread keeps grabbing, so a slow loop never sees an old frame."""

    def __init__(self, index, width, height):
        import cv2
        self._cv2 = cv2
        if index is None:                     # the camera on a cable first, the laptop's own if there is none
            index, self.name, self.external = pick_camera()
        else:
            self.name, self.external = f"camera {index}", None
        self.index = index
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, api)
        if not self._cap.isOpened():
            raise RuntimeError(f"เปิดกล้องหมายเลข {index} ไม่ได้ ลองปิดโปรแกรมอื่นที่ใช้กล้องอยู่ (Zoom, Teams, Camera) "
                               f"หรือลอง open_camera({index + 1})")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._frame, self._new, self._t = None, threading.Event(), time.time()
        self._run = True
        self._thread = threading.Thread(target=self._grab, daemon=True)
        self._thread.start()
        if not self._new.wait(5):
            self.close()
            raise RuntimeError("กล้องเปิดได้แต่ไม่ส่งภาพมา ลองถอดสาย USB แล้วเสียบใหม่")

    def _grab(self):
        while self._run:
            ok, f = self._cap.read()
            if ok:
                self._frame, self._t = f, time.time()
                self._new.set()
            else:
                time.sleep(0.01)

    def read(self, width=None):
        self._new.clear()
        if not self._new.wait(1) and not self.alive:   # the next frame, not one already shown
            raise RuntimeError("กล้องไม่ส่งภาพมา (สายหลุด?)")
        f = self._cv2.cvtColor(self._frame, self._cv2.COLOR_BGR2RGB)
        if width and width != f.shape[1]:
            f = self._cv2.resize(f, (width, round(f.shape[0] * width / f.shape[1])), interpolation=self._cv2.INTER_AREA)
        return f

    @property
    def alive(self):
        """False when no picture came for 2 seconds (the cable came out)."""
        return self._run and time.time() - self._t < 2

    def close(self):
        self._run = False
        self._thread.join(1)
        self._cap.release()


_INSIDE = ("integrated", "built-in", "builtin", "facetime", "internal", " ir ", "infrared", "hello")


def list_cameras():
    """[(index, name, on_a_cable)] of the cameras on this computer. on_a_cable is True for a camera plugged
    into a USB port, False for the laptop's own, None when this computer cannot tell."""
    cams = []
    if sys.platform.startswith("linux"):
        import glob
        for d in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda d: int(d.rsplit("video", 1)[1])):
            try:
                if open(d + "/index").read().strip() != "0":    # the other nodes of a camera (metadata)
                    continue
                name = open(d + "/name").read().strip()
                usb = os.path.dirname(os.path.realpath(d + "/device"))
                rem = open(usb + "/removable").read().strip() if os.path.exists(usb + "/removable") else "unknown"
            except OSError:
                continue
            inside = rem == "fixed" or any(w in f" {name.lower()} " for w in _INSIDE)
            cams.append((int(d.rsplit("video", 1)[1]), name, not inside))
    elif sys.platform == "win32":
        import subprocess
        # a device that is part of the PC itself has the "local machine" container id
        ps = ("Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue | ForEach-Object {"
              " $c=(Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_ContainerId).Data;"
              " $_.FriendlyName + '|' + $c }")
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                                 timeout=10, creationflags=0x08000000).stdout
        except Exception:
            out = ""
        for line in out.splitlines():
            if "|" not in line:
                continue
            name, cid = line.rsplit("|", 1)
            if any(w in f" {name.lower()} " for w in (" ir ", "infrared", "hello")):
                continue
            inside = "ffffffffffff" in cid.lower() or any(w in f" {name.lower()} " for w in _INSIDE)
            cams.append((len(cams), name.strip(), not inside))
    return cams


def pick_camera():
    """(index, name, on_a_cable): a camera on a USB cable if there is one, else the first camera."""
    cams = list_cameras()
    if sys.platform == "win32" and any(c[2] for c in cams) and len(cams) > 1:
        # Windows numbers its cameras in its own order: the laptop's own is nearly always 0, a camera
        # plugged in later comes after it, so take the last one
        i = len(cams) - 1
        return i, next(c[1] for c in cams if c[2]), True
    for c in cams:
        if c[2]:
            return c
    return cams[0] if cams else (0, "camera 0", None)


KNOWN_USB = {0x2341: "Arduino", 0x2A03: "Arduino", 0x1A86: "CH340", 0x0403: "FTDI", 0x10C4: "CP210x"}


def list_ports():
    """[(port, description)] of the serial ports on this computer, likely Arduinos first."""
    from serial.tools import list_ports as lp
    ports = sorted((p for p in lp.comports() if p.vid is not None), key=lambda p: p.vid not in KNOWN_USB)
    return [(p.device, p.description) for p in ports]


class _LocalArduino:
    def __init__(self, port, baud):
        import serial
        if port is None:
            from serial.tools import list_ports as lp
            found = [p for p in lp.comports() if p.vid in KNOWN_USB]
            if not found:
                others = [p.device for p in lp.comports()]
                raise RuntimeError("ไม่เจอ Arduino ตรวจสาย USB (ต้องเป็นสายที่ส่งข้อมูลได้ ไม่ใช่สายชาร์จอย่างเดียว)"
                                   + (f"  พอร์ตที่มีตอนนี้: {others} ลองใส่เองเช่น open_arduino('{others[0]}')" if others
                                      else "  ถ้าเป็นบอร์ดชิป CH340 บน Windows อาจต้องลงไดรเวอร์ CH340 ก่อน"))
            port = found[0].device
        self.port = port
        try:
            self._s = serial.Serial(port, baud, timeout=REPLY_TIMEOUT)
        except serial.SerialException as e:
            raise RuntimeError(f"เปิดพอร์ต {port} ไม่ได้ ปิดโปรแกรมอื่นที่ใช้พอร์ตนี้ (Arduino IDE Serial Monitor, "
                               f"notebook อื่น) หรือ ard.close() ตัวเก่าก่อน: {e}") from None
        self.boot = self._read_line(3.0)      # an Uno restarts when the port opens, then says READY

    def _read_line(self, timeout):
        self._s.timeout = timeout
        return self._s.readline().decode(errors="replace").strip()

    def send(self, cmd):
        self._s.write((cmd.strip() + "\n").encode())
        reply = self._read_line(REPLY_TIMEOUT)
        return reply if reply else "TIMEOUT"

    def close(self):
        self._s.close()


# ------------------------------------------------------------------ on Colab (the browser does the work)
#
# Each cell's output on Colab is its own little web page. The camera and the USB port are opened in the page
# of the cell that uses them, and closed when that cell ends, so the next cell can open them again (a port
# can be open in one page only). An Uno restarts each time its port opens; send() waits for that.

_JS = r"""
(() => {
  if (window.__siitec) return 'ready';
  const S = window.__siitec = { lines: [], waiters: [], buf: '' };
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
  S.camera = async (w, h) => {
    if (S.video) return 'OK';
    let stream = await navigator.mediaDevices.getUserMedia({ video: { width: w, height: h } });
    try {
      const b = await bestCam(), id = stream.getVideoTracks()[0].getSettings().deviceId;
      if (b && b.id !== id) {
        stream.getTracks().forEach(t => t.stop());
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: w, height: h, deviceId: { exact: b.id } } });
      }
    } catch (e) {}
    const v = S.video = document.createElement('video');
    v.muted = true; v.playsInline = true; v.srcObject = stream;
    v.style.cssText = 'position:absolute;width:1px;height:1px;opacity:0';
    document.body.appendChild(v); await v.play();
    S.canvas = document.createElement('canvas');
    return 'OK';
  };
  S.grab = (w, q) => {
    const v = S.video, c = S.canvas;
    c.width = w || v.videoWidth; c.height = Math.round(c.width * v.videoHeight / v.videoWidth);
    c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', q).split(',')[1];
  };
  const pump = async () => {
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
  };
  S.line = (ms) => new Promise(res => {
    if (S.lines.length) return res(S.lines.shift());
    const t = setTimeout(() => { S.waiters = S.waiters.filter(x => x !== f); res('TIMEOUT'); }, ms);
    const f = l => { clearTimeout(t); res(l); };
    S.waiters.push(f);
  });
  S.open = async (port, baud) => {
    await port.open({ baudRate: baud });
    S.port = port; S.writer = port.writable.getWriter(); S.reader = port.readable.getReader();
    pump();
    return 'OK';
  };
  S.serial = async (baud) => {
    if (S.port) return 'OK';
    let ports = [];
    try { ports = await navigator.serial.getPorts(); } catch (e) {}
    if (ports.length) return await S.open(ports[0], baud);
    // first time on this computer: the port chooser needs a click, so show a button
    const b = document.createElement('button');
    b.textContent = 'เลือกพอร์ต Arduino'; b.style.cssText = 'font-size:16px;padding:6px 14px;margin:4px 0';
    document.body.appendChild(b);
    try { await navigator.serial.requestPort({ filters: [] }).catch(() => null); } catch (e) {}  // asks Colab for permission
    return await new Promise(res => b.onclick = async () => {
      try { const p = await navigator.serial.requestPort(); b.remove(); res(await S.open(p, baud)); }
      catch (e) { res('ERR ' + e.message); }
    });
  };
  S.send = async (cmd, ms) => {
    S.lines = [];
    await S.writer.write(new TextEncoder().encode(cmd + '\n'));
    return await S.line(ms);
  };
  S.close = async () => {
    if (S.video) { S.video.srcObject.getTracks().forEach(t => t.stop()); S.video.remove(); S.video = null; }
    if (S.port) {
      try { await S.reader.cancel(); S.reader.releaseLock(); S.writer.releaseLock(); await S.port.close(); } catch (e) {}
      S.port = null;
    }
    return 'closed';
  };
  return 'new';
})()
"""

_ACCEPT = ("Colab ยังไม่ได้รับอนุญาตให้ใช้{what}: ถ้ามีกล่อง \"This cell is requesting browser permissions\" ขึ้นมา "
           "ให้กด Accept แล้วรันเซลล์นี้ใหม่  (ต้องเปิด Colab ด้วย Chrome หรือ Edge)")


class _ColabPage:
    """Opens the camera/port in the current cell's page when needed; closes them when the cell ends."""
    camera = None
    arduino = None
    _hooked = False

    @classmethod
    def ensure(cls):
        from google.colab import output
        if output.eval_js(_JS) == "new":
            if cls.camera:
                cls.camera._opened = False
            if cls.arduino:
                cls.arduino._opened = False
        if not cls._hooked:
            from IPython import get_ipython
            get_ipython().events.register("post_run_cell", cls._cell_done)
            cls._hooked = True
        return output

    @classmethod
    def _cell_done(cls, *_):
        if (cls.camera and cls.camera._opened) or (cls.arduino and cls.arduino._opened):
            from google.colab import output
            try:
                output.eval_js("window.__siitec ? window.__siitec.close() : 'none'", timeout_sec=5)
            except Exception:
                pass
            for d in (cls.camera, cls.arduino):
                if d:
                    d._opened = False


class _ColabCamera:
    def __init__(self, index, width, height):
        self.size, self._opened = (width, height), False
        _ColabPage.camera = self
        self._open()

    def _open(self):
        if self._opened:          # same cell, page already set up: one round trip per call, not two
            from google.colab import output
            return output
        output = _ColabPage.ensure()
        if not self._opened:
            try:
                output.eval_js(f"window.__siitec.camera({self.size[0]}, {self.size[1]})", timeout_sec=30)
            except Exception as e:
                raise RuntimeError(_ACCEPT.format(what="กล้อง") + f"\n({e})") from None
            self._opened = True
        return output

    def read(self, width=None, quality=0.8):
        output = self._open()
        data = output.eval_js(f"window.__siitec.grab({int(width or 0)}, {quality})")
        return _jpeg_to_rgb(base64.b64decode(data))

    def close(self):
        if self._opened:
            from google.colab import output
            output.eval_js("(async () => { const S = window.__siitec; if (S && S.video) { "
                           "S.video.srcObject.getTracks().forEach(t => t.stop()); S.video.remove(); S.video = null; } "
                           "return 1; })()")
            self._opened = False


class _ColabArduino:
    port = "browser"

    def __init__(self, port, baud):
        self.baud, self._opened, self.boot = baud, False, ""
        _ColabPage.arduino = self
        self._open()

    def _open(self):
        if self._opened:
            from google.colab import output
            return output
        output = _ColabPage.ensure()
        if not self._opened:
            try:
                r = output.eval_js(f"window.__siitec.serial({self.baud})", timeout_sec=300)
            except Exception as e:
                raise RuntimeError(_ACCEPT.format(what="พอร์ต USB (Serial)") + f"\n({e})") from None
            if r != "OK":
                if "permissions policy" in r or "SecurityError" in r:
                    raise RuntimeError(_ACCEPT.format(what="พอร์ต USB (Serial)") + f"\n({r})")
                raise RuntimeError(f"เปิดพอร์ต Arduino ไม่ได้: {r}  ถ้าพอร์ตเปิดค้างอยู่ในเซลล์อื่น "
                                   "ให้กด Runtime > Restart session แล้วรันใหม่")
            self._opened = True
            self.boot = output.eval_js("window.__siitec.line(3000)")   # an Uno restarts when the port opens
        return output

    def send(self, cmd):
        output = self._open()
        return output.eval_js(f"window.__siitec.send({cmd.strip()!r}, {int(REPLY_TIMEOUT * 1000)})")

    def close(self):
        if self._opened:
            from google.colab import output
            output.eval_js("window.__siitec.close()")
            self._opened = False


# ------------------------------------------------------------------ what you use

def open_camera(index=None, width=640, height=480):
    """Open the webcam: a camera on a USB cable first, the laptop's own if there is none (or give its number,
    open_camera(1)). cam.read() -> numpy RGB picture; cam.read(320) makes it 320 pixels wide (faster)."""
    return (_ColabCamera if ON_COLAB else _LocalCamera)(index, width, height)


def open_arduino(port=None, baud=BAUD):
    """Open the Arduino. port=None finds it (on your computer you may give it, e.g. 'COM3' or '/dev/ttyACM0').
    ard.send("PING") -> "PONG": sends one command line and returns the reply line ("TIMEOUT" if none came)."""
    return (_ColabArduino if ON_COLAB else _LocalArduino)(port, baud)


class Screen:
    """Shows pictures in the notebook output, each new one replacing the last: screen.show(img, "text")."""

    def __init__(self, width=480):
        from IPython.display import display, HTML
        self.width = width
        self._h = display(HTML(""), display_id=True)

    def show(self, img, text=""):
        from PIL import Image
        from IPython.display import HTML
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode()
        cap = f'<div style="font:14px monospace">{text}</div>' if text else ""
        self._h.update(HTML(f'<img src="data:image/jpeg;base64,{b64}" style="width:{self.width}px">{cap}'))


OWL_MODEL = "google/owlv2-base-patch16-ensemble"


class Owl:
    """OWLv2: type what to look for, get boxes.  owl = load_owl();  owl.detect(img, ["a human face", "a hand"])"""

    def __init__(self, model=OWL_MODEL, device=None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:                                  # already on this computer: no internet needed (event Wi-Fi)
            self.proc = Owlv2Processor.from_pretrained(model, local_files_only=True)
            self.model = Owlv2ForObjectDetection.from_pretrained(model, local_files_only=True)
        except OSError:
            self.proc = Owlv2Processor.from_pretrained(model)
            self.model = Owlv2ForObjectDetection.from_pretrained(model)
        self.model = self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self._text_key, self._text = None, None

    def detect(self, img, queries, threshold=0.2):
        """img: numpy RGB; queries: list of words -> [{"label", "score", "box": [x1, y1, x2, y2]}], best first."""
        import torchvision
        torch = self.torch
        queries = list(queries)
        h, w = img.shape[:2]
        if self._text_key != queries:         # the words change rarely: encode them once
            t = self.proc(text=[queries], return_tensors="pt")
            self._text = {k: v.to(self.device) for k, v in t.items()}
            self._text_key = queries
        px = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.device)
        if self.device == "cuda":
            px = px.half()
        with torch.no_grad():
            out = self.model(pixel_values=px, **self._text)
        scores, label = out.logits[0].float().sigmoid().max(-1)
        keep = scores > threshold
        if not keep.any():
            return []
        s = max(h, w)                          # OWLv2 pads the picture to a square
        cx, cy, bw, bh = (out.pred_boxes[0][keep].float() * s).unbind(-1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        sc, lb = scores[keep], label[keep]
        idx = torchvision.ops.batched_nms(boxes, sc, lb, 0.3)
        return [{"label": queries[int(lb[i])], "score": round(float(sc[i]), 3),
                 "box": [round(float(v)) for v in boxes[i]]} for i in idx]


    def find(self, img, classes, negatives=(), threshold=0.05, per_class=20):
        """The round-1 way: classes = {label: [word, ...]}, negatives = ["not this" words].
        Each label is scored on its own (its best word per spot); a spot where a "not this" word scores
        higher is dropped. -> [{"label", "score", "box"}], best first."""
        import torchvision
        torch = self.torch
        words = list(dict.fromkeys([w for ws in classes.values() for w in ws] + list(negatives)))
        if not words:
            return []
        h, w = img.shape[:2]
        if self._text_key != words:
            t = self.proc(text=[words], return_tensors="pt")
            self._text = {k: v.to(self.device) for k, v in t.items()}
            self._text_key = words
        px = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.device)
        if self.device == "cuda":
            px = px.half()
        with torch.no_grad():
            out = self.model(pixel_values=px, **self._text)
        sig = out.logits[0].float().sigmoid()                     # spots x words
        col = {wd: i for i, wd in enumerate(words)}
        neg = sig[:, [col[n] for n in negatives]].max(-1).values if negatives else None
        s = max(h, w)                                              # OWLv2 pads the picture to a square
        cx, cy, bw, bh = (out.pred_boxes[0].float() * s).unbind(-1)
        allb = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)
        allb[:, 0::2] = allb[:, 0::2].clamp(0, w)
        allb[:, 1::2] = allb[:, 1::2].clamp(0, h)
        found = []
        for label, ws in classes.items():
            if not ws:
                continue
            sc = sig[:, [col[x] for x in ws]].max(-1).values
            if neg is not None:
                sc = torch.where(neg > sc, torch.zeros_like(sc), sc)
            keep = sc > threshold
            if not keep.any():
                continue
            b, v = allb[keep], sc[keep]
            for i in torchvision.ops.nms(b, v, 0.3)[:per_class]:
                found.append({"label": label, "score": round(float(v[i]), 3), "box": [round(float(x)) for x in b[i]]})
        return sorted(found, key=lambda d: -d["score"])


def load_owl(device=None):
    """Load OWLv2 (the first time it downloads about 600 MB). On a computer without an NVIDIA card it runs on the CPU:
    seconds per picture, so detect on a smaller picture (cam.read(320)) or not on every loop."""
    return Owl(device=device)


def draw(img, detections, color=(255, 60, 60)):
    """A copy of img with the boxes and labels drawn on it."""
    import cv2
    out = img.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f'{d["label"]} {d["score"]:.2f}', (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color, 1, cv2.LINE_AA)
    return out


def where():
    return "Colab" if ON_COLAB else f"เครื่องตัวเอง ({sys.platform}, Python {sys.version.split()[0]})"


if __name__ == "__main__":       # python siitec_io.py : a quick check from a terminal
    print(where())
    print("พอร์ต:", list_ports() or "ไม่มี")
    a = open_arduino(sys.argv[1] if len(sys.argv) > 1 else None)
    print(a.port, "boot:", a.boot, "| PING ->", a.send("PING"))
    c = open_camera()
    t = time.time()
    for _ in range(20):
        im = c.read()
    print("กล้อง", im.shape, f"{(time.time() - t) / 20 * 1000:.0f} ms/ภาพ")
    c.close(); a.close()
    os._exit(0)
