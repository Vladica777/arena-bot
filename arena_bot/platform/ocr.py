"""OCR backends behind one interface: ``read(rgb) -> list[TextBox]`` (pixel rects, top-left origin).

=========  ===================================================================================
OS         engines, in the order they are tried
=========  ===================================================================================
macOS      Apple Vision (:class:`arena_bot.restart_vision.MacTextReader`), unchanged
Windows    ``Windows.Media.Ocr`` through the ``winrt`` packages (built into Windows 10/11),
           then Tesseract (``pytesseract`` + an installed ``tesseract``), then RapidOCR
Linux      Tesseract, then RapidOCR (``rapidocr_onnxruntime`` / ``rapidocr``, if installed)
=========  ===================================================================================

All engines run on the device; nothing is uploaded. Each reader returns one
:class:`TextBox` per text *line*, like Apple Vision, which is what the HUD and
restart-button parsers expect. Engines without a confidence value report 1.0.

:func:`default_text_reader` picks the engine lazily: constructing it never
imports an OCR library, and the first ``read`` (or ``ensure``) raises
:class:`TextRecognitionUnavailableError` with installation hints when no engine
is usable.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "FallbackTextReader",
    "RapidTextReader",
    "TesseractTextReader",
    "WindowsTextReader",
    "default_text_reader",
]

# Resampling bounds for the non-Apple engines: small HUD strips are enlarged (Tesseract and Windows OCR
# want text at least ~20 px tall), full-display frames are reduced so one read stays well under a second.
_MIN_SIDE = 160
_MAX_SIDE = 2400


def _errors() -> tuple[type, type]:
    from ..restart_vision import TextRecognitionError, TextRecognitionUnavailableError
    return TextRecognitionUnavailableError, TextRecognitionError


def _box(text: str, rect: Sequence[float], confidence: float) -> Any:
    from ..restart_vision import TextBox
    return TextBox(text=text, rect=tuple(float(v) for v in rect), confidence=float(confidence))


def _prepare(rgb: Any) -> tuple[np.ndarray, float]:
    """uint8 RGB copy resized into [_MIN_SIDE, _MAX_SIDE] on its short/long side, and the factor applied."""
    from ..restart_vision import _as_uint8_rgb
    img = _as_uint8_rgb(rgb)
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return img, 1.0
    f = 1.0
    if max(h, w) > _MAX_SIDE:
        f = _MAX_SIDE / max(h, w)
    elif min(h, w) < _MIN_SIDE:
        f = min(4.0, _MIN_SIDE / min(h, w))
    if abs(f - 1.0) < 1e-3:
        return img, 1.0
    import cv2
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    out = cv2.resize(img, (max(1, int(round(w * f))), max(1, int(round(h * f)))), interpolation=interp)
    return np.ascontiguousarray(out), f


def _union(rects: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    return (x0, y0, x1 - x0, y1 - y0)


def _scaled(rect: Sequence[float], f: float) -> tuple[float, float, float, float]:
    return tuple(max(0.0, float(v) / f) for v in rect)  # type: ignore[return-value]


# ----------------------------------------------------------------------------- Windows.Media.Ocr

class WindowsTextReader:
    """``Windows.Media.Ocr`` (on-device, Windows 10+) via the ``winrt-Windows.*`` packages (or the older
    single ``winsdk`` package). Uses the first installed OCR language of ``languages``, else the user's
    profile languages."""

    name = "Windows OCR"
    install_hint = ("Windows OCR: pip install winrt-Windows.Media.Ocr winrt-Windows.Globalization "
                    "winrt-Windows.Graphics.Imaging winrt-Windows.Storage.Streams winrt-Windows.Foundation")

    def __init__(self, languages: Sequence[str] = ("ro", "en-US"), *, platform: Optional[str] = None,
                 modules: Any = None) -> None:
        self.languages = tuple(languages)
        self._platform = platform or sys.platform
        self._mods = modules
        self._engine: Any = None
        self._lock = threading.Lock()

    def _modules(self) -> Any:
        unavailable, _ = _errors()
        if self._mods is None:
            if self._platform != "win32":
                raise unavailable(f"Windows OCR needs Windows; running on {self._platform!r}")
            mods = None
            for prefix in ("winrt.windows", "winsdk.windows"):
                try:
                    import importlib
                    ocr = importlib.import_module(prefix + ".media.ocr")
                    glob = importlib.import_module(prefix + ".globalization")
                    imaging = importlib.import_module(prefix + ".graphics.imaging")
                    streams = importlib.import_module(prefix + ".storage.streams")
                    mods = (ocr, glob, imaging, streams)
                    break
                except ImportError:
                    continue
            if mods is None:
                raise unavailable("the winrt OCR packages are not installed (" + self.install_hint + ")")
            self._mods = mods
        return self._mods

    def engine(self) -> Any:
        if self._engine is None:
            unavailable, _ = _errors()
            ocr, glob, _imaging, _streams = self._modules()
            engine = None
            for tag in self.languages:
                try:
                    lang = glob.Language(tag)
                    if ocr.OcrEngine.is_language_supported(lang):
                        engine = ocr.OcrEngine.try_create_from_language(lang)
                except Exception:
                    engine = None
                if engine is not None:
                    break
            if engine is None:
                engine = ocr.OcrEngine.try_create_from_user_profile_languages()
            if engine is None:
                raise unavailable("Windows OCR has no recognizer for the installed languages; add an OCR "
                                  "language in Settings > Time & language > Language")
            self._engine = engine
        return self._engine

    def ensure(self) -> None:
        self.engine()

    def available(self) -> bool:
        try:
            self.ensure()
        except Exception:
            return False
        return True

    def _bitmap(self, img: np.ndarray) -> Any:
        import cv2
        _ocr, _glob, imaging, streams = self._modules()
        h, w = img.shape[:2]
        bgra = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_RGB2BGRA))
        writer = streams.DataWriter()
        data = bgra.tobytes()
        try:
            writer.write_bytes(data)
        except TypeError:                  # older projections want a sequence of ints
            writer.write_bytes(list(data))
        return imaging.SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(), imaging.BitmapPixelFormat.BGRA8, w, h)

    def read(self, rgb: Any) -> list[Any]:
        _unavailable, failed = _errors()
        img, f = _prepare(rgb)
        if img.shape[0] == 0 or img.shape[1] == 0:
            return []
        engine = self.engine()
        with self._lock:
            try:
                import asyncio
                bitmap = self._bitmap(img)
                result = asyncio.run(_await(engine.recognize_async(bitmap)))
            except Exception as exc:
                raise failed(f"Windows OCR request failed: {exc}") from exc
        out = []
        for line in getattr(result, "lines", None) or ():
            words = list(getattr(line, "words", None) or ())
            rects = []
            for word in words:
                r = word.bounding_rect
                rects.append((float(r.x), float(r.y), float(r.width), float(r.height)))
            if not rects:
                continue
            text = str(line.text)
            if text.strip():
                out.append(_box(text, _scaled(_union(rects), f), 1.0))
        return out


async def _await(op: Any) -> Any:
    return await op


# ----------------------------------------------------------------------------- Tesseract

def _find_tesseract() -> Optional[str]:
    found = shutil.which("tesseract")
    if found:
        return found
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                     os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
            exe = os.path.join(base, "Tesseract-OCR", "tesseract.exe")
            if base and os.path.isfile(exe):
                return exe
    return None


class TesseractTextReader:
    """Tesseract through ``pytesseract``. Needs the ``tesseract`` program (Linux: ``sudo apt install
    tesseract-ocr``, optionally ``tesseract-ocr-ron``; Windows: the UB Mannheim installer). Uses Romanian +
    English when the Romanian data is installed."""

    name = "Tesseract"
    install_hint = ("Tesseract: install the tesseract program (Debian/Ubuntu: sudo apt install tesseract-ocr "
                    "tesseract-ocr-ron) and pip install pytesseract")

    # Tesseract's page layout often drops dark text on a light button inside a dark page (seen on the Snake
    # intro card: the headings were read, the "Începe acum" pill was not). Light panels (button-like, bounded
    # light areas) are therefore read again on their own as a single text line.
    PANELS = True
    PANEL_CONFIG = "--psm 7"
    MAX_PANELS = 6

    def __init__(self, *, module: Any = None, config: str = "--psm 11", panels: Optional[bool] = None) -> None:
        self._mod = module
        self.config = config
        self.panels = self.PANELS if panels is None else bool(panels)
        self._lang: Optional[str] = None
        self._ready = module is not None
        self._lock = threading.Lock()

    def ensure(self) -> None:
        unavailable, _ = _errors()
        if self._ready:
            return
        try:
            import pytesseract  # type: ignore[import-not-found]
        except ImportError as exc:
            raise unavailable("pytesseract is not installed (" + self.install_hint + ")") from exc
        exe = _find_tesseract()
        if exe is None:
            raise unavailable("the tesseract program was not found (" + self.install_hint + ")")
        pytesseract.pytesseract.tesseract_cmd = exe
        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            raise unavailable(f"tesseract does not run: {exc}") from exc
        self._mod = pytesseract
        self._ready = True

    def available(self) -> bool:
        try:
            self.ensure()
        except Exception:
            return False
        return True

    def lang(self) -> str:
        if self._lang is None:
            try:
                langs = set(self._mod.get_languages(config=""))
            except Exception:
                langs = set()
            self._lang = "ron+eng" if "ron" in langs and "eng" in langs else "eng"
        return self._lang

    def read(self, rgb: Any) -> list[Any]:
        _unavailable, failed = _errors()
        self.ensure()
        img, f = _prepare(rgb)
        if img.shape[0] == 0 or img.shape[1] == 0:
            return []
        with self._lock:
            try:
                data = self._mod.image_to_data(img, lang=self.lang(), config=self.config,
                                               output_type=self._mod.Output.DICT)
            except Exception as exc:
                raise failed(f"Tesseract failed: {exc}") from exc
            lines = lines_from_tesseract(data, 1.0)
            if self.panels:
                lines += self._read_panels(img, lines)
        return [_box(b.text, _scaled(b.rect, f), b.confidence) for b in lines] if f != 1.0 else lines

    def _read_panels(self, img: np.ndarray, lines: list[Any]) -> list[Any]:
        """Lines read from each light panel that the full-image pass found no text in (``img`` coordinates)."""
        out: list[Any] = []
        for (x, y, w, h), contour in _light_panels(img)[: self.MAX_PANELS]:
            if any(x <= b.rect[0] + b.rect[2] / 2 <= x + w and y <= b.rect[1] + b.rect[3] / 2 <= y + h
                   for b in lines):
                continue                                # already read
            crop, k, (ox, oy) = _panel_crop(img, (x, y, w, h), contour)
            try:
                data = self._mod.image_to_data(crop, lang=self.lang(), config=self.PANEL_CONFIG,
                                               output_type=self._mod.Output.DICT)
            except Exception:
                continue
            for b in lines_from_tesseract(data, k):
                bx, by, bw, bh = b.rect
                out.append(_box(b.text, (bx + ox, by + oy, bw, bh), b.confidence))
        return out


_PANEL_LUMA = 150.0       # the restart/start pill: light ...
_PANEL_CHROMA = 40.0      # ... and achromatic, or the turquoise hover style (G and B well above R)


def light_panels(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounded, button-shaped light areas (x, y, w, h), largest first. Not touching the image border, at least
    18 x 50 px, at most a quarter of the image height, aspect 1.8-12, mostly filled once the text holes are
    closed. Cheap (one threshold and one contour pass)."""
    return [r for r, _c in _light_panels(img)]


def _light_panels(img: np.ndarray) -> list[tuple[tuple[int, int, int, int], Any]]:
    import cv2
    f = img.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = f.max(axis=2) - f.min(axis=2)
    mask = (luma >= _PANEL_LUMA) & ((chroma <= _PANEL_CHROMA) | ((g - r >= 25) & (b - r >= 25) & (np.abs(g - b) <= 35)))
    H, W = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        if h < 18 or w < 50 or h > H / 4 or not (1.8 <= w / h <= 12.0):
            continue
        if cv2.contourArea(c) < 0.7 * w * h:
            continue
        found.append((w * h, (x, y, w, h), c))
    found.sort(key=lambda t: -t[0])
    return [(r, c) for _a, r, c in found]


def _panel_crop(img: np.ndarray, rect: tuple[int, int, int, int], contour: Any) -> tuple[np.ndarray, float, tuple[int, int]]:
    """The panel alone (everything outside its outline painted in its own colour) on a margin of that colour,
    scaled so it is ~64 px tall (Tesseract's sweet spot). Returns (crop, scale, offset of the unscaled crop in
    ``img``)."""
    import cv2
    x, y, w, h = rect
    inner = np.ascontiguousarray(img[y:y + h, x:x + w])
    inside = np.zeros((h, w), np.uint8)
    cv2.drawContours(inside, [(contour - np.array([x, y])).astype(np.int32)], -1, 1, thickness=cv2.FILLED)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8), iterations=max(1, h // 16))   # skip the anti-aliased rim
    bright = inside.astype(bool) & (inner.astype(np.int16).max(axis=2) >= _PANEL_LUMA)
    if not bright.any():
        bright = inside.astype(bool)
    bg = tuple(int(v) for v in np.median(inner[bright], axis=0)) if bright.any() else (255, 255, 255)
    inner = inner.copy()
    inner[~inside.astype(bool)] = bg
    pad = max(4, h // 3)
    x0, y0 = x, y
    crop = cv2.copyMakeBorder(inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)
    k = min(4.0, max(1.0, 64.0 / max(1, h)))
    if k != 1.0:
        crop = cv2.resize(crop, (int(round(crop.shape[1] * k)), int(round(crop.shape[0] * k))),
                          interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(crop), k, (x0 - pad, y0 - pad)


def lines_from_tesseract(data: dict, f: float = 1.0) -> list[Any]:
    """Group ``image_to_data`` words into one TextBox per (block, paragraph, line); confidence = mean/100."""
    lines: dict[tuple[int, int, int], list[tuple[str, tuple[float, float, float, float], float]]] = {}
    n = len(data.get("text", ()))
    for i in range(n):
        text = str(data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not text or conf < 0:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        rect = (float(data["left"][i]), float(data["top"][i]), float(data["width"][i]), float(data["height"][i]))
        lines.setdefault(key, []).append((text, rect, conf))
    out = []
    for key in sorted(lines):
        words = sorted(lines[key], key=lambda w: w[1][0])
        text = " ".join(w[0] for w in words)
        conf = sum(w[2] for w in words) / len(words) / 100.0
        out.append(_box(text, _scaled(_union([w[1] for w in words]), f), max(0.0, min(1.0, conf))))
    return out


# ----------------------------------------------------------------------------- RapidOCR

class RapidTextReader:
    """RapidOCR (PaddleOCR models on onnxruntime), if ``rapidocr_onnxruntime`` or ``rapidocr`` is installed.
    Not bundled: both packages depend on the full ``opencv-python`` wheel, which conflicts with
    ``opencv-python-headless``."""

    name = "RapidOCR"
    install_hint = "RapidOCR: pip install rapidocr_onnxruntime (optional, large)"

    def __init__(self, *, engine: Any = None) -> None:
        self._engine = engine
        self._lock = threading.Lock()

    def ensure(self) -> None:
        unavailable, _ = _errors()
        if self._engine is not None:
            return
        for name in ("rapidocr_onnxruntime", "rapidocr"):
            try:
                import importlib
                mod = importlib.import_module(name)
                self._engine = mod.RapidOCR()
                return
            except ImportError:
                continue
            except Exception as exc:
                raise unavailable(f"RapidOCR failed to start: {exc}") from exc
        raise unavailable("RapidOCR is not installed (" + self.install_hint + ")")

    def available(self) -> bool:
        try:
            self.ensure()
        except Exception:
            return False
        return True

    def read(self, rgb: Any) -> list[Any]:
        _unavailable, failed = _errors()
        self.ensure()
        img, f = _prepare(rgb)
        if img.shape[0] == 0 or img.shape[1] == 0:
            return []
        with self._lock:
            try:
                result = self._engine(img)
            except Exception as exc:
                raise failed(f"RapidOCR failed: {exc}") from exc
        return lines_from_rapidocr(result, f)


def lines_from_rapidocr(result: Any, f: float = 1.0) -> list[Any]:
    """TextBoxes from either RapidOCR result shape: ``([[box, text, score], ...], elapse)`` (onnxruntime
    package) or an object with ``boxes`` / ``txts`` / ``scores`` (``rapidocr`` 2+)."""
    items: list[tuple[Any, str, float]] = []
    if hasattr(result, "txts"):
        boxes = getattr(result, "boxes", None)
        boxes = [] if boxes is None else list(boxes)
        items = list(zip(boxes, list(result.txts or ()), list(getattr(result, "scores", None) or ())))
    else:
        rows = result[0] if isinstance(result, tuple) else result
        for row in rows or ():
            if len(row) >= 3:
                items.append((row[0], row[1], row[2]))
    out = []
    for box, text, score in items:
        pts = np.asarray(box, dtype=float).reshape(-1, 2)
        if not len(pts) or not str(text).strip():
            continue
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        out.append(_box(str(text), _scaled((x0, y0, x1 - x0, y1 - y0), f), max(0.0, min(1.0, float(score)))))
    return out


# ----------------------------------------------------------------------------- selection

class FallbackTextReader:
    """Uses the first of ``readers`` whose ``ensure()`` succeeds (decided once, on first use)."""

    def __init__(self, readers: Sequence[Any]) -> None:
        self.readers = list(readers)
        self.active: Any = None
        self._lock = threading.Lock()
        self._failure: Optional[str] = None

    @property
    def name(self) -> str:
        return getattr(self.active, "name", "none") if self.active is not None else "none"

    def ensure(self) -> None:
        unavailable, _ = _errors()
        with self._lock:
            if self.active is not None:
                return
            if self._failure is not None:
                raise unavailable(self._failure)
            problems = []
            for reader in self.readers:
                try:
                    reader.ensure()
                except Exception as exc:
                    problems.append(f"{getattr(reader, 'name', type(reader).__name__)}: {exc}")
                    continue
                self.active = reader
                return
            self._failure = "no OCR engine is available. " + " | ".join(problems)
            raise unavailable(self._failure)

    def available(self) -> bool:
        try:
            self.ensure()
        except Exception:
            return False
        return True

    def read(self, rgb: Any) -> list[Any]:
        self.ensure()
        return self.active.read(rgb)


def default_text_reader(platform: Optional[str] = None) -> Any:
    """The OCR reader for this OS (see the module docstring). macOS gets ``MacTextReader()`` exactly as before."""
    plat = platform or sys.platform
    if plat == "darwin":
        from ..restart_vision import MacTextReader
        return MacTextReader()
    if plat == "win32":
        return FallbackTextReader([WindowsTextReader(platform=plat), TesseractTextReader(), RapidTextReader()])
    return FallbackTextReader([TesseractTextReader(), RapidTextReader()])
