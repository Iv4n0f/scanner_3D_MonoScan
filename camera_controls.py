"""Ajustes y bloqueo de cámara V4L2 (Linux) mediante OpenCV.

La lectura/escritura depende del controlador V4L2. Los estados son informes del
controlador, no mediciones físicas:
  - Coincide (según controlador)
  - Aceptado, sin lectura fiable
  - Aceptado, lectura distinta
  - Rechazado / no compatible
  - Sin cambios / no solicitado
"""
from __future__ import annotations

import fcntl
import glob
import math
import os
import re
import struct

import cv2 as cv

# Nombres legibles para el informe/UI.
PROPS = {
    'Exposición automática': cv.CAP_PROP_AUTO_EXPOSURE,
    'Enfoque automático': cv.CAP_PROP_AUTOFOCUS,
    'Balance blanco automático': cv.CAP_PROP_AUTO_WB,
    'Exposición': cv.CAP_PROP_EXPOSURE,
    'Enfoque': cv.CAP_PROP_FOCUS,
    'Temperatura de blanco': cv.CAP_PROP_WB_TEMPERATURE,
    'Ganancia': cv.CAP_PROP_GAIN,
    'Brillo': cv.CAP_PROP_BRIGHTNESS,
    'Contraste': cv.CAP_PROP_CONTRAST,
    'Saturación': cv.CAP_PROP_SATURATION,
    'Nitidez': cv.CAP_PROP_SHARPNESS,
    'Zoom': cv.CAP_PROP_ZOOM,
    'Gamma': cv.CAP_PROP_GAMMA,
    'Tono': cv.CAP_PROP_HUE,
    'Compensación contraluz': cv.CAP_PROP_BACKLIGHT,
}
AUTO = list(PROPS)[:3]
MANUAL = list(PROPS)[3:]

# V4L2_CID_EXPOSURE_AUTO: 0 AUTO, 1 MANUAL, 2 SHUTTER_PRIORITY, 3 APERTURE_PRIORITY.
# OpenCV V4L2 devuelve/escribe el valor entero del control (salvo backend antiguo
# normalizado 0.25/0.75). Pedimos 1 (MANUAL) y aceptamos lectura 1 (o 0.25).
V4L2_EXPOSURE_MANUAL = 1.0
V4L2_EXPOSURE_AUTO_VALUES = (0.25, 1.0)


def read(cap, prop):
    try:
        v = float(cap.get(prop))
        return v if math.isfinite(v) else None
    except (cv.error, ValueError, TypeError):
        return None


def write(cap, prop, value):
    try:
        return bool(cap.set(prop, float(value)))
    except (cv.error, ValueError, TypeError):
        return False


def backend(cap):
    try:
        return cap.getBackendName()
    except (cv.error, AttributeError):
        return 'DESCONOCIDO'


def snapshot(cap):
    return {name: read(cap, prop) for name, prop in PROPS.items()}


def usable(name, value):
    # -1 es el centinela habitual de propiedad no soportada en V4L2.
    # La exposición puede ser cualquier entero (incluido 0); -1 no es útil aquí.
    return value is not None and (value != -1 or name == 'Exposición')


def auto_target(name, api):
    """Valor que solicita modo manual para una propiedad automática."""
    if name == AUTO[0]:
        return V4L2_EXPOSURE_MANUAL
    return 0.0


def auto_candidates(name, api):
    first = auto_target(name, api)
    if name == AUTO[0]:
        # Algunos backends antiguos usan 0.25 normalizado para manual; probar
        # solo si 1.0 es rechazado.
        return [first, 0.25]
    return [first]


def matches(name, target, value, api):
    if not usable(name, value):
        return False
    if name == AUTO[0]:
        # V4L2 raw: 1 = manual; backend normalizado antiguo: 0.25 = manual.
        return value in V4L2_EXPOSURE_AUTO_VALUES or math.isclose(target, value, rel_tol=0, abs_tol=1e-4)
    return math.isclose(target, value, rel_tol=0, abs_tol=1e-4)


def _set_auto_manual(cap, name, api, report):
    """Intenta desactivar un modo automático."""
    prop = PROPS[name]
    accepted_any = False
    chosen = None
    last_target = None
    for target in auto_candidates(name, api):
        last_target = target
        ok = write(cap, prop, target)
        if not ok:
            continue
        accepted_any = True
        chosen = target
        value = read(cap, prop)
        if usable(name, value) and matches(name, chosen, value, api):
            break
        if value is None:
            break
        # Si tras escribir el control devuelve un valor legible pero distinto,
        # probar el siguiente candidato (p. ej. backend normalizado antiguo).
    report[name] = {
        'solicitado': chosen if accepted_any else last_target,
        'aceptado': accepted_any,
        'leido': read(cap, prop),
        'estado': '',
    }
    return report[name]


def apply_manual(cap, requested=None, lock_wb=False):
    """Fija exposición/enfoque (y opcionalmente balance de blancos) en V4L2.

    No reescribe controles de imagen no solicitados. Primero desactiva los modos
    automáticos y luego fija exposición/enfoque a los valores solicitados o a
    los actuales si no se indicó otro. Devuelve un informe por propiedad.
    """
    requested = requested or {}
    api = backend(cap)
    before = snapshot(cap)
    report = {}

    # 1) Desactivar automatismos de exposición, enfoque y (si se pide) WB.
    for name in AUTO:
        if name == AUTO[0]:
            _set_auto_manual(cap, name, api, report)
        elif name == AUTO[1]:
            if usable('Enfoque', before.get('Enfoque')):
                _set_auto_manual(cap, name, api, report)
            else:
                report[name] = {
                    'solicitado': None,
                    'aceptado': False,
                    'leido': before.get('Enfoque'),
                    'estado': 'Sin cambios / enfoque fijo o no legible',
                }
        else:  # balance de blancos
            if lock_wb and requested.get('Temperatura de blanco', 0) > 0:
                _set_auto_manual(cap, name, api, report)
            else:
                report[name] = {
                    'solicitado': None,
                    'aceptado': False,
                    'leido': before.get(name),
                    'estado': 'Sin cambios / no solicitado',
                }

    # 2) Leer valores actuales tras desactivar automatismos.
    after_auto = snapshot(cap)

    # 3) Escribir controles manuales solicitados o fijar los actuales.
    for name in MANUAL:
        prop = PROPS[name]
        target = None
        if name == 'Temperatura de blanco':
            if lock_wb and requested.get(name, 0) > 0:
                target = requested[name]
        elif name in requested:
            target = requested[name]
        elif name in ('Exposición', 'Enfoque'):
            auto_name = AUTO[0] if name == 'Exposición' else AUTO[1]
            accepted = report.get(auto_name, {}).get('aceptado', False)
            current = after_auto.get(name)
            if accepted and usable(name, current) and current != -1:
                target = current
            elif name == 'Exposición' and usable(name, before.get(name)) and before.get(name) != -1:
                target = before.get(name)
        if target is None:
            report[name] = {
                'solicitado': None,
                'aceptado': False,
                'leido': before.get(name),
                'estado': 'Sin cambios / no solicitado',
            }
            continue
        accepted = write(cap, prop, target)
        report[name] = {
            'solicitado': target,
            'aceptado': accepted,
            'leido': None,
            'estado': '',
        }

    refresh(cap, report)
    return report


def refresh(cap, report):
    api = backend(cap)
    for name, row in report.items():
        val = read(cap, PROPS[name])
        row['leido'] = val
        target = row['solicitado']
        if target is None:
            if not row.get('estado'):
                row['estado'] = 'Sin cambios / no solicitado'
            continue
        if not row['aceptado']:
            state = 'Rechazado / no compatible'
        elif not usable(name, val):
            state = 'Aceptado, sin lectura fiable'
        elif matches(name, target, val, api):
            state = 'Coincide (según controlador)'
        else:
            state = 'Aceptado, lectura distinta'
        row['estado'] = state
    return report


def changed(a, b, report):
    """Solo compara propiedades con escritura exitosa y lectura confiable."""
    return [
        name for name, row in report.items()
        if row['aceptado'] and row['solicitado'] is not None
        and usable(name, a.get(name)) and usable(name, b.get(name))
        and not math.isclose(a[name], b[name], rel_tol=0, abs_tol=1e-4)
    ]


def restore_auto_wb(cap):
    """Solicita únicamente balance automático; no escribe temperatura ni tono."""
    accepted = write(cap, cv.CAP_PROP_AUTO_WB, 1)
    return accepted, read(cap, cv.CAP_PROP_AUTO_WB)


def lock_summary(report):
    """Resumen corto para mostrar en la interfaz."""
    if not report:
        return "Aún no se han aplicado ajustes."
    ok = [n for n, r in report.items() if str(r.get('estado', '')).startswith('Coincide')]
    unverified = [n for n, r in report.items() if 'sin lectura fiable' in str(r.get('estado', ''))]
    rejected = [n for n, r in report.items() if str(r.get('estado', '')).startswith('Rechazado')]
    parts = [f"Verificados: {len(ok)}"]
    if unverified:
        parts.append("Sin lectura fiable: " + ", ".join(unverified))
    if rejected:
        parts.append("Rechazados: " + ", ".join(rejected))
    return " | ".join(parts)


_VIDIOC_QUERYCAP = 0x80685600
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
_V4L2_CAP_DEVICE_CAPS = 0x80000000


def _query_v4l2_caps(index: int) -> dict | None:
    """Consulta VIDIOC_QUERYCAP de /dev/videoN (sin abrir con OpenCV)."""
    path = f"/dev/video{index}"
    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
        driver = bytes(buf[0:16]).split(b"\0", 1)[0].decode("utf-8", errors="replace")
        card = bytes(buf[16:48]).split(b"\0", 1)[0].decode("utf-8", errors="replace")
        bus = bytes(buf[48:80]).split(b"\0", 1)[0].decode("utf-8", errors="replace")
        _version, capabilities, device_caps = struct.unpack("<III", bytes(buf[80:92]))
        caps = device_caps if (capabilities & _V4L2_CAP_DEVICE_CAPS) else capabilities
        is_capture = bool(caps & (_V4L2_CAP_VIDEO_CAPTURE | _V4L2_CAP_VIDEO_CAPTURE_MPLANE))
        return {
            "index": index,
            "path": path,
            "name": card or driver or f"video{index}",
            "driver": driver,
            "bus": bus,
            "is_capture": is_capture,
        }
    except OSError:
        return None
    finally:
        os.close(fd)


def _sysfs_name(index: int) -> str:
    try:
        p = f"/sys/class/video4linux/video{index}/name"
        with open(p, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return f"video{index}"


def _camera_kind(name: str, bus: str = "") -> str:
    n = name.lower()
    if any(k in n for k in (
        "integrated", "integrada", "internal", "interna", "built-in", "builtin",
        "laptop", "notebook", "facetime", "ir camera", "infrared",
    )):
        return "integrada"
    if any(k in n for k in ("usb", "webcam", "external", "externa")):
        return "externa"
    # Una cámara que comparte bus interno suele ser la integrada del equipo;
    # si no hay pistas, se etiqueta como genérica y el usuario puede elegirla.
    return "externa"


def list_v4l2_cameras() -> list[dict]:
    """Lista dispositivos /dev/video* con capacidad de captura y etiqueta integrada/externa."""
    indices = sorted(
        int(re.search(r"(\d+)$", p).group(1))
        for p in glob.glob("/dev/video*")
        if re.search(r"video(\d+)$", p)
    )
    cameras = []
    for idx in indices:
        caps = _query_v4l2_caps(idx)
        if caps is not None:
            if not caps["is_capture"]:
                continue
            name = caps["name"] or _sysfs_name(idx)
            bus = caps["bus"]
        else:
            name = _sysfs_name(idx)
            bus = ""
        kind = _camera_kind(name, bus)
        cameras.append({
            "index": idx,
            "path": f"/dev/video{idx}",
            "name": name,
            "kind": kind,
            "label": f"{idx} · {'Integrada' if kind == 'integrada' else 'Externa/genérica'} · {name} [/dev/video{idx}]",
        })
    return cameras
