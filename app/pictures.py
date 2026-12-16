"""Line drawings for the everyone's view, as inline SVG strings.

Decorative only (aria-hidden): every fact they illustrate is also in the text beside them."""

from __future__ import annotations

INK, BLUE, RED, GREEN, GREY = "#1B2A2F", "#2471A3", "#C0392B", "#1E8449", "#55636A"
_OPEN = (
    f'<svg width="{{w}}" height="{{h}}" viewBox="0 0 {{w}} {{h}}" fill="none" stroke="{INK}" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
)


def _svg(w: int, h: int, body: str) -> str:
    return _OPEN.format(w=w, h=h) + body + "</svg>"


PIGGY = _svg(200, 190, (
    '<ellipse cx="96" cy="118" rx="70" ry="52" fill="#DCEFE3"/><path d="M150 106l22-8-4 22"/>'
    '<path d="M58 162v14M130 162v14"/><circle cx="66" cy="106" r="4" fill="#1B2A2F"/>'
    '<path d="M84 70h28"/><circle cx="98" cy="38" r="14" fill="#FFFFFF"/>'
    '<path d="M92 38h12M98 32v12"/>'
    f'<path d="M150 20c10 8 10 22 0 30M162 12c16 13 16 33 0 46" stroke="{BLUE}"/>'))  # fmt: skip

FORECAST = _svg(120, 120, (
    '<circle cx="60" cy="56" r="40" fill="#E4EEF6"/><path d="M44 104h32M60 96v8"/>'
    f'<path d="M36 64l12-14 10 10 16-20 10 8" stroke="{BLUE}"/>'))  # fmt: skip

LOCK = _svg(110, 120, (
    '<rect x="18" y="52" width="74" height="56" rx="8" fill="#F1E9DA"/>'
    '<path d="M34 52V36a21 21 0 0 1 42 0v16"/><circle cx="55" cy="78" r="6"/>'
    '<path d="M55 84v10"/>'))  # fmt: skip

CROSS = _svg(36, 36, f'<circle cx="18" cy="18" r="15" stroke="{RED}"/>'
                     f'<path d="M12 12l12 12M24 12l-12 12" stroke="{RED}"/>')  # fmt: skip
TICK = _svg(36, 36, f'<circle cx="18" cy="18" r="15" stroke="{GREEN}"/>'
                    f'<path d="M11 18l5 5 9-10" stroke="{GREEN}"/>')  # fmt: skip
EVEN = _svg(36, 36, f'<circle cx="18" cy="18" r="15" stroke="{GREY}"/>'
                    f'<path d="M11 18h14" stroke="{GREY}"/>')  # fmt: skip


def beside(svg: str, html: str) -> str:
    """A picture to the left of a block of text; wraps under it on a phone."""
    return ('<div style="display:flex;flex-wrap:wrap;gap:20px;align-items:center;'
            'margin-bottom:16px">'
            f'<div style="flex:0 0 auto">{svg}</div>'
            f'<div style="flex:999 1 360px;min-width:0">{html}</div></div>')  # fmt: skip
