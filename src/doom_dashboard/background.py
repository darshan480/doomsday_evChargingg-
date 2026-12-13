"""Configurable Doom + EV Power-Grid atmospheric background layer and obsidian UI theme."""

from __future__ import annotations

import base64
import io
import math
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter

ModeName = Literal["Normal Watch", "Grid Alert", "Doomsday Evacuation"]

MODE_PALETTES: dict[str, dict[str, str]] = {
    "Normal Watch": {
        "primary": "#10B981",     # Doom Reactor Emerald
        "secondary": "#F59E0B",   # Grid Amber
        "tertiary": "#EF4444",    # Alert Crimson
        "accent": "#34D399",
        "border": "rgba(16, 185, 129, 0.28)",
        "glow": "rgba(16, 185, 129, 0.22)",
        "badge_bg": "rgba(16, 185, 129, 0.16)",
        "badge_text": "#6EE7B7",
        "status_code": "NORMAL WATCH // REACTOR NOMINAL",
    },
    "Grid Alert": {
        "primary": "#F59E0B",     # Surge Amber
        "secondary": "#10B981",   # Emerald Core
        "tertiary": "#EF4444",    # Crimson Fault
        "accent": "#FBBF24",
        "border": "rgba(245, 158, 11, 0.34)",
        "glow": "rgba(245, 158, 11, 0.24)",
        "badge_bg": "rgba(245, 158, 11, 0.18)",
        "badge_text": "#FDE68A",
        "status_code": "GRID ALERT // STRAIN DETECTED",
    },
    "Doomsday Evacuation": {
        "primary": "#EF4444",     # Evacuation Crimson
        "secondary": "#F59E0B",   # Reactor Amber
        "tertiary": "#10B981",    # Survival Emerald
        "accent": "#F87171",
        "border": "rgba(239, 68, 68, 0.38)",
        "glow": "rgba(239, 68, 68, 0.28)",
        "badge_bg": "rgba(239, 68, 68, 0.20)",
        "badge_text": "#FCA5A5",
        "status_code": "DOOMSDAY EVACUATION // CRITICAL TRIAGE",
    },
}


@dataclass
class BackgroundConfig:
    """Configuration for the separable Doom + EV power-grid backdrop layer."""

    enabled: bool = True
    mode: str = "Normal Watch"
    custom_image_source: str | None = None
    image_opacity: float = 0.24
    grid_opacity: float = 0.34
    pulse_enabled: bool = True
    card_opacity: float = 0.82


DEFAULT_BACKGROUND_CONFIG = BackgroundConfig()


def resolve_palette(mode: str) -> dict[str, str]:
    """Return active reactor/theme palette for the evacuation mode."""
    return MODE_PALETTES.get(mode, MODE_PALETTES["Normal Watch"])


def encode_image_to_data_uri(source: str | bytes | Path | None) -> str | None:
    """Convert local image path or raw bytes into an inline data URI; pass URLs through unchanged."""
    if source is None:
        return None
    if isinstance(source, bytes):
        b64 = base64.b64encode(source).decode("ascii")
        return f"data:image/png;base64,{b64}"

    src_str = str(source).strip()
    if not src_str:
        return None
    if src_str.startswith(("http://", "https://", "data:image/")):
        return src_str

    path = Path(src_str)
    if path.exists() and path.is_file():
        ext = path.suffix.lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else ("svg+xml" if ext == "svg" else ext or "png")
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/{mime};base64,{b64}"
    return None


def build_procedural_doom_svg(config: BackgroundConfig) -> str:
    """Generate a high-resolution SVG Doom emerald vignette + EV power-grid + reactor pulse backdrop."""
    pal = resolve_palette(config.mode)
    c1 = pal["primary"]
    c2 = pal["secondary"]
    c3 = pal["tertiary"]
    grid_op = max(0.05, min(0.85, float(config.grid_opacity)))

    pulse_cls = "pulse-node" if config.pulse_enabled else ""
    pulse_line_cls = "pulse-line" if config.pulse_enabled else ""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
  <defs>
    <radialGradient id="doomCore" cx="50%" cy="38%" r="55%">
      <stop offset="0%" stop-color="{c1}" stop-opacity="0.34" />
      <stop offset="38%" stop-color="#0B3B2B" stop-opacity="0.22" />
      <stop offset="78%" stop-color="#05080D" stop-opacity="0.92" />
      <stop offset="100%" stop-color="#030508" stop-opacity="1" />
    </radialGradient>
    <radialGradient id="amberNode" cx="82%" cy="22%" r="36%">
      <stop offset="0%" stop-color="{c2}" stop-opacity="0.24" />
      <stop offset="65%" stop-color="{c2}" stop-opacity="0.04" />
      <stop offset="100%" stop-color="#030508" stop-opacity="0" />
    </radialGradient>
    <radialGradient id="crimsonNode" cx="16%" cy="78%" r="38%">
      <stop offset="0%" stop-color="{c3}" stop-opacity="0.22" />
      <stop offset="60%" stop-color="{c3}" stop-opacity="0.03" />
      <stop offset="100%" stop-color="#030508" stop-opacity="0" />
    </radialGradient>
    <pattern id="evHexGrid" width="80" height="80" patternUnits="userSpaceOnUse">
      <path d="M 80 0 L 0 0 0 80" fill="none" stroke="{c1}" stroke-width="0.7" stroke-opacity="{grid_op * 0.42:.2f}" />
      <path d="M 40 0 L 40 80 M 0 40 L 80 40" fill="none" stroke="{c1}" stroke-width="0.35" stroke-opacity="{grid_op * 0.22:.2f}" stroke-dasharray="3 5" />
    </pattern>
    <filter id="softGlow" x="-40%" y="-40%" width="180%" height="180%">
      <feGaussianBlur stdDeviation="5" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>
  </defs>

  <rect width="1600" height="900" fill="#05080D" />
  <rect width="1600" height="900" fill="url(#doomCore)" />
  <rect width="1600" height="900" fill="url(#amberNode)" />
  <rect width="1600" height="900" fill="url(#crimsonNode)" />
  <rect width="1600" height="900" fill="url(#evHexGrid)" />

  <!-- Subtle Doctor Doom Hooded Reactor Silhouette & Hex Shield -->
  <g opacity="{grid_op * 0.55:.2f}" stroke="{c1}" fill="none">
    <path d="M 800 70 L 980 210 L 1030 490 L 910 790 L 800 845 L 690 790 L 570 490 L 620 210 Z" stroke-width="1.3" stroke-opacity="0.28" />
    <polygon points="800,190 915,258 915,392 800,460 685,392 685,258" stroke-width="1.4" stroke-opacity="0.34" />
    <polygon points="800,232 882,280 882,370 800,418 718,370 718,280" stroke-width="1.0" stroke-opacity="0.26" stroke-dasharray="8 6" />
    <circle cx="800" cy="325" r="54" stroke="{c1}" stroke-width="1.6" stroke-opacity="0.45" />
    <circle cx="800" cy="325" r="24" fill="{c1}" fill-opacity="0.16" stroke="{c1}" stroke-width="1.4" />
  </g>

  <!-- EV Transmission Bus Lines -->
  <g fill="none" stroke-width="1.6" opacity="{grid_op:.2f}" filter="url(#softGlow)">
    <path class="{pulse_line_cls}" d="M 60 190 L 340 190 L 460 310 L 740 310 L 800 325" stroke="{c1}" />
    <path class="{pulse_line_cls}" d="M 1540 205 L 1260 205 L 1110 340 L 860 340 L 800 325" stroke="{c2}" />
    <path class="{pulse_line_cls}" d="M 90 725 L 420 725 L 555 590 L 755 590 L 800 460" stroke="{c3}" />
    <path class="{pulse_line_cls}" d="M 1510 740 L 1180 740 L 1050 610 L 860 610 L 800 460" stroke="{c1}" />
    <path d="M 240 60 L 240 420 L 390 560 L 390 860" stroke="{c1}" stroke-opacity="0.35" stroke-dasharray="6 8" />
    <path d="M 1360 50 L 1360 440 L 1210 580 L 1210 860" stroke="{c2}" stroke-opacity="0.32" stroke-dasharray="6 8" />
  </g>

  <!-- Pulsing EV Reactor / Grid Relay Nodes -->
  <g filter="url(#softGlow)" opacity="{min(0.95, grid_op + 0.25):.2f}">
    <circle class="{pulse_cls}" cx="340" cy="190" r="5.5" fill="{c1}" />
    <circle class="{pulse_cls}" cx="460" cy="310" r="6" fill="{c1}" />
    <circle class="{pulse_cls}" cx="1260" cy="205" r="5.5" fill="{c2}" />
    <circle class="{pulse_cls}" cx="1110" cy="340" r="6" fill="{c2}" />
    <circle class="{pulse_cls}" cx="420" cy="725" r="6" fill="{c3}" />
    <circle class="{pulse_cls}" cx="555" cy="590" r="5.5" fill="{c3}" />
    <circle class="{pulse_cls}" cx="1180" cy="740" r="5.5" fill="{c1}" />
    <circle class="{pulse_cls}" cx="800" cy="325" r="8" fill="{c1}" />
  </g>
</svg>"""


def build_background_css_and_markup(config: BackgroundConfig) -> tuple[str, str]:
    """Return (css_block, html_overlay_markup) ready to inject into Streamlit or any web app."""
    pal = resolve_palette(config.mode)
    card_alpha = max(0.45, min(0.96, float(config.card_opacity)))
    img_alpha = max(0.0, min(0.85, float(config.image_opacity)))
    grid_alpha = max(0.0, min(0.95, float(config.grid_opacity)))

    svg_markup = build_procedural_doom_svg(config)
    svg_uri = "data:image/svg+xml;utf8," + urllib.parse.quote(svg_markup)

    custom_uri = encode_image_to_data_uri(config.custom_image_source)

    if config.enabled:
        layer_rules = f"""
        .doom-bg-root {{
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            overflow: hidden;
            background: radial-gradient(circle at 50% 25%, #09131C 0%, #05080D 68%, #020408 100%);
        }}
        .doom-bg-custom {{
            position: absolute;
            inset: 0;
            background-size: cover;
            background-position: center 22%;
            opacity: {img_alpha:.2f};
            filter: contrast(1.08) saturate(1.12);
            mix-blend-mode: screen;
        }}
        .doom-bg-svg-grid {{
            position: absolute;
            inset: 0;
            background-image: url("{svg_uri}");
            background-size: cover;
            background-position: center;
            opacity: {grid_alpha + 0.45:.2f};
        }}
        .doom-bg-vignette {{
            position: absolute;
            inset: 0;
            background:
                radial-gradient(circle at 50% 45%, transparent 28%, rgba(3, 5, 9, 0.78) 92%),
                linear-gradient(180deg, rgba(4, 7, 12, 0.52) 0%, rgba(4, 7, 12, 0.25) 45%, rgba(4, 7, 12, 0.72) 100%);
        }}
        .doom-pulse-orb {{
            position: absolute;
            border-radius: 9999px;
            filter: blur(65px);
            opacity: {"0.24" if config.pulse_enabled else "0.14"};
            {"animation: doomReactorPulse 6.5s ease-in-out infinite;" if config.pulse_enabled else ""}
        }}
        .doom-orb-green {{
            width: 420px; height: 420px; top: 8%; left: 36%;
            background: radial-gradient(circle, {pal["primary"]} 0%, transparent 70%);
        }}
        .doom-orb-amber {{
            width: 320px; height: 320px; top: 14%; right: 6%;
            background: radial-gradient(circle, {pal["secondary"]} 0%, transparent 70%);
            animation-delay: 2.1s;
        }}
        .doom-orb-crimson {{
            width: 340px; height: 340px; bottom: 8%; left: 6%;
            background: radial-gradient(circle, {pal["tertiary"]} 0%, transparent 70%);
            animation-delay: 3.8s;
        }}
        @keyframes doomReactorPulse {{
            0%, 100% {{ transform: scale(0.95); opacity: 0.16; }}
            50% {{ transform: scale(1.08); opacity: 0.30; }}
        }}
        """
        custom_div = (
            f'<div class="doom-bg-custom" style="background-image: url(\'{custom_uri}\');"></div>'
            if custom_uri
            else ""
        )
        html_markup = (
            '<div class="doom-bg-root" aria-hidden="true">'
            + custom_div
            + '<div class="doom-bg-svg-grid"></div>'
            + '<div class="doom-pulse-orb doom-orb-green"></div>'
            + '<div class="doom-pulse-orb doom-orb-amber"></div>'
            + '<div class="doom-pulse-orb doom-orb-crimson"></div>'
            + '<div class="doom-bg-vignette"></div>'
            + '</div>'
        )
    else:
        layer_rules = """
        .doom-bg-root {
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            background: #06090F;
        }
        """
        html_markup = '<div class="doom-bg-root" aria-hidden="true"></div>'

    css_block = "<style>\n" + "\n".join(
        line.lstrip()
        for line in f"""
        {layer_rules}
        .stApp {{
            background: transparent !important;
            color: #F1F5F9;
        }}
        .stApp > header {{
            background: rgba(5, 8, 13, 0.72) !important;
            backdrop-filter: blur(10px);
        }}
        section[data-testid="stSidebar"] {{
            background: rgba(8, 13, 20, {min(0.94, card_alpha + 0.08):.2f}) !important;
            backdrop-filter: blur(14px);
            border-right: 1px solid {pal["border"]};
        }}
        .block-container {{
            position: relative;
            z-index: 1;
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
        }}
        .doom-card {{
            background: rgba(10, 15, 22, {card_alpha:.2f});
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {pal["border"]};
            border-radius: 14px;
            padding: 16px 20px;
            box-shadow: 0 12px 30px -10px rgba(0, 0, 0, 0.78), 0 0 20px -10px {pal["glow"]};
            margin-bottom: 0.9rem;
        }}
        .doom-command-header {{
            background: linear-gradient(135deg, rgba(9, 14, 21, {min(0.95, card_alpha + 0.08):.2f}), rgba(13, 23, 30, {card_alpha:.2f}));
            backdrop-filter: blur(16px);
            border: 1px solid {pal["border"]};
            border-left: 4px solid {pal["primary"]};
            border-radius: 16px;
            padding: 18px 24px;
            margin-bottom: 1.1rem;
            box-shadow: 0 16px 36px -14px rgba(0, 0, 0, 0.85), 0 0 28px -12px {pal["glow"]};
        }}
        .doom-title {{
            margin: 0;
            font-size: clamp(1.25rem, 2.1vw, 1.65rem);
            font-weight: 700;
            letter-spacing: 0.02em;
            color: #F8FAFC;
        }}
        .doom-subtitle {{
            margin: 4px 0 10px 0;
            font-size: 0.92rem;
            color: #94A3B8;
        }}
        .doom-status-pill {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            background: {pal["badge_bg"]};
            color: {pal["badge_text"]};
            border: 1px solid {pal["border"]};
        }}
        .doom-filter-summary {{
            display: inline-block;
            margin-left: 10px;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.78rem;
            color: #CBD5E1;
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.24);
        }}
        .doom-kpi-card {{
            background: rgba(10, 15, 22, {card_alpha:.2f});
            backdrop-filter: blur(14px);
            border: 1px solid {pal["border"]};
            border-radius: 12px;
            padding: 13px 14px;
            box-shadow: 0 10px 24px -12px rgba(0, 0, 0, 0.82);
            height: 100%;
        }}
        .doom-kpi-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 6px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .doom-kpi-value {{
            font-size: clamp(1.12rem, 1.55vw, 1.50rem);
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
            white-space: nowrap;
        }}
        .doom-kpi-sub {{
            font-size: 0.74rem;
            color: {pal["accent"]};
            margin-top: 5px;
        }}
        .doom-section-title {{
            font-size: 1.0rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            color: #E2E8F0;
            margin: 0 0 8px 0;
        }}
        div[data-testid="stVegaLiteChart"],
        div[data-testid="stDeckGlJsonChart"],
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"] {{
            background: rgba(10, 15, 22, {card_alpha:.2f}) !important;
            backdrop-filter: blur(12px);
            border: 1px solid {pal["border"]};
            border-radius: 12px;
            padding: 10px;
        }}
        """.splitlines()
        if line.strip()
    ) + "\n</style>"

    return css_block, html_markup


def export_background_html(config: BackgroundConfig | None = None) -> str:
    """Export standalone HTML+CSS snippet for embedding the Doom + EV backdrop into external web apps."""
    cfg = config or DEFAULT_BACKGROUND_CONFIG
    css_block, html_markup = build_background_css_and_markup(cfg)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Doom + EV Power-Grid Background Layer</title>
  {css_block}
  <style>
    body {{ margin: 0; min-height: 100vh; background: #05080D; font-family: Inter, system-ui, sans-serif; }}
  </style>
</head>
<body>
  {html_markup}
</body>
</html>
"""


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def export_background_png(
    config: BackgroundConfig | None = None,
    width: int = 1600,
    height: int = 900,
) -> bytes:
    """Render and return PNG bytes for the procedural Doom + EV energy background layer."""
    cfg = config or DEFAULT_BACKGROUND_CONFIG
    pal = resolve_palette(cfg.mode)
    primary = _hex_to_rgb(pal["primary"])
    secondary = _hex_to_rgb(pal["secondary"])
    tertiary = _hex_to_rgb(pal["tertiary"])

    base = Image.new("RGBA", (width, height), (5, 8, 13, 255))

    # Optionally composite user-supplied Doctor Doom image underneath reactor glow
    if cfg.custom_image_source:
        src_path = Path(cfg.custom_image_source)
        if src_path.exists() and src_path.is_file():
            try:
                user_img = Image.open(src_path).convert("RGBA").resize((width, height))
                r, g, b, a = user_img.split()
                a = a.point(lambda px: int(px * max(0.0, min(0.85, cfg.image_opacity))))
                user_img = Image.merge("RGBA", (r, g, b, a))
                base = Image.alpha_composite(base, user_img)
            except Exception:
                pass

    # Reactor radial glow layer
    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer)
    cx, cy = int(width * 0.5), int(height * 0.38)
    for radius, alpha in ((int(height * 0.52), 45), (int(height * 0.30), 60), (int(height * 0.14), 75)):
        glow_draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(*primary, alpha),
        )
    glow_draw.ellipse(
        [int(width * 0.68), int(height * 0.05), int(width * 0.98), int(height * 0.48)],
        fill=(*secondary, 42),
    )
    glow_draw.ellipse(
        [int(width * 0.02), int(height * 0.56), int(width * 0.34), int(height * 0.96)],
        fill=(*tertiary, 42),
    )
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=60))
    base = Image.alpha_composite(base, glow_layer)

    # EV power-grid traces & hex reactor frame
    grid_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid_layer)
    grid_alpha = int(max(20, min(200, cfg.grid_opacity * 175)))
    step = 80
    for x in range(0, width + 1, step):
        draw.line([(x, 0), (x, height)], fill=(*primary, int(grid_alpha * 0.35)), width=1)
    for y in range(0, height + 1, step):
        draw.line([(0, y), (width, y)], fill=(*primary, int(grid_alpha * 0.35)), width=1)

    # Hex core outline
    hex_r = int(min(width, height) * 0.22)
    hex_pts = [
        (cx + int(hex_r * math.cos(math.radians(60 * k - 30))), cy + int(hex_r * math.sin(math.radians(60 * k - 30))))
        for k in range(6)
    ]
    draw.polygon(hex_pts, outline=(*primary, int(grid_alpha * 0.85)), width=2)

    # Power bus paths & relay nodes
    bus_paths = [
        ([(int(width * 0.04), int(height * 0.21)), (int(width * 0.21), int(height * 0.21)), (int(width * 0.29), int(height * 0.34)), (cx, cy)], primary),
        ([(int(width * 0.96), int(height * 0.23)), (int(width * 0.78), int(height * 0.23)), (int(width * 0.69), int(height * 0.38)), (cx, cy)], secondary),
        ([(int(width * 0.06), int(height * 0.81)), (int(width * 0.26), int(height * 0.81)), (int(width * 0.35), int(height * 0.65)), (cx, cy + hex_r)], tertiary),
        ([(int(width * 0.94), int(height * 0.82)), (int(width * 0.74), int(height * 0.82)), (int(width * 0.66), int(height * 0.67)), (cx, cy + hex_r)], primary),
    ]
    for pts, col in bus_paths:
        draw.line(pts, fill=(*col, grid_alpha), width=2)
        for px, py in pts[1:-1]:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(*col, min(255, grid_alpha + 60)))

    base = Image.alpha_composite(base, grid_layer)
    buf = io.BytesIO()
    base.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
