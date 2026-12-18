"""Cross-platform and cross-distro CJK font resolution for Tk and Pillow."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import ImageFont

FONT_FAMILY = "Sans"
FONT_BODY = "OperatorBodyFont"
FONT_SMALL = "OperatorSmallFont"
FONT_BOLD = "OperatorBoldFont"
FONT_SMALL_BOLD = "OperatorSmallBoldFont"
FONT_TITLE = "OperatorTitleFont"
FONT_DISPLAY = "OperatorDisplayFont"
FONT_BRAND = "OperatorBrandFont"

_NAMED_FONT_SPECS: dict[str, tuple[int, str]] = {
    FONT_BODY: (11, "normal"),
    FONT_SMALL: (10, "normal"),
    FONT_BOLD: (11, "bold"),
    FONT_SMALL_BOLD: (10, "bold"),
    FONT_TITLE: (12, "bold"),
    FONT_DISPLAY: (14, "bold"),
    FONT_BRAND: (15, "bold"),
}

_BUILTIN_TK_FONT_SPECS: dict[str, tuple[int, str]] = {
    "TkDefaultFont": (11, "normal"),
    "TkTextFont": (11, "normal"),
    "TkMenuFont": (11, "normal"),
    "TkCaptionFont": (11, "bold"),
    "TkTooltipFont": (10, "normal"),
    "TkIconFont": (10, "normal"),
    "TkHeadingFont": (11, "bold"),
}

_TK_FAMILY_CANDIDATES: tuple[str, ...] = (
    "Noto Sans CJK TC",
    "Noto Sans TC",
    "Source Han Sans TC",
    "Microsoft JhengHei UI",
    "Microsoft JhengHei",
    "PingFang TC",
    "Heiti TC",
    "WenQuanYi Micro Hei",
    "AR PL UMing TW",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "DejaVu Sans",
    "Liberation Sans",
    "Nimbus Sans L",
    "Helvetica",
)

# Non-Xft core X11 picks one primary Latin font and falls back per-glyph to the
# iso10646-1 CJK fonts registered by ensure_x11_cjk_fonts(). Avoiding fallback-
# only TTFs as the primary X11 family prevents ASCII text from remapping to Greek.
_TK_X11_CORE_FAMILY_CANDIDATES: tuple[str, ...] = (
    "DejaVu Sans",
    "Liberation Sans",
    "Nimbus Sans L",
    "Helvetica",
)

_LINUX_PIL_FONT_CANDIDATES: dict[bool, tuple[Path, ...]] = {
    False: (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansTC-Regular.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansTC-Regular.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
    ),
    True: (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansTC-Bold.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansTC-Bold.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
    ),
}

_WINDOWS_PIL_FONT_CANDIDATES: dict[bool, tuple[Path, ...]] = {
    False: (
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\mingliu.ttc"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
    ),
    True: (
        Path(r"C:\Windows\Fonts\msjhbd.ttc"),
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
    ),
}

_MACOS_PIL_FONT_CANDIDATES: dict[bool, tuple[Path, ...]] = {
    False: (
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
    ),
    True: (
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
    ),
}

_X11_XLFD_ENTRIES: tuple[tuple[str, str, str], ...] = (
    (
        "DroidSansFallbackFull.ttf",
        "-misc-droid sans fallback-medium-r-normal--0-0-0-0-p-0-iso10646-1",
        "-misc-droid sans fallback-bold-r-normal--0-0-0-0-p-0-iso10646-1",
    ),
    (
        "NotoSansTC-Regular.otf",
        "-adobe-noto sans tc-medium-r-normal--0-0-0-0-p-0-iso10646-1",
        "-adobe-noto sans tc-bold-r-normal--0-0-0-0-p-0-iso10646-1",
    ),
    (
        "wqy-microhei.ttc",
        "-wenquanyi-wenquanyi micro hei-medium-r-normal--0-0-0-0-p-0-iso10646-1",
        "-wenquanyi-wenquanyi micro hei-bold-r-normal--0-0-0-0-p-0-iso10646-1",
    ),
    (
        "NotoSansCJK-Regular.ttc",
        "-adobe-noto sans cjk tc-medium-r-normal--0-0-0-0-p-0-iso10646-1",
        "-adobe-noto sans cjk tc-bold-r-normal--0-0-0-0-p-0-iso10646-1",
    ),
)

_PIL_UI_FONT_CACHE: dict[tuple[int, bool], ImageFont.ImageFont | ImageFont.FreeTypeFont] = {}
_X11_STAGE_DIR = Path.home() / ".cache" / "wulai_sfm_x11_fonts"
_X11_FONTS_REGISTERED = False


def _fc_match_font_path(pattern: str) -> Path | None:
    fc_match = shutil.which("fc-match")
    if not fc_match:
        return None
    try:
        proc = subprocess.run(
            [fc_match, "-f", "%{file}\n", pattern],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        candidate = Path(line.strip())
        if candidate.is_file():
            return candidate
    return None


def _platform_pil_candidates(*, bold: bool) -> tuple[Path, ...]:
    if sys.platform.startswith("win"):
        return _WINDOWS_PIL_FONT_CANDIDATES[bold]
    if sys.platform == "darwin":
        return _MACOS_PIL_FONT_CANDIDATES[bold]
    return _LINUX_PIL_FONT_CANDIDATES[bold]


def resolve_pil_ui_font_path(*, bold: bool = False) -> Path | None:
    """Return an installed offline font path that renders Traditional Chinese."""
    env_override = os.environ.get("SFM_UI_FONT_PATH", "").strip()
    if env_override:
        override_path = Path(env_override).expanduser()
        if override_path.is_file():
            return override_path

    is_bold = bool(bold)
    for path in _platform_pil_candidates(bold=is_bold):
        if path.is_file():
            return path

    if sys.platform.startswith("linux"):
        weight_hint = ":weight=bold" if is_bold else ""
        for pattern in (
            f"Noto Sans CJK TC{weight_hint}",
            f"Noto Sans TC{weight_hint}",
            f"sans-serif:lang=zh-tw{weight_hint}",
            f"sans-serif:lang=zh{weight_hint}",
        ):
            matched = _fc_match_font_path(pattern)
            if matched is not None:
                return matched
    return None


def pil_ui_font(
    size: int = 13, *, bold: bool = False
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load and cache a Pillow font capable of rendering Traditional Chinese."""
    key = (max(8, int(size)), bool(bold))
    cached = _PIL_UI_FONT_CACHE.get(key)
    if cached is not None:
        return cached
    path = resolve_pil_ui_font_path(bold=bold)
    if path is not None:
        try:
            font: ImageFont.ImageFont | ImageFont.FreeTypeFont = ImageFont.truetype(
                str(path), key[0]
            )
            _PIL_UI_FONT_CACHE[key] = font
            return font
        except OSError:
            pass
    fallback = ImageFont.load_default()
    _PIL_UI_FONT_CACHE[key] = fallback
    return fallback


def _discover_x11_font_sources() -> list[tuple[Path, str, str]]:
    sources: list[tuple[Path, str, str]] = []
    search_dirs = (
        Path("/usr/share/fonts/truetype/droid"),
        Path("/usr/share/fonts/opentype/noto"),
        Path("/usr/share/fonts/noto-cjk"),
        Path("/usr/share/fonts/google-noto-cjk"),
        Path("/usr/share/fonts/truetype/wqy"),
        Path("/usr/share/fonts/wenquanyi/wqy-microhei"),
    )
    for filename, regular_xlfd, bold_xlfd in _X11_XLFD_ENTRIES:
        for directory in search_dirs:
            candidate = directory / filename
            if candidate.is_file():
                sources.append((candidate, regular_xlfd, bold_xlfd))
                break
    if not sources:
        matched = resolve_pil_ui_font_path(bold=False)
        if matched is not None and matched.suffix.lower() in {".ttf", ".otf", ".ttc"}:
            sources.append(
                (
                    matched,
                    "-misc-wulai ui cjk-medium-r-normal--0-0-0-0-p-0-iso10646-1",
                    "-misc-wulai ui cjk-bold-r-normal--0-0-0-0-p-0-iso10646-1",
                )
            )
    return sources


def _is_x11_core_fontsystem(widget: Any) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        windowing = str(widget.tk.call("tk", "windowingsystem"))
        fontsystem = str(widget.tk.call("tk::pkgconfig", "get", "fontsystem"))
    except Exception:
        return False
    return windowing == "x11" and fontsystem == "x11"


def ensure_x11_cjk_fonts(widget: Any) -> bool:
    """Register local CJK scalable fonts on X11 when Tk is built without Xft."""
    global _X11_FONTS_REGISTERED
    if _X11_FONTS_REGISTERED or not _is_x11_core_fontsystem(widget):
        return _X11_FONTS_REGISTERED

    xset_bin = shutil.which("xset")
    if not xset_bin:
        return False
    sources = _discover_x11_font_sources()
    if not sources:
        return False

    try:
        _X11_STAGE_DIR.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for source_path, regular_xlfd, bold_xlfd in sources:
            staged = _X11_STAGE_DIR / source_path.name
            if not staged.exists():
                try:
                    staged.symlink_to(source_path)
                except OSError:
                    shutil.copy2(source_path, staged)
            lines.append(f"{staged.name} {regular_xlfd}")
            lines.append(f"{staged.name} {bold_xlfd}")

        fonts_dir_text = f"{len(lines)}\n" + "\n".join(lines) + "\n"
        (_X11_STAGE_DIR / "fonts.scale").write_text(fonts_dir_text, encoding="utf-8")
        (_X11_STAGE_DIR / "fonts.dir").write_text(fonts_dir_text, encoding="utf-8")

        stage_str = str(_X11_STAGE_DIR)
        query = subprocess.run(
            [xset_bin, "q"], capture_output=True, text=True, timeout=2.0, check=False
        )
        if stage_str not in query.stdout:
            subprocess.run(
                [xset_bin, "+fp", stage_str],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        subprocess.run(
            [xset_bin, "fp", "rehash"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        _X11_FONTS_REGISTERED = True
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _tk_family_renders_cleanly(tkfont_mod: Any, widget: Any, family: str) -> bool:
    try:
        probe = tkfont_mod.Font(root=widget, family=family, size=11)
        actual_family = str(probe.actual().get("family", "")).strip()
    except Exception:
        return False
    if not actual_family:
        return False
    # Tk core X11 falls back to bitmap "fixed" for unknown or broken scalable families.
    if actual_family.casefold() == "fixed" and family.casefold() != "fixed":
        return False
    return True


def resolve_tk_ui_font_family(widget: Any) -> str:
    """Resolve the best available Tk font family on the active display."""
    ensure_x11_cjk_fonts(widget)
    try:
        from tkinter import font as tkfont

        available = list(tkfont.families(widget))
    except Exception:
        return "TkDefaultFont"

    by_casefold: dict[str, str] = {}
    for raw in available:
        name = str(raw).strip()
        if name and name.casefold() not in by_casefold:
            by_casefold[name.casefold()] = name

    candidates: list[str] = []
    env_family = os.environ.get("SFM_UI_FONT_FAMILY", "").strip()
    if env_family:
        candidates.append(env_family)
    if _is_x11_core_fontsystem(widget):
        candidates.extend(_TK_X11_CORE_FAMILY_CANDIDATES)
    else:
        candidates.extend(_TK_FAMILY_CANDIDATES)

    for candidate in candidates:
        matched = by_casefold.get(candidate.casefold())
        if matched and _tk_family_renders_cleanly(tkfont, widget, matched):
            return matched

    return "TkDefaultFont"


def _set_named_font(
    tkfont_mod: Any,
    root: Any,
    existing_names: set[str],
    name: str,
    family: str | None,
    size: int,
    weight: str,
) -> None:
    kwargs: dict[str, Any] = {"size": size, "weight": weight}
    if family:
        kwargs["family"] = family
    if name in existing_names:
        font_obj = tkfont_mod.nametofont(name, root=root)
        font_obj.configure(**kwargs)
    else:
        font_obj = tkfont_mod.Font(root=root, name=name, **kwargs)
        # Keep the Tcl named font alive after this temporary wrapper is GC'd.
        font_obj.delete_font = False


def configure_tk_ui_fonts(root: Any) -> str:
    """Configure Tk built-in and operator named fonts for readable cross-platform UI."""
    family = resolve_tk_ui_font_family(root)
    try:
        from tkinter import font as tkfont

        existing = set(tkfont.names(root=root))
        resolved_family: str | None = family
        if family == "TkDefaultFont":
            default_actual = ""
            if "TkDefaultFont" in existing:
                default_actual = str(
                    tkfont.nametofont("TkDefaultFont", root=root).actual().get("family", "")
                ).strip()
            resolved_family = default_actual or None

        if resolved_family is not None:
            for name, (size, weight) in _BUILTIN_TK_FONT_SPECS.items():
                if name in existing:
                    _set_named_font(tkfont, root, existing, name, resolved_family, size, weight)
        for name, (size, weight) in _NAMED_FONT_SPECS.items():
            _set_named_font(tkfont, root, existing, name, resolved_family, size, weight)

        if hasattr(root, "option_add"):
            root.option_add("*Font", FONT_BODY)
            root.option_add("*Dialog.msg.font", FONT_BODY)
    except Exception:
        return family
    return family


def ensure_operator_fonts(widget: Any) -> str:
    """Ensure operator named fonts exist on widget's Tk interpreter if needed."""
    try:
        from tkinter import font as tkfont

        root = widget.winfo_toplevel() if hasattr(widget, "winfo_toplevel") else widget
        existing = set(tkfont.names(root=root))
        if FONT_BODY in existing:
            return str(tkfont.nametofont(FONT_BODY, root=root).actual().get("family", FONT_FAMILY))
        return configure_tk_ui_fonts(root)
    except Exception:
        return FONT_FAMILY
