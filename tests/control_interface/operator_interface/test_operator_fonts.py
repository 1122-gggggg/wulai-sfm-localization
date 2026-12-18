"""Unit tests for cross-platform and cross-distro CJK UI font helpers."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import operator_fonts


def test_resolve_pil_ui_font_path_respects_env_override(tmp_path: Path, monkeypatch) -> None:
    custom = tmp_path / "CustomTC.ttf"
    custom.write_bytes(b"ttf")
    monkeypatch.setenv("SFM_UI_FONT_PATH", str(custom))

    assert operator_fonts.resolve_pil_ui_font_path() == custom


def test_resolve_pil_ui_font_path_supports_windows_and_macos(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SFM_UI_FONT_PATH", raising=False)
    win_font = tmp_path / "msjh.ttc"
    win_font.write_bytes(b"ttc")
    mac_font = tmp_path / "PingFang.ttc"
    mac_font.write_bytes(b"ttc")

    monkeypatch.setattr(operator_fonts.sys, "platform", "win32")
    monkeypatch.setitem(operator_fonts._WINDOWS_PIL_FONT_CANDIDATES, False, (win_font,))
    assert operator_fonts.resolve_pil_ui_font_path(bold=False) == win_font

    monkeypatch.setattr(operator_fonts.sys, "platform", "darwin")
    monkeypatch.setitem(operator_fonts._MACOS_PIL_FONT_CANDIDATES, True, (mac_font,))
    assert operator_fonts.resolve_pil_ui_font_path(bold=True) == mac_font


def test_resolve_pil_ui_font_path_falls_back_to_fc_match_on_linux(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("SFM_UI_FONT_PATH", raising=False)
    monkeypatch.setattr(operator_fonts.sys, "platform", "linux")
    monkeypatch.setitem(
        operator_fonts._LINUX_PIL_FONT_CANDIDATES,
        False,
        (tmp_path / "missing-font.ttc",),
    )
    distro_font = tmp_path / "SourceHanSansTC-Regular.otf"
    distro_font.write_bytes(b"otf")
    monkeypatch.setattr(
        operator_fonts,
        "_fc_match_font_path",
        lambda pattern: distro_font if "zh-tw" in pattern else None,
    )

    assert operator_fonts.resolve_pil_ui_font_path(bold=False) == distro_font


def test_pil_ui_font_falls_back_to_default_when_no_font_installed(
    monkeypatch,
) -> None:
    operator_fonts._PIL_UI_FONT_CACHE.clear()
    sentinel = object()
    monkeypatch.setattr(operator_fonts, "resolve_pil_ui_font_path", lambda bold=False: None)
    monkeypatch.setattr(operator_fonts.ImageFont, "load_default", lambda: sentinel)

    font = operator_fonts.pil_ui_font(12, bold=True)

    assert font is sentinel
    assert operator_fonts.pil_ui_font(12, bold=True) is sentinel
    operator_fonts._PIL_UI_FONT_CACHE.clear()


class _FakeTkFontInstance:
    def __init__(self, actual_map: dict[str, str], **kwargs) -> None:
        self.kwargs = dict(kwargs)
        self.name = kwargs.get("name", "unnamed")
        self.family = kwargs.get("family", "")
        self.delete_font = not kwargs.get("exists", False)
        self._actual_map = actual_map

    def actual(self) -> dict[str, str]:
        if "family" in self._actual_map:
            return {"family": self._actual_map["family"]}
        return {"family": self._actual_map.get(self.family, self.family)}

    def configure(self, **kwargs) -> None:
        self.kwargs.update(kwargs)
        if "family" in kwargs:
            self.family = kwargs["family"]


def _patch_fake_tkfont(
    monkeypatch: pytest.MonkeyPatch,
    *,
    families: list[str],
    actual_map: dict[str, str],
    builtin_names: list[str] | None = None,
):
    created: dict[str, _FakeTkFontInstance] = {}
    for name in builtin_names or []:
        created[name] = _FakeTkFontInstance(actual_map, name=name, exists=True, family="fixed")

    def fake_families(_widget=None):
        return list(families)

    def fake_names(root=None):
        return tuple(created.keys())

    def fake_nametofont(name, root=None):
        return created[name]

    def fake_font(**kwargs):
        inst = _FakeTkFontInstance(actual_map, **kwargs)
        if "name" in kwargs:
            created[kwargs["name"]] = inst
        return inst

    tkfont_mod = SimpleNamespace(
        families=fake_families,
        names=fake_names,
        nametofont=fake_nametofont,
        Font=fake_font,
    )
    tk_mod = SimpleNamespace(font=tkfont_mod)
    monkeypatch.setitem(sys.modules, "tkinter", tk_mod)
    monkeypatch.setitem(sys.modules, "tkinter.font", tkfont_mod)
    return created


class _FakeWidget:
    def __init__(self, *, windowingsystem: str = "x11", fontsystem: str = "xft") -> None:
        self.options: dict[str, str] = {}
        self._windowingsystem = windowingsystem
        self._fontsystem = fontsystem
        self.tk = SimpleNamespace(call=self._tk_call)

    def _tk_call(self, *args):
        if args == ("tk", "windowingsystem"):
            return self._windowingsystem
        if args == ("tk::pkgconfig", "get", "fontsystem"):
            return self._fontsystem
        return ""

    def winfo_toplevel(self):
        return self

    def option_add(self, pattern: str, value: str) -> None:
        self.options[pattern] = value


def test_resolve_tk_ui_font_family_skips_fixed_and_picks_xft_cjk(monkeypatch) -> None:
    monkeypatch.delenv("SFM_UI_FONT_FAMILY", raising=False)
    monkeypatch.setattr(operator_fonts, "ensure_x11_cjk_fonts", lambda _w: False)
    _patch_fake_tkfont(
        monkeypatch,
        families=["fixed", "Noto Sans CJK TC", "DejaVu Sans"],
        actual_map={
            "Noto Sans CJK TC": "Noto Sans CJK TC",
            "DejaVu Sans": "DejaVu Sans",
        },
    )

    widget = _FakeWidget(windowingsystem="x11", fontsystem="xft")
    assert operator_fonts.resolve_tk_ui_font_family(widget) == "Noto Sans CJK TC"


def test_resolve_tk_ui_font_family_uses_latin_primary_on_x11_core_and_skips_broken(
    monkeypatch,
) -> None:
    monkeypatch.delenv("SFM_UI_FONT_FAMILY", raising=False)
    monkeypatch.setattr(operator_fonts.sys, "platform", "linux")
    monkeypatch.setattr(operator_fonts, "ensure_x11_cjk_fonts", lambda _w: True)
    _patch_fake_tkfont(
        monkeypatch,
        families=["fixed", "droid sans fallback", "dejavu sans", "nimbus sans l"],
        actual_map={
            "dejavu sans": "fixed",  # simulates missing/broken XLFD
            "nimbus sans l": "nimbus sans l",
        },
    )

    widget = _FakeWidget(windowingsystem="x11", fontsystem="x11")
    assert operator_fonts.resolve_tk_ui_font_family(widget) == "nimbus sans l"


def test_configure_tk_ui_fonts_creates_persistent_named_fonts(monkeypatch) -> None:
    monkeypatch.setenv("SFM_UI_FONT_FAMILY", "PingFang TC")
    monkeypatch.setattr(operator_fonts, "ensure_x11_cjk_fonts", lambda _w: False)
    created = _patch_fake_tkfont(
        monkeypatch,
        families=["PingFang TC", "Helvetica"],
        actual_map={"PingFang TC": "PingFang TC"},
        builtin_names=["TkDefaultFont", "TkMenuFont"],
    )

    root = _FakeWidget(windowingsystem="aqua", fontsystem="aqua")
    family = operator_fonts.configure_tk_ui_fonts(root)

    assert family == "PingFang TC"
    assert created["TkDefaultFont"].family == "PingFang TC"
    assert created["TkMenuFont"].family == "PingFang TC"
    assert created[operator_fonts.FONT_BODY].family == "PingFang TC"
    assert created[operator_fonts.FONT_BODY].delete_font is False
    assert created[operator_fonts.FONT_BRAND].kwargs["size"] == 15
    assert root.options["*Font"] == operator_fonts.FONT_BODY
    assert root.options["*Dialog.msg.font"] == operator_fonts.FONT_BODY
    assert operator_fonts.ensure_operator_fonts(root) == "PingFang TC"


def test_ensure_operator_fonts_tolerates_mock_widgets() -> None:
    assert operator_fonts.ensure_operator_fonts(object()) == operator_fonts.FONT_FAMILY
