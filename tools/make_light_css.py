"""
Generate web/light.css: the LIGHT colour scheme, derived from the dark one.

For every CSS rule that sets a colour (in style.css, responsive.css,
simple.css, ucal.css and the <style> block in index.html) a light version is
written, active only under <html class="light-theme"> (theme.js toggles it).
Dark mode is untouched. Re-run after changing colours in the dark styles:

    python3 tools/make_light_css.py

Colour mapping:
  - greys and slate/navy tints (backgrounds, borders, text): lightness flipped
    and mapped onto a warm paper / sand / ink-brown palette (see warm_paper),
    not plain inversion; the red accent stays
  - dark tinted backgrounds (e.g. dark red/green panels): become pale tints
  - pale coloured text (e.g. light orange on dark): becomes a darker shade
  - strong colours (red accent, green, orange): kept; bright ones darkened a
    little so they stay readable on white
  - shadows stay dark (just lighter); coloured glows are toned down
"""
import colorsys
import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
SOURCES = ["style.css", "responsive.css", "simple.css", "ucal.css"]
OUT = WEB / "light.css"
SCOPE = "html.light-theme"

NAMED = {"white": (255, 255, 255), "black": (0, 0, 0)}
COLOR_RE = re.compile(
    r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b"
    r"|rgba?\(\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+\s*(?:,\s*[\d.]+%?\s*)?\)"
    r"|\b(?:white|black)\b"
)


def parse_color(tok):
    t = tok.lower()
    if t in NAMED:
        return (*NAMED[t], 1.0)
    if t.startswith("#"):
        h = t[1:]
        if len(h) in (3, 4):
            h = "".join(c * 2 for c in h)
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        a = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
        return (r, g, b, a)
    nums = re.findall(r"[\d.]+%?", t)
    r, g, b = (float(n) for n in nums[:3])
    a = 1.0
    if len(nums) > 3:
        a = float(nums[3].rstrip("%")) / (100.0 if nums[3].endswith("%") else 1.0)
    return (r, g, b, a)


def fmt(r, g, b, a):
    r, g, b = (int(round(max(0, min(255, v)))) for v in (r, g, b))
    if a >= 0.999:
        return f"#{r:02x}{g:02x}{b:02x}"
    return f"rgba({r}, {g}, {b}, {round(a, 3)})"


def warm_paper(l2):
    """Light palette: warm cream paper surfaces, sand borders, ink-brown text,
    instead of plain inverted greys. Returns (hue, lightness, saturation)."""
    if l2 >= 0.80:
        return (0.095, l2, 0.45)      # cream / paper surfaces
    if l2 >= 0.55:
        return (0.085, l2, 0.22)      # sand borders, muted fills
    return (0.065, l2, 0.22)          # ink-brown text and dark buttons


def light_color(tok, prop):
    r, g, b, a = parse_color(tok)
    h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    neutral = s < 0.12 or (max(r, g, b) - min(r, g, b)) <= 24

    if "shadow" in prop:
        if neutral:
            # dark shadows stay dark (softer); white glows become soft shadows
            return fmt(0, 0, 0, a * (0.35 if l < 0.5 else 0.25))
        return fmt(r, g, b, a * 0.6)               # coloured glow: toned down

    # Dark slate / navy tints (the dark theme's blue-greys) are neutrals too
    slate = 0.5 <= h <= 0.72 and ((s < 0.6 and l < 0.45) or (s < 0.4 and l < 0.75))
    if neutral or slate:
        l2 = 1.0 - l
        if l2 < 0.10:
            l2 = 0.08                              # text: near-black, not pure black
        r2, g2, b2 = colorsys.hls_to_rgb(*warm_paper(l2))
    elif l < 0.30:
        r2, g2, b2 = colorsys.hls_to_rgb(h, 1.0 - l * 0.6, s * 0.75)   # dark tint -> pale tint
    elif l > 0.72:
        r2, g2, b2 = colorsys.hls_to_rgb(h, 1.0 - l + 0.08, min(1.0, s * 1.05))  # pale -> deeper
    elif l > 0.52:
        r2, g2, b2 = colorsys.hls_to_rgb(h, l - 0.12, s)   # bright -> a bit darker
    else:
        return fmt(r, g, b, a)                     # strong mid colours (accent): keep
    return fmt(r2 * 255, g2 * 255, b2 * 255, a)


def strip_comments(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def split_top(text, sep):
    """Split on sep outside parentheses."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def scope_selector(sel):
    sel = sel.strip()
    if not sel:
        return sel
    if sel.startswith(":root"):
        return SCOPE + sel[len(":root"):]
    if re.match(r"html\b", sel):
        return SCOPE + sel[len("html"):]
    return f"{SCOPE} {sel}"


# Text on these stays white: their (red) background is set in another rule
KEEP_TEXT_SELECTORS = re.compile(r"\.held\b|button\.busy|button:active")
STRONG_BG = re.compile(r"var\(--(accent|accent-bright|red|green|orange)\)")


def strong_background(body):
    """Does this rule give the element a strong colour (red/green button)?"""
    for decl in split_top(body, ";"):
        if ":" not in decl:
            continue
        prop, value = (x.strip() for x in decl.split(":", 1))
        if not prop.lower().startswith("background"):
            continue
        if STRONG_BG.search(value):
            return True
        for m in COLOR_RE.finditer(value):
            r, g, b, a = parse_color(m.group(0))
            h, l, sat = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
            if sat > 0.5 and 0.3 <= l <= 0.65 and a > 0.6:
                return True
    return False


def convert_decls(body, selector=""):
    out = []
    keep_text = strong_background(body) or bool(KEEP_TEXT_SELECTORS.search(selector))
    for decl in split_top(body, ";"):
        if ":" not in decl:
            continue
        prop, value = decl.split(":", 1)
        prop, value = prop.strip().lower(), value.strip()
        if prop == "color-scheme":
            out.append("color-scheme: light")
            continue
        if not COLOR_RE.search(value):
            continue
        if keep_text and prop == "color":
            continue                               # white on a red/green button: stays as it is
        new = COLOR_RE.sub(lambda m: light_color(m.group(0), prop), value)
        out.append(f"{prop}: {new}")
    return out


def parse_block(css, i=0):
    """Return (list of items, index after the block). Items are
    ("rule", selectors, decls) or ("at", prelude, items)."""
    items = []
    n = len(css)
    while i < n:
        j = css.find("{", i)
        close = css.find("}", i)
        if close != -1 and (j == -1 or close < j):
            return items, close + 1                 # end of the enclosing block
        if j == -1:
            break
        prelude = css[i:j].strip()
        if prelude.startswith("@"):
            if prelude.startswith(("@media", "@supports")):
                inner, i = parse_block(css, j + 1)
                items.append(("at", prelude, inner))
            else:                                    # @keyframes, @font-face...: skip
                depth, k = 1, j + 1
                while k < n and depth:
                    depth += {"{": 1, "}": -1}.get(css[k], 0)
                    k += 1
                i = k
            continue
        end = css.find("}", j)
        items.append(("rule", prelude, css[j + 1:end]))
        i = end + 1
    return items, i


def emit(items, indent=""):
    lines = []
    for kind, head, body in items:
        if kind == "at":
            inner = emit(body, indent + "  ")
            if inner:
                lines.append(f"{indent}{head} {{")
                lines += inner
                lines.append(f"{indent}}}")
            continue
        decls = convert_decls(body, head)
        if not decls:
            continue
        sels = ",\n".join(indent + scope_selector(s) for s in split_top(head, ",") if s.strip())
        lines.append(sels + " {")
        lines += [f"{indent}  {d};" for d in decls]
        lines.append(f"{indent}}}")
    return lines


def main():
    chunks = []
    for name in SOURCES:
        chunks.append((name, (WEB / name).read_text(encoding="utf-8")))
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for k, m in enumerate(re.finditer(r"<style>(.*?)</style>", html, flags=re.S)):
        chunks.append((f"index.html <style> #{k + 1}", m.group(1)))
    # The 3D arm panel injects its CSS from a template string in arm-visual.js
    arm = (WEB / "arm-visual.js").read_text(encoding="utf-8")
    m = re.search(r"style\.textContent = `(.*?)`;", arm, flags=re.S)
    if m:
        chunks.append(("arm-visual.js (arm panel)", m.group(1)))

    out = ["/* light.css - GENERATED by tools/make_light_css.py from the dark styles.",
           "   Do not edit by hand: change the dark CSS and re-run the script. */", ""]
    count = 0
    for name, css in chunks:
        items, _ = parse_block(strip_comments(css))
        lines = emit(items)
        if lines:
            out.append(f"/* ---- from {name} ---- */")
            out += lines
            out.append("")
            count += sum(1 for ln in lines if ln.rstrip().endswith("{"))
    OUT.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {OUT.relative_to(WEB.parent)} ({count} blocks)")


if __name__ == "__main__":
    main()
