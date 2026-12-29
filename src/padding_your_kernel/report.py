"""Offline HTML rendering. No solver inputs are read from the report."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path


def _integrity(script):
    return "sha256-" + b64encode(sha256(script.encode("utf-8")).digest()).decode(
        "ascii"
    )


def document(records, *, overview=None):
    """Embed inert JSON and local UI assets. No network or external scripts."""
    from .server import WEB, exact_json

    if not records:
        raise ValueError("no evidence records")
    js = (WEB / "evidence.js").read_text(encoding="utf-8") + "\nstartReview();\n"
    if overview is not None:
        js = (WEB / "overview.js").read_text(encoding="utf-8") + "\n" + js
    css = (WEB / "evidence.css").read_text(encoding="utf-8")
    # JSON is not executable. Escape every '<', including any end tag
    # in a user-supplied description or receipt.
    payload = exact_json(records)
    aggregate = (
        f'<script id="ev-aggregate" type="application/json">{exact_json(overview)}</script>'
        if overview is not None
        else ""
    )
    directive = (
        "default-src 'none'; connect-src 'none'; base-uri 'none'; "
        "form-action 'none'; script-src '" + _integrity(js) + "'; "
        "style-src '" + _integrity(css) + "'"
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{directive}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>行尾补量与四层证据 · Padding your kernel</title>
<style>{css}</style>
</head>
<body class="ev-reader ev-sheet">
<a class="ev-skip" href="#ev-page">跳到报告 / Skip to report</a>
<header class="ev-mast"><div class="ev-bar">
  <div class="ev-brand"><h1 id="ev-title">行尾补量与四层证据</h1><p id="ev-info"></p></div>
  <button type="button" hidden id="ev-home">总览</button>
  <button type="button" id="ev-locale">English</button>
  <button type="button" id="ev-print">打印</button>
  <button type="button" id="ev-save">下载记录</button>
</div></header>
<main class="ev-layout" id="ev-main">
  <aside class="ev-menu" id="ev-aside" hidden>
    <label for="ev-find" id="ev-find-label">查找算子</label>
    <input id="ev-find" type="search" autocomplete="off">
    <label for="ev-filter" id="ev-filter-label">范围</label>
    <select id="ev-filter"></select>
    <label for="ev-picker" id="ev-pick-label">记录</label>
    <select id="ev-picker"></select>
    <output id="ev-count" class="ev-count"></output>
    <div id="ev-items"></div>
  </aside>
  <article id="ev-page" tabindex="-1" aria-live="polite"></article>
</main>
<noscript>请启用 JavaScript 查看本地记录。Enable JavaScript for this local report.</noscript>
{aggregate}<script id="ev-records" type="application/json">{payload}</script>
<script type="module">{js}</script>
</body>
</html>
"""


def write(path, result, *, name=None):
    """Export one audit or one diagnosis. Keep existing files intact."""
    path = Path(path)
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("please choose an .html file")
    if "identity" in result:
        identity = result["identity"]
        item = dict(name=identity["name"], pad=identity["pad"], diagnosis=result)
        if "selection" in result and "excluded" not in result["request_binding"]:
            item["selection"] = result["selection"]
            item["diagnosis"] = {k: v for k, v in result.items() if k != "selection"}
    else:
        matrix = (result.get("access_input") or {}).get("matrix", {})
        if result["pad"] is not None and "comparisons" not in result:
            raise ValueError("an HTML selection report requires an audit")
        item = dict(
            name=name or matrix.get("name") or "A",
            pad=result["pad"],
            selection=result if result["pad"] is not None else None,
        )
    content = document([dict(scope="local", **item)])
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)
