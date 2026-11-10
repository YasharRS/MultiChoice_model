"""Save a browser view of the same snapshot used by the live terminal."""
from html import escape
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from rich.console import Console

from tools.research_dashboard import build_dashboard


def export_html(value, path, *, refresh_seconds=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    console = Console(file=StringIO(), record=True, force_terminal=True, color_system="truecolor",
                      width=148, height=52, highlight=False, safe_box=True)
    console.print(build_dashboard(value, width=148, height=52, overview=True))
    stamp = value["updated_at"].astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    refresh = ""
    note = "Saved status snapshot. Open Kaggle Live Dashboard on the desktop for live updates."
    if refresh_seconds is not None:
        interval = max(1, round(refresh_seconds))
        refresh = f'<meta http-equiv="refresh" content="{interval}">'
        note = f"Refreshes every {interval} seconds while Kaggle Live Dashboard is open."
    template = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
""" + refresh + """
<title>SNN to Wang | Kaggle research portal</title>
<style>
{stylesheet}
body {{margin:0;background:#121822;color:#e9eef5;font-family:system-ui,sans-serif}}
main {{max-width:100rem;margin:auto;padding:1.25rem}}
h1 {{font-size:1.4rem;margin:0 0 .4rem}}
p {{margin:.2rem 0 1rem;color:#b4c2d6}}
pre {{overflow:auto;padding:.75rem;background:{background};color:{foreground}}}
</style></head><body><main>
<h1>SNN → Wang research portal</h1><p>Last read: <time>""" + escape(stamp) + "</time> · " + note + """</p>
<pre><code>{code}</code></pre></main></body></html>
"""
    html = console.export_html(code_format=template)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=path.stem + "-", suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(html)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
