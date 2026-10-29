"""Package a local, self-contained gallery of verified Wang figures and GIFs."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if __package__:
    from .wang_visual_data import PilotData, sha256
else:
    from wang_visual_data import PilotData, sha256


CSS = """*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#172033;font:16px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}main{max-width:1380px;margin:auto;padding:42px 28px 65px}h1{font-size:clamp(30px,4vw,48px);line-height:1.1;letter-spacing:-1.6px;margin:8px 0 18px}h2{font-size:26px;margin:42px 0 10px}h3{font-size:19px;margin:0 0 6px}.kicker{font-size:12px;letter-spacing:2px;font-weight:750;color:#2563eb;text-transform:uppercase}.lead{max-width:850px;font-size:19px;color:#526176}.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:26px 0}.step,.note{border:1px solid #dce3ee;border-radius:14px;padding:20px;background:white}.step b{display:block;font-size:17px;margin-bottom:5px}.step p,.note p{margin:0;color:#526176;font-size:14px}.legend{display:flex;gap:22px;flex-wrap:wrap;margin:20px 0}.dot{width:11px;height:11px;display:inline-block;border-radius:50%;margin-right:7px}.filters{display:flex;gap:8px;margin:25px 0}.filters button,button,.button{border:1px solid #cbd5e1;border-radius:8px;background:white;padding:8px 14px;color:#25334a;font:600 14px system-ui;cursor:pointer;text-decoration:none;display:inline-block}button.active,button.play{background:#172033;color:white;border-color:#172033}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}.card{background:white;border:1px solid #dce3ee;border-radius:15px;overflow:hidden;box-shadow:0 3px 15px #1b315608}.card header{padding:20px 22px 10px}.badge{font-size:11px;letter-spacing:1px;text-transform:uppercase;font-weight:750;color:#64748b}.media{display:block;width:100%;height:auto;background:white}.card p{margin:5px 0 12px;color:#526176;font-size:14px}.actions{display:flex;gap:8px;flex-wrap:wrap;padding:10px 22px 20px}.figure-grid{grid-template-columns:1fr}.figure-grid .media{max-height:1000px;object-fit:contain}.foot{font-size:13px;color:#64748b;margin-top:30px}a{color:#2563eb}code{font-size:12px} [hidden]{display:none!important}@media(max-width:800px){main{padding:28px 16px}.grid,.steps{grid-template-columns:1fr}.card header{padding:16px}h1{letter-spacing:-1px}}"""


def make_gallery(comparison, output, archive_path):
    output = Path(output).resolve()
    figures = json.loads((output / "figures/figures_manifest.json").read_text(encoding="utf-8"))
    gifs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output/"gifs").glob("*.json"))]
    gifs.sort(key=lambda record: (record["n_choices"], record["kind"] != "paired"))
    if len(figures) != 6 or len(gifs) != 4:
        raise ValueError("Expected all six figure pairs and four finished GIFs")
    pilot = PilotData(comparison)
    for k in (3, 4):
        for condition in ("equal", "favored_1_c0p128", "favored_1_c0p256"):
            pilot.load_case(k, condition)
    def relative(path):
        return Path(path).resolve().relative_to(output).as_posix()
    esc = html.escape
    cards = []
    for record in gifs:
        gif, poster = relative(record["gif"]), relative(record["poster_png"])
        if sha256(output/gif) != record["sha256"]:
            raise ValueError("An animation changed after rendering")
        description = ("Follow the same recorded replica under weaker and stronger evidence. "
            "The star appears at its saved decision point." if record["kind"] == "paired" else
            "Follow all 20 circuits under the same mean input. Path colors reveal each latched choice; "
            "the counter keeps undecided trials visible.")
        cards.append(f'''<article class="card" data-choice="{record['n_choices']}"><header><div class="badge">{record['n_choices']} choices · animated</div><h3>{esc(record['title'])}</h3><p>{description}</p></header><a href="{gif}" target="_blank"><img class="media animation" src="{poster}" data-gif="{gif}" data-poster="{poster}" alt="{esc(record['title'])}"></a><div class="actions"><button class="play" onclick="play(this)">Play / restart</button><button onclick="still(this)">Show final still</button><a class="button" href="{gif}" download>Download GIF</a></div></article>''')
    figure_cards = []
    for record in figures:
        for kind in ("png", "svg"):
            if sha256(record[kind]) != record["sha256"][kind]:
                raise ValueError("A figure changed after review")
        png, svg = relative(record["png"]), relative(record["svg"])
        figure_cards.append(f'''<article class="card" data-choice="{record['n_choices']}"><header><div class="badge">{record['n_choices']} choices · static figure</div><h3>{esc(record['title'])}</h3><p>{esc(record['description'])}</p></header><a href="{png}" target="_blank"><img class="media" src="{png}" loading="lazy" alt="{esc(record['title'])}"></a><div class="actions"><a class="button" href="{png}" download>PNG</a><a class="button" href="{svg}" download>Vector SVG</a></div></article>''')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Wang · input to decision</title><style>{CSS}</style></head><body><main><div class="kicker">Recorded full-spiking Wang pilot</div><h1>From input to a decision.</h1><p class="lead">Watch three- and four-choice circuits compete, cross a decision threshold, and continue after the sensory signal ends. Every visual comes from the saved GPU trials.</p><div class="steps"><div class="step"><b>1 · Sensory input</b><p>Designed extra Poisson mean rates per selective neuron. Sensory input is on from 50 to 2,000 ms; random background drive continues throughout.</p></div><div class="step"><b>2 · Neural competition</b><p>Each trial has 2,000 spiking neurons. Output curves show the recorded population rate in a trailing 50 ms causal window.</p></div><div class="step"><b>3 · A latched decision</b><p>The first pool to cross strictly above 25 Hz after stimulus onset determines the choice. The star keeps the original 0.1 ms decision precision.</p></div></div><div class="legend"><span><i class="dot" style="background:#2563eb"></i>Pool 1</span><span><i class="dot" style="background:#f97316"></i>Pool 2</span><span><i class="dot" style="background:#16a34a"></i>Pool 3</span><span><i class="dot" style="background:#a855f7"></i>Pool 4</span><span><i class="dot" style="background:#94a3b8"></i>Waiting / no decision</span></div><div class="filters"><button class="active" onclick="filterCards('all',this)">Both models</button><button onclick="filterCards('3',this)">3 choices</button><button onclick="filterCards('4',this)">4 choices</button></div><h2>Watch the dynamics</h2><p>Start with the weak-versus-strong comparison, then inspect how 20 independent replicas diverge. Playback is slowed; the on-screen clock always reports simulation time.</p><div class="grid">{''.join(cards)}</div><h2>Inspect the figures</h2><p>Equal, weak and strong evidence; true individual spike rasters; separate ensemble summaries; and all recorded state trajectories.</p><div class="grid figure-grid">{''.join(figure_cards)}</div><h2>How to read the trajectories</h2><div class="note"><p><b>Three choices:</b> the axes are all three absolute population firing rates, in Hz.<br><b>Four choices:</b> four rates are shown using three orthonormal contrasts. This removes their common activity component; the absolute-rate plots retain the values used for the decision threshold. These are state paths, not an inferred energy landscape.<br><b>Examples:</b> replica 1 is the matched illustration. Replica 6 is deliberately shown as a different outcome; use all-20 summaries to judge frequencies. Detailed neuron rasters were saved only for replica 1.<br><b>Scope:</b> 20 replicas per condition; matched random streams across conditions. Times are neural simulation milliseconds. Vision inputs and human behavioral fitting are future stages.</p></div><p class="foot">Source run <code>{esc(pilot.comparison['run_id'])}</code> · exact private notebook versions and file hashes are recorded in <a href="visual_manifest.json">visual_manifest.json</a>. All media are local; this gallery requires no internet connection.</p></main><script>function play(b){{let i=b.closest('.card').querySelector('img.animation');let u=new URL(i.dataset.gif,location.href);u.searchParams.set('replay',Date.now());i.src=u.href}}function still(b){{let i=b.closest('.card').querySelector('img.animation');i.src=i.dataset.poster}}function filterCards(k,b){{document.querySelectorAll('[data-choice]').forEach(c=>c.hidden=k!=='all'&&c.dataset.choice!==k);document.querySelectorAll('.filters button').forEach(x=>x.classList.remove('active'));b.classList.add('active')}}</script></body></html>'''
    (output/"index.html").write_text(page, encoding="utf-8")
    readme = """WANG INPUT-TO-DECISION VISUALS

Open index.html in a browser. It works locally without an internet connection.
Play/restart each GIF, or show its final still. Filter between three/four choices.

Included: four animated GIFs, six scientific figure pairs (PNG + vector SVG),
final-frame posters, visual-review contact sheets, source-bound provenance,
and the Python plotting/animation scripts.

Input curves are designed additional sensory Poisson means per selective neuron,
not recorded input spikes. Background drive continues even when sensory input is off.
Output rates are the saved trailing 50 ms causal rates. Stars retain the exact
recorded first strict >25 Hz crossing after 50 ms. No new simulation was run.
GIF frames are decimated for display only; readouts remain at 0.1 ms precision.

K3 trajectories show the full three-rate state. K4 uses orthonormal Helmert
contrasts in Hz; common activity is omitted, so use absolute-rate panels for
threshold interpretation. No potential landscape or human RT is inferred.

Replica labels are one-based in the figures; array indices in metadata are zero-based.
Detailed neuron spike rasters exist only for replica 1. Replica 6 is an explicitly
selected error illustration using its saved rates, never a fabricated raster.

Reproduce from the separately preserved complete run outputs using the included
scripts and the verified_comparison/comparison.json source binding. The original
full results archive is wang_gpu_3_4_choice_results_20261029t091030z.zip.
"""
    (output/"README.txt").write_text(readme, encoding="utf-8")
    code_dir = output/"scripts"; code_dir.mkdir(exist_ok=True)
    for name in ("wang_visual_data.py", "plot_wang_figures.py", "animate_wang_dynamics.py", "build_wang_visual_gallery.py"):
        shutil.copyfile(ROOT/"tools"/name, code_dir/name)
    manifest = dict(schema="wang_visual_exports_v1", **pilot.provenance(), figures=figures, animations=gifs,
                    source_script_sha256={p.name:sha256(p) for p in sorted(code_dir.glob("*.py"))},
                    contrast_basis="Helmert columns; K4 C1=(r1-r2)/sqrt(2), C2=(r1+r2-2r3)/sqrt(6), C3=(r1+r2+r3-3r4)/sqrt(12)",
                    files={})
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "visual_manifest.json":
            manifest["files"][path.relative_to(output).as_posix()] = dict(sha256=sha256(path), bytes=path.stat().st_size)
    (output/"visual_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive_path = Path(archive_path).resolve(); archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file():archive.write(path, path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:raise ValueError("Visual archive CRC failed")
    return dict(gallery=str(output/"index.html"), archive=str(archive_path), archive_sha256=sha256(archive_path),
                archive_bytes=archive_path.stat().st_size, animations=len(gifs), figures=len(figures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    result = make_gallery(args.comparison, args.output, args.archive)
    print(json.dumps(result))
