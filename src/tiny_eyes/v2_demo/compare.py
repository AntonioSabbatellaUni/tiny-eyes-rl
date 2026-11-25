"""Static, self-contained comparison exports."""
from __future__ import annotations

import base64
import html
import json
import re
import time
from pathlib import Path


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "comparison"


def export_html(comparisons: list[dict], output: str | Path, title: str = "Tiny Eyes v2 comparison") -> Path:
    """Write event records into one HTML file, converting every image to inline WebP."""
    from io import BytesIO
    from PIL import Image

    data = json.loads(json.dumps(comparisons))
    for comparison in data:
        for agent in comparison.get("agents", []):
            for event in agent.get("events", []):
                if event.get("image") and event.get("mime") != "image/webp":
                    image = Image.open(BytesIO(base64.b64decode(event["image"])))
                    buf = BytesIO()
                    image.save(buf, format="WEBP", quality=82)
                    event["image"] = base64.b64encode(buf.getvalue()).decode()
                    event["mime"] = "image/webp"
    payload = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    name = html.escape(title)
    viewer = Path(__file__).with_name("v2.html").read_text(encoding="utf-8")
    viewer = viewer.split('<script id="comparison-view">', 1)[1].split("</script>", 1)[0]
    page = f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{name}</title>
<style>body{{font:15px system-ui;margin:24px;background:#f4f6fa;color:#172035}}main{{max-width:1400px;margin:auto}}.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}article{{background:white;border:1px solid #d8dfeb;border-radius:10px;padding:14px;min-width:0}}img{{max-width:100%;border:1px solid #ccd;border-radius:6px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f7f9;padding:8px}}.bad{{color:#b22}}.ok{{color:#176}}input{{width:100%}}@media(max-width:700px){{.cols{{grid-template-columns:1fr}}}}</style></head><body><main><h1>{name}</h1><label>Comparison <select id="pick"></select></label><p id="meta"></p><label>Step <input id="step" type="range" min="0" max="0" value="0"></label><p id="stepname"></p><div class="cols" id="cols"></div></main>
<script>{viewer}</script><script>
const DATA={payload},pick=document.querySelector('#pick'),slider=document.querySelector('#step'),cols=document.querySelector('#cols');
DATA.forEach((c,i)=>{{
    const option=node('option',c.title||c.item||('Episode '+(i+1)));
    option.value=i;
    pick.append(option);
}});
function show(){{
    const c=DATA[+pick.value];
    if(!c)return;
    slider.max=Math.max(0,...c.agents.flatMap(a=>a.events.filter(decision).map(e=>e.step)));
    const step=+slider.value;
    document.querySelector('#meta').textContent=c.item||'';
    document.querySelector('#stepname').textContent=step?'Step '+step:'Initial page';
    cols.replaceChildren();
    for(const a of c.agents){{
        const card=node('article'), column=node('div');
        card.append(node('h2',a.name),column);
        renderColumn(column,a.events,step,false);
        cols.append(card);
    }}
}}
pick.onchange=()=>{{slider.value=0;show()}};
slider.oninput=show;
show();
</script></body></html>'''
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def comparison_path(label: str = "comparison", root: str | Path = "runs/v2-demo/compare") -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(root) / f"{stamp}_{_slug(label)}.html"
