"""Live pilot status: pull the box GPU log + training log, write an HTML chart and print a summary.

  python3 scripts/v2/pilot_status.py v2pilot1      -> runs/<run>/status.html (+ gpu_util.csv copy)
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN = sys.argv[1] if len(sys.argv) > 1 else "v2pilot1"
D = REPO / "runs" / RUN
host, port = (D / "ssh").read_text().split()
SSH = ["ssh", "-q", "-i", str(Path.home() / ".ssh/vast_ai_ed25519"), "-o", "StrictHostKeyChecking=no",
       "-o", "ConnectTimeout=15", "-p", port, f"root@{host}"]


def box(cmd):
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=60)
    return r.stdout


gpu = box("cat /workspace/logs/gpu_util.csv 2>/dev/null")
(D / "gpu_util.csv").write_text(gpu)
rows = []
for line in gpu.splitlines():
    p = [x.strip() for x in line.split(",")]
    if len(p) < 6:
        continue
    try:
        t = time.mktime(time.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S"))
        rows.append((t, float(p[1].split()[0]), float(p[3].split()[0]) / 1024, float(p[4].split()[0]) / 1024))
    except ValueError:
        pass

steps = []
log = box("ls -t /workspace/logs/train_*.log 2>/dev/null | head -1 | xargs -r grep -a -oE 'step:[0-9]+ .*'")
for line in log.splitlines():
    kv = dict(re.findall(r"([\w/@.\-]+):(?:np\.float64\()?(-?[0-9.eE+-]+)", line))
    if "step" in kv:
        steps.append({k: float(v) for k, v in kv.items()})

launcher = sorted(D.glob("launcher*.log"), key=lambda p: p.stat().st_mtime)[-1].read_text(errors="ignore")
stage = ([ln for ln in launcher.splitlines() if ln.startswith("== [")] or ["?"])[-1][:110]
stops = [ln for ln in launcher.splitlines() if "STOP" in ln or "PASSED" in ln][-2:]

inst = json.loads(subprocess.run(
    ["curl", "-s", "-H", "Authorization: Bearer " + (Path.home() / ".config/vastai/vast_api_key").read_text().strip(),
     "https://console.vast.ai/api/v1/instances/"], capture_output=True, text=True).stdout)["instances"]
cost = ""
for i in inst:
    if i.get("actual_status") == "running":
        up = (time.time() - i.get("start_date", time.time())) / 3600
        cost = f"{i['gpu_name']} {i['actual_status']} · ${i['dph_total']:.3f}/h · session {up:.2f} h ≈ ${up * i['dph_total']:.2f}"

t0 = rows[0][0] if rows else 0
last10 = [u for t, u, *_ in rows if t > (rows[-1][0] - 600)] if rows else []
summary = {
    "stage": stage, "last_events": stops, "instance": cost,
    "gpu_util_mean_10min": round(sum(last10) / len(last10), 1) if last10 else None,
    "vram_now_gb": round(rows[-1][2], 1) if rows else None,
    "updates_done": len(steps),
}
if steps:
    s = steps[-1]
    summary.update({
        "last_step_s": round(s.get("timing_s/step", 0), 1),
        "reward_mean": round(s.get("critic/score/mean", 0), 3),
        "peak_alloc_gb": round(s.get("actor/perf/max_memory_allocated_gb", 0), 1),
        "gen_s": round(s.get("timing_s/gen", 0), 1),
        "update_actor_s": round(s.get("timing_s/update_actor", 0), 1),
    })
    for k, v in s.items():
        if re.search(r"(miniwob|webshop).*(score|reward|success).*mean", k):
            summary[k] = round(v, 3)

pts = json.dumps([[round((t - t0) / 60, 2), u, round(m, 2)] for t, u, m, _ in rows])
spts = json.dumps([[int(s["step"]), round(s.get("critic/score/mean", 0), 3), round(s.get("timing_s/step", 0), 1)] for s in steps])
html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
.w{{font-family:var(--font-sans)}}h3{{margin:0 0 2px;font-size:14px}}.s{{margin:0 0 8px;font-size:12px;color:var(--muted-foreground)}}
.k{{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 10px}}.c{{padding:8px 10px;border:1px solid var(--border);border-radius:var(--radius);font-size:12px}}
.c b{{display:block;font-size:16px}}svg{{display:block;width:100%}}text{{font-family:var(--font-sans);font-size:10px;fill:var(--muted-foreground)}}
</style></head><body><div class="w">
<h3>Pilot {RUN} — stato live</h3><p class="s">{stage}<br>{cost}</p>
<div class="k">
<div class="c">Update<b>{summary['updates_done']}/20</b></div>
<div class="c">s / update<b>{summary.get('last_step_s', '–')}</b></div>
<div class="c">Reward medio<b>{summary.get('reward_mean', '–')}</b></div>
<div class="c">GPU util 10 min<b>{summary['gpu_util_mean_10min']}%</b></div>
<div class="c">VRAM ora<b>{summary['vram_now_gb']} GB</b></div>
</div>
<p class="s">GPU utilization % (linea) e VRAM GB (area), campioni ogni 5 s</p><svg id="g" height="170"></svg>
<p class="s" style="margin-top:10px">Reward medio per update (punti) e secondi per update (barre)</p><svg id="r" height="140"></svg>
<script>
const P={pts},S={spts};
function draw(){{
 const g=document.getElementById('g'),W=g.clientWidth||700,H=170,L=34,R=34,T=6,B=18,w=W-L-R,h=H-T-B;
 const xm=Math.max(1,...P.map(p=>p[0]));const X=v=>L+v/xm*w;
 let s='';for(let i=0;i<=4;i++){{const y=T+h-h*i/4;s+=`<line x1="${{L}}" x2="${{L+w}}" y1="${{y}}" y2="${{y}}" stroke="var(--border)"/><text x="${{L-4}}" y="${{y+3}}" text-anchor="end">${{25*i}}%</text><text x="${{L+w+4}}" y="${{y+3}}">${{11*i}}G</text>`}}
 if(P.length){{s+=`<polygon fill="var(--chart-2)" opacity=".25" points="${{L}},${{T+h}} ${{P.map(p=>X(p[0])+','+(T+h-h*p[2]/44)).join(' ')}} ${{X(P[P.length-1][0])}},${{T+h}}"/>`;
 s+=`<polyline fill="none" stroke="var(--chart-1)" stroke-width="1.5" points="${{P.map(p=>X(p[0])+','+(T+h-h*p[1]/100)).join(' ')}}"/>`;}}
 for(let m=0;m<=xm;m+=Math.max(5,Math.round(xm/8/5)*5))s+=`<text x="${{X(m)}}" y="${{H-4}}" text-anchor="middle">${{m}}m</text>`;
 g.innerHTML=s;
 const r=document.getElementById('r'),H2=140,h2=H2-T-B;let t='';const n=20,X2=i=>L+(i-0.5)/n*w,smax=Math.max(60,...S.map(x=>x[2]));
 for(let i=0;i<=4;i++){{const y=T+h2-h2*i/4;t+=`<line x1="${{L}}" x2="${{L+w}}" y1="${{y}}" y2="${{y}}" stroke="var(--border)"/><text x="${{L-4}}" y="${{y+3}}" text-anchor="end">${{(i/4).toFixed(2)}}</text><text x="${{L+w+4}}" y="${{y+3}}">${{Math.round(smax*i/4)}}s</text>`}}
 S.forEach(([st,rw,sec])=>{{t+=`<rect x="${{X2(st)-w/n*0.3}}" width="${{w/n*0.6}}" y="${{T+h2-h2*sec/smax}}" height="${{h2*sec/smax}}" fill="var(--chart-3)" opacity=".35"/><circle cx="${{X2(st)}}" cy="${{T+h2-h2*rw}}" r="4" fill="var(--chart-1)"/>`}});
 for(let i=1;i<=n;i+=1)if(i%2==1||i==20)t+=`<text x="${{X2(i)}}" y="${{H2-4}}" text-anchor="middle">${{i}}</text>`;
 r.innerHTML=t;}}
draw();
</script></div></body></html>"""
(D / "status.html").write_text(html)
print(json.dumps(summary, indent=1))
