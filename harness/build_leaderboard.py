#!/usr/bin/env python3
import json, glob, os, csv
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

def peak(concurrency):
    """Return (peak_agg_tok_s, c) from concurrency in list- or dict-shape."""
    best=(None,None)
    items=[]
    if isinstance(concurrency, dict):
        items=[(k, v) for k, v in concurrency.items()]
    elif isinstance(concurrency, list):
        items=[(e.get("c", e.get("concurrency")), e) for e in concurrency if isinstance(e, dict)]
    for c, e in items:
        if not isinstance(e, dict): continue
        v=e.get("agg_tok_s_mean", e.get("agg_tok_s", e.get("agg_tps",
              e.get("total_tok_s", e.get("throughput_tok_s")))))
        if v is not None and (best[0] is None or v>best[0]):
            best=(v, c)
    return best

def mean(x):
    return x.get("mean") if isinstance(x, dict) else x

rows=[]; skipped=[]
def add(cat, model, fmt, single, ttft, pagg, pc, power, he, src):
    rows.append(dict(category=cat, model=model, format=fmt, runtime="vLLM",
                     single_stream_tok_s=single, ttft_ms=ttft,
                     peak_agg_tok_s=pagg, peak_c=pc, power_w_max=power,
                     humaneval_pass1=he, source=src))

# ---- single-node flagship (schema A: single_stream + telemetry) ----
flagship = sorted(glob.glob("single-node/benchmarks/results/*.json"))
flagship += ["single-node/models/qwen3-next-80b-a3b/benchmarks/results/qwen3-next-80b-a3b-nvfp4.json"]
for f in flagship:
    d=json.load(open(f))
    if d.get("error") or d.get("blocked"):
        skipped.append((d.get("label",f), d.get("error") or d.get("blocked_reason","blocked"))); continue
    ss=d.get("single_stream",{})
    tel=ss.get("telemetry",{})
    pagg,pc=peak(d.get("concurrency"))
    add("single-node/flagship", d.get("model", d.get("label")), "NVFP4",
        ss.get("tok_s"), ss.get("ttft_ms"), pagg, pc,
        tel.get("power_w_max"), "", f)

# qwen3.6 flagship lives in a different file shape -> curated single-stream value
add("single-node/flagship", "qwen3.6-35b-a3b", "NVFP4", 75.0, None, 951, 96, None,
    "", "single-node/models/qwen3.6-35b-a3b/benchmarks/")

# ---- coding models (schema B perf + he-score join) ----
for pf in sorted(glob.glob("single-node/coding-models/results/*.perf.json")):
    d=json.load(open(pf)); slug=os.path.basename(pf)[:-len(".perf.json")]
    pagg,pc=peak(d.get("concurrency"))
    he=""
    hf=f"single-node/coding-models/results/{slug}.he-score.json"
    if os.path.exists(hf):
        he=json.load(open(hf)).get("summary",{}).get("pass@1","")
    add("single-node/coding", d.get("model",slug), d.get("label","").split(slug)[-1] or "NVFP4",
        mean(d.get("decode_tps")), mean(d.get("ttft_ms")), pagg, pc, None, he, pf)

# ---- small models (schema B; skip coresident variants for the headline table) ----
for f in sorted(glob.glob("single-node/benchmarks/small-models/*.json")):
    if ".coresident" in f: continue
    d=json.load(open(f))
    smoke=d.get("smoke",{})
    if d.get("blocked") or d.get("error") or (isinstance(smoke,dict) and smoke.get("ok") is False) or "decode_tps" not in d:
        skipped.append((d.get("label",f), d.get("blocked_reason") or d.get("error") or "smoke/health failed")); continue
    pagg,pc=peak(d.get("concurrency"))
    add("single-node/small", d.get("label",os.path.basename(f)[:-5]),
        "NVFP4" if "bf16" not in f else "BF16",
        mean(d.get("decode_tps")), mean(d.get("ttft_ms")), pagg, pc, None, "", f)

# ---- dual-node ----
for f in sorted(glob.glob("dual-node/results/*.json")):
    d=json.load(open(f))
    ph=d.get("phases",{}); sstream=ph.get("single_stream",{}) if isinstance(ph,dict) else {}
    ss=sstream.get("decode_tok_s_mean")
    ttft=sstream.get("ttft_s_mean")
    if ttft is None and sstream.get("runs"):
        ttft=sstream["runs"][0].get("ttft_s")
    ttft=round(ttft*1000,1) if isinstance(ttft,(int,float)) else None
    add(f"dual-node/{d.get('mode','TP2')}", d.get("model",d.get("label")), "NVFP4",
        ss, ttft, d.get("peak_agg_tok_s"), None, None, "", f)

cols=["category","model","format","runtime","single_stream_tok_s","ttft_ms",
      "peak_agg_tok_s","peak_c","power_w_max","humaneval_pass1","source"]
os.makedirs("results", exist_ok=True)
with open("results/leaderboard.csv","w",newline="") as fh:
    w=csv.DictWriter(fh, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow(r)
print(f"wrote results/leaderboard.csv with {len(rows)} rows")
print(f"skipped (no clean run): {len(skipped)}")
for s in skipped: print("   -", s[0], "::", str(s[1])[:70])
print()
# preview
for r in rows:
    print(f"{r['category']:24} {str(r['model'])[:26]:26} ss={str(r['single_stream_tok_s']):>6} "
          f"ttft={str(r['ttft_ms']):>6} peak={str(r['peak_agg_tok_s']):>6}@c{r['peak_c']} "
          f"he={r['humaneval_pass1']}")
