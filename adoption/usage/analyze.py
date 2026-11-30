import json, re, subprocess, sys, time, os
from collections import defaultdict
hits = json.load(open("hits.json"))
OWN = {"librosa_hpss": ["librosa/librosa"], "ccdproc_combine": ["astropy/ccdproc"], "im_median": ["ImageMagick/"],
       "xclim_perc": ["Ouranosinc/xclim"], "odc_quantile": ["opendatacube/odc-algo"], "riotiler_median": ["cogeotiff/rio-tiler", "developmentseed/titiler"],
       "ffmpeg_tmedian": ["FFmpeg/FFmpeg"], "jwst_detector1": ["spacetelescope/jwst"], "scipy_median_filter": ["scipy/scipy"],
       "polars_list_median": ["pola-rs/polars"], "libvips_bandrank": ["libvips/"], "imageproc_median": ["image-rs/imageproc"], "image_js_median": ["image-js/"]}
cache_f = "repos.json"
cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
def repo_info(r):
    if r not in cache:
        p = subprocess.run(["gh", "api", f"repos/{r}", "--jq", "{stars: .stargazers_count, fork: .fork, pushed: .pushed_at, desc: .description}"], capture_output=True, text=True)
        cache[r] = json.loads(p.stdout) if p.returncode == 0 else {"stars": 0, "fork": False, "pushed": "", "desc": ""}
    return cache[r]
TUT = re.compile(r"(tutorial|example|notebook|course|lesson|homework|assignment|demo|docs?/|\.ipynb$|exercise|workshop|book|learn)", re.I)
summary = {}
for key, items in hits.items():
    repos = defaultdict(list)
    for it in items:
        if any(it["repo"].startswith(o) for o in OWN.get(key, [])):
            continue
        repos[it["repo"]].append(it)
    rows = []
    for r, its in repos.items():
        info = repo_info(r)
        loop = any(re.search(r"\bfor\b|\bwhile\b|glob|os\.listdir|iterrows|\.map\(|joblib|Parallel|multiprocessing|tqdm", it["frag"]) for it in its)
        tut = all(TUT.search(it["path"]) or TUT.search(r) for it in its)
        rows.append({"repo": r, "files": len(its), "stars": info.get("stars") or 0, "fork": info.get("fork"), "loop": loop, "tutorial": tut,
                     "pushed": (info.get("pushed") or "")[:7], "desc": (info.get("desc") or "")[:90], "path": its[0]["path"]})
    rows.sort(key=lambda x: -x["stars"])
    n = len(rows)
    summary[key] = {"repos": n, "files": sum(r["files"] for r in rows),
                    "repos_100stars": sum(r["stars"] >= 100 for r in rows), "repos_1000stars": sum(r["stars"] >= 1000 for r in rows),
                    "share_tutorial": round(sum(r["tutorial"] for r in rows) / max(n, 1), 2),
                    "share_in_loop": round(sum(r["loop"] for r in rows) / max(n, 1), 2),
                    "active_2026": sum(r["pushed"] >= "2026-01" for r in rows),
                    "top": rows[:15]}
    print(f"{key:22s} repos {n:4d}  >=100★ {summary[key]['repos_100stars']:3d}  >=1k★ {summary[key]['repos_1000stars']:3d}  "
          f"in-loop {summary[key]['share_in_loop']:.0%}  tutorial-only {summary[key]['share_tutorial']:.0%}  pushed 2026 {summary[key]['active_2026']}", flush=True)
    json.dump(cache, open(cache_f, "w"))
json.dump(summary, open("summary.json", "w"), indent=1)
