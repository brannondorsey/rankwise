"""Collect GitHub code-search hits (up to 300 per query) with text fragments, then repo metadata."""
import json, subprocess, sys, time
from collections import defaultdict
Q = {
 "librosa_hpss": ['"librosa.effects.hpss"', '"librosa.decompose.hpss"', '"librosa.effects.harmonic"', '"librosa.effects.percussive"'],
 "ccdproc_combine": ['"ccdproc.combine"', '"median_combine" ccdproc', '"Combiner(" ccdproc'],
 "im_median": ['"evaluate-sequence median"', '"EVALUATE_MEDIAN"'],
 "xclim_perc": ['"ensemble_percentiles"', '"percentile_doy"'],
 "odc_quantile": ['"xr_quantile"'],
 "riotiler_median": ['"MedianMethod" rio_tiler', '"pixel_selection=median"', '"pixel_selection" "median" titiler'],
 "ffmpeg_tmedian": ['"tmedian=radius"', '"tmedian" ffmpeg language:shell', '"tmedian" ffmpeg language:python'],
 "jwst_detector1": ['"Detector1Pipeline"'],
 "scipy_median_filter": ['"ndimage.median_filter"', '"from scipy.ndimage import median_filter"'],
 "polars_list_median": ['".list.median()"', '".arr.median()"'],
 "libvips_bandrank": ['".bandrank(" NOT language:c'],
 "imageproc_median": ['"filter::median_filter"'],
 "image_js_median": ['"medianFilter" "image-js"'],
}
def search(q, page):
    for attempt in range(4):
        r = subprocess.run(["gh", "api", "-X", "GET", "search/code", "-f", f"q={q}", "-f", "per_page=100", "-f", f"page={page}",
                            "-H", "Accept: application/vnd.github.text-match+json"], capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "422" in r.stderr or "Cannot access beyond" in r.stderr:
            return {"items": []}
        time.sleep(35)
    return {"items": []}
out = defaultdict(list)
for key, qs in Q.items():
    for q in qs:
        for page in (1, 2, 3):
            d = search(q, page)
            items = d.get("items", [])
            for it in items:
                frag = " ⏎ ".join(m.get("fragment", "") for m in it.get("text_matches", []))
                out[key].append({"repo": it["repository"]["full_name"], "path": it["path"], "q": q, "frag": frag[:600]})
            time.sleep(6.5)
            if len(items) < 100:
                break
        print(key, q, len(out[key]), file=sys.stderr, flush=True)
json.dump(out, open("hits.json", "w"))
