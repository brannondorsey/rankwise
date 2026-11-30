"""Repo stars/fork/pushed via search/repositories (repos/{owner}/{repo} is out of this session's scope)."""
import json, subprocess, time
hits = json.load(open("hits.json"))
names = sorted({it["repo"] for items in hits.values() for it in items})
cache = {}
B = 15
for i in range(0, len(names), B):
    batch = names[i:i + B]
    q = " ".join(f"repo:{n}" for n in batch)
    for attempt in range(4):
        r = subprocess.run(["gh", "api", "-X", "GET", "search/repositories", "-f", f"q={q}", "-f", "per_page=100"], capture_output=True, text=True)
        if r.returncode == 0:
            for it in json.loads(r.stdout)["items"]:
                cache[it["full_name"]] = {"stars": it["stargazers_count"], "fork": it["fork"], "pushed": it["pushed_at"], "desc": it["description"]}
            break
        time.sleep(30)
    time.sleep(2.2)
for n in names:
    cache.setdefault(n, {"stars": 0, "fork": False, "pushed": "", "desc": "(not found)"})
json.dump(cache, open("repos.json", "w"))
print(len(names), "repos;", sum(1 for v in cache.values() if v["desc"] != "(not found)"), "found")
