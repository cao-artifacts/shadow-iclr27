"""S06: fetch arXiv abs pages (version history, title, authors) for the baseline reading list.
Writes results/round1/S06/abs/<id>.html.gz and results/round1/S06/arxiv_versions.json.
Stdlib only; 5 s between requests (arXiv ToU)."""
import gzip, html, json, re, sys, time, urllib.request, datetime, os

IDS = {
    "quoka2026": "2602.08722", "li2024snapkv": "2404.14469", "momentkv2026": "2606.01563",
    "reskv2026": "2607.29591", "cobs2026": "2607.09052", "muse2025": "2509.10406",
    "clusterattention2026": "2608.26965", "lai2025flexprefill": "2502.20766",
    "jiang2024minference": "2407.02490", "topk2025theory": "2512.07647",
    "chen2021scatterbrain": "2110.15343", "approxrank2026": "2608.28150",
    "sata2026": "2602.00294",
    # not in bib; S05 X04 / R12, added as supplementary rows of the comparison table
    "vyas2020clustered": "2007.04825", "hooper2025multipole": "2506.13059",
}
OUT = sys.argv[1]
UA = "Mozilla/5.0 (academic reference check)"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse(page):
    t = re.search(r'<h1 class="title mathjax"><span class="descriptor">Title:</span>(.*?)</h1>', page, re.S)
    a = re.search(r'<div class="authors"><span class="descriptor">Authors:</span>(.*?)</div>', page, re.S)
    hist = re.search(r'<div class="submission-history">(.*?)</div>', page, re.S)
    authors = re.findall(r'<a [^>]*>(.*?)</a>', a.group(1)) if a else []
    versions = []
    if hist:
        for m in re.finditer(r'\[v(\d+)\]</(?:a|strong)>\s*(.*?)\s*\(([\d,]+) KB\)', hist.group(1), re.S):
            versions.append({"v": int(m.group(1)), "date": re.sub(r"\s+", " ", re.sub(r"<.*?>", "", m.group(2))).strip()})
    comments = re.search(r'<td class="tablecell comments mathjax">(.*?)</td>', page, re.S)
    return {
        "title": html.unescape(re.sub(r"\s+", " ", t.group(1)).strip()) if t else None,
        "authors": [html.unescape(x) for x in authors],
        "versions": versions,
        "comments": html.unescape(re.sub(r"<.*?>", "", comments.group(1))).strip() if comments else None,
    }


REPARSE = "--reparse" in sys.argv  # re-parse the stored abs pages without network access
extra = [x for x in sys.argv[2:] if not x.startswith("--")]  # optional versioned ids, e.g. 2608.28150v1
prev = json.load(open(os.path.join(OUT, "arxiv_versions.json"))) if REPARSE else None
res = {"fetched_utc": prev["fetched_utc"] if REPARSE else
       datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "papers": {}}
todo = list(IDS.items()) + [(f"{x}", x) for x in extra]
for key, aid in todo:
    gz = os.path.join(OUT, "abs", f"{aid}.html.gz")
    if REPARSE:
        raw = gzip.open(gz).read()
    else:
        raw = get(f"https://arxiv.org/abs/{aid}")
        with gzip.open(gz, "wb") as f:
            f.write(raw)
    info = parse(raw.decode("utf-8", "replace"))
    info["arxiv_id"] = aid
    res["papers"][key] = info
    print(key, aid, info["title"], "|", len(info["authors"]), "authors |", [v["v"] for v in info["versions"]], file=sys.stderr)
    if not REPARSE:
        time.sleep(5)
json.dump(res, open(os.path.join(OUT, "arxiv_versions.json"), "w"), indent=1, ensure_ascii=False)
