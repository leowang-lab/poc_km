"""Download a sample of current English documents from the HKMA Banking Regulatory Document
Repository (BRDR, https://brdr.hkma.gov.hk) into a corpus folder the assistant can ingest.

    python scripts/fetch_hkma_brdr.py                 # ~100 docs into corpora/hkma_brdr/
    python scripts/fetch_hkma_brdr.py --count 30 --topics T0001 T0003
    python scripts/fetch_hkma_brdr.py --existing-only   # catalog the PDFs already downloaded, fetch no new ones
    KM_DATA_DIR=corpora/hkma_brdr KM_VAR_DIR=var/hkma_brdr km ingest

Selection: for each BRDR topic, the newest *current* English documents (search API sorted by
issue date), taken round-robin across topics until --count is reached, so the sample covers
many subjects instead of only the latest circulars. Enclosures without a title are skipped.

Terms of use: the HKMA allows downloading and reproducing its information for non-commercial
purposes, unmodified, with attribution (https://brdr.hkma.gov.hk/eng/terms-and-conditions).
So this script:
  - is throttled (one request per --delay seconds, default 1.5) and resumable (skips files it has);
  - records the source URL and an attribution line for every file in catalog.yaml and manifest.json;
  - writes into corpora/, which is git-ignored: share the script, not the PDFs.
Standard library only.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://brdr.hkma.gov.hk"
REPO_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "grounded-km-assistant corpus fetcher (non-commercial research; throttled)"
ATTRIBUTION = "Source: Hong Kong Monetary Authority, Banking Regulatory Document Repository (https://brdr.hkma.gov.hk)"
TOPICS = [f"T{n:04d}" for n in range(1, 32)]


class Client:
    def __init__(self, delay: float):
        self.delay = delay
        self.last = 0.0
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.opener.addheaders = [("User-Agent", USER_AGENT)]

    def _wait(self) -> None:
        gap = time.monotonic() - self.last
        if gap < self.delay:
            time.sleep(self.delay - gap)
        self.last = time.monotonic()

    def get(self, url: str, timeout: float = 60) -> bytes:
        self._wait()
        with self.opener.open(url, timeout=timeout) as response:
            return response.read()

    def search(self, topic: str, page_size: int) -> dict:
        body = {
            "langCode": "eng", "pageNumber": "1", "pageSize": str(page_size), "sortBy": "ISSUE_DATE_DESCENDING",
            "docSrchCriteriaDtoList": [{"fieldCode": "topic", "valueList": [topic]},
                                       {"fieldCode": "version", "valueList": ["current"]}],
        }
        request = urllib.request.Request(
            BASE + "/restapi/doc-search", data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json; charset=utf-8", "X-Requested-With": "XMLHttpRequest",
                     "Referer": f"{BASE}/eng/fltr-rslt/topic/{topic}"},
        )
        self._wait()
        with self.opener.open(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))


def candidates(client: Client, topics: list[str], per_topic: int) -> dict[str, list[dict]]:
    by_topic: dict[str, list[dict]] = {}
    for topic in topics:
        try:
            data = client.search(topic, per_topic * 3)  # x3: half the hits are Chinese versions
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"  {topic}: search failed ({exc}); skipped", file=sys.stderr)
            continue
        docs = [r for r in data.get("resultList") or []
                if str(r.get("docId", "")).endswith("-EN") and (r.get("docLongTitle") or "").strip()
                and (r.get("versionCode") or "").lower() == "current"]
        by_topic[topic] = docs
        name = docs[0]["docTopicSubtopicList"][0]["topicDesc"] if docs and docs[0].get("docTopicSubtopicList") else "?"
        print(f"  {topic} {name}: {data.get('totalRecordNumber', 0)} results, {len(docs)} usable English documents")
    return by_topic


def select(by_topic: dict[str, list[dict]], count: int) -> list[dict]:
    chosen: dict[str, dict] = {}
    depth = 0
    while len(chosen) < count and any(depth < len(docs) for docs in by_topic.values()):
        for docs in by_topic.values():
            if depth < len(docs) and docs[depth]["docId"] not in chosen:
                chosen[docs[depth]["docId"]] = docs[depth]
                if len(chosen) >= count:
                    break
        depth += 1
    return list(chosen.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "corpora" / "hkma_brdr")
    parser.add_argument("--topics", nargs="*", default=TOPICS, help="BRDR topic codes (default: all 31)")
    parser.add_argument("--per-topic", type=int, default=10, help="newest documents considered per topic")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between requests (be polite)")
    parser.add_argument("--max-mb", type=float, default=15, help="skip PDFs larger than this")
    parser.add_argument("--existing-only", action="store_true",
                        help="fetch metadata only and catalog the PDFs already in the folder (no downloads)")
    args = parser.parse_args()
    if args.delay < 0.5:
        parser.error("--delay below 0.5s is not allowed; the site's terms forbid disrupting it")

    docs_dir = args.out / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    client = Client(args.delay)
    print(f"Searching {len(args.topics)} topic(s) on {BASE} ...")
    client.get(BASE + "/eng/main")  # session cookie, as a browser would
    by_topic = candidates(client, args.topics, args.per_topic)
    if args.existing_only:
        have = {p.stem for p in docs_dir.glob("*.pdf")}
        found = {d["docId"]: d for docs in by_topic.values() for d in docs if d["docId"] in have}
        picked = list(found.values())
        missing = sorted(have - set(found))
        if missing:
            print(f"  no metadata found for {len(missing)} file(s) (catalogued without it): {', '.join(missing)}")
    else:
        picked = select(by_topic, args.count)
    print(f"Selected {len(picked)} documents; downloading to {docs_dir}")

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"documents": {}}
    catalog: dict[str, dict] = {}
    failed: list[str] = []
    for i, doc in enumerate(picked, start=1):
        doc_id = doc["docId"]
        file_name = f"{doc_id}.pdf"
        pdf_url = f"{BASE}/eng/doc-ldg/docId/getPdf/{doc_id}/{file_name}"
        target = docs_dir / file_name
        title = " ".join(doc["docLongTitle"].replace("</br>", " ").split())
        topics = sorted({f"{t['topicDesc']} - {t['subtopicDesc']}" for t in doc.get("docTopicSubtopicList") or []})
        if not target.exists():
            try:
                data = client.get(pdf_url, timeout=120)
            except (urllib.error.URLError, TimeoutError) as exc:
                print(f"  [{i}/{len(picked)}] {doc_id}: download failed ({exc})", file=sys.stderr)
                failed.append(doc_id)
                continue
            if not data.startswith(b"%PDF"):
                print(f"  [{i}/{len(picked)}] {doc_id}: not a PDF; skipped", file=sys.stderr)
                failed.append(doc_id)
                continue
            if len(data) > args.max_mb * 1024 * 1024:
                print(f"  [{i}/{len(picked)}] {doc_id}: {len(data) / 1e6:.1f} MB > --max-mb; skipped")
                failed.append(doc_id)
                continue
            target.write_bytes(data)
            print(f"  [{i}/{len(picked)}] {doc_id} {doc['docTypeCode']} {doc['issueDateStr']}: {title[:70]} ({len(data) // 1024} KB)")
        issue_date = (doc.get("issueDateStr") and datetime.strptime(doc["issueDateStr"], "%d %b %Y").date().isoformat()) or ""
        catalog[file_name] = {
            "title": title,
            "version": f"{doc['docTypeCode']} {doc_id}",
            "effective_date": issue_date,  # BRDR issue date; the document may state its own effective date
            "owner": "HKMA",
            "doc_type": doc.get("docTypeDesc") or doc["docTypeCode"],
            "topics": topics,
            "source_url": f"{BASE}/eng/doc-ldg/docId/{doc_id}",
            "attribution": ATTRIBUTION,
        }
        manifest["documents"][doc_id] = {**catalog[file_name], "pdf_url": pdf_url, "bytes": target.stat().st_size}

    (docs_dir / "catalog.yaml").write_text(
        "# Generated by scripts/fetch_hkma_brdr.py. " + ATTRIBUTION + "\n"
        "# Reproduced unmodified for non-commercial use under the HKMA terms of use.\n"
        + json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",  # JSON is valid YAML
        encoding="utf-8",
    )
    manifest.update({"fetched_at": datetime.now(timezone.utc).isoformat(), "source": BASE, "attribution": ATTRIBUTION,
                     "terms": f"{BASE}/eng/terms-and-conditions"})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # The app also expects structured tables; reuse the synthetic ones so `km ingest` works unchanged.
    structured = args.out / "structured"
    if not structured.exists():
        shutil.copytree(REPO_ROOT / "data" / "structured", structured)

    total = sum(p.stat().st_size for p in docs_dir.glob("*.pdf"))
    print(f"\nDone: {len(catalog)} PDFs in {docs_dir} ({total / 1e6:.1f} MB), {len(failed)} failed/skipped.")
    print(f"Next: KM_DATA_DIR={args.out} KM_VAR_DIR=var/hkma_brdr km ingest")
    return 0 if catalog else 1


if __name__ == "__main__":
    raise SystemExit(main())
