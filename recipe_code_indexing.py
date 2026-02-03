from __future__ import annotations
import ast
import csv
import gzip
import heapq
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class BuildConfig:
    inputCsv: Path = Path("data_recipes/recipes_data.csv")
    outDir: Path = Path("out")
    chunkSize: int = 1000
    flushDocs: int = 50000
    maxDocs: Optional[int] = 200000
    minTokenLen: int = 2
    keepNumbers: bool = True
    indexInstructions: bool = False
    shardCount: int = 16
    storeDocstore: bool = True


STOPWORDS = {
    "a","an","the","and","or","but","if","then","else","for","of","to","in","on","at","by","with","without",
    "is","are","was","were","be","been","being","this","that","these","those","it","its","into","from","as",
    "your","you","we","they","their","our","my","i"
}

TOKENRE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

FRACTIONS = {
    "½": "1/2", "⅓": "1/3", "⅔": "2/3",
    "¼": "1/4", "¾": "3/4",
    "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8",
}


def normalizeUnicode(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    for k, v in FRACTIONS.items():
        text = text.replace(k, v)
    return unicodedata.normalize("NFKC", text)


def stripAccents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def textToknize(text: str, *, minLen: int, keepNumbers: bool) -> List[str]:
    if not text:
        return []
    text = stripAccents(normalizeUnicode(text)).lower()
    toks = TOKENRE.findall(text)

    out: List[str] = []
    for t in toks:
        if len(t) < minLen:
            continue
        if t in STOPWORDS:
            continue
        if not keepNumbers and any(ch.isdigit() for ch in t):
            continue
        out.append(t)
    return out


def coerceToText(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value)


def parseMaybeListString(s: str) -> str:
    s = s.strip()
    if not s:
        return ""
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple)):
                parts = [coerceToText(x).strip() for x in obj if coerceToText(x).strip()]
                return "\n".join(parts)
        except Exception:
            return s
    return s


def sniffColumns(csvPath: Path) -> List[str]:
    with csvPath.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    return header


def pickFirstExisting(cols: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    cset = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cset:
            return cset[cand.lower()]
    return None


@dataclass(frozen=True)
class ColumnMap:
    title: Optional[str]
    ingredients: Optional[str]
    instructions: Optional[str]
    url: Optional[str]
    image: Optional[str]
    time: Optional[str]


def detectColumnMap(cols: Sequence[str]) -> ColumnMap:
    title = pickFirstExisting(cols, ["title", "name", "recipe_name"])
    ingredients = pickFirstExisting(cols, ["ingredients", "ingredient", "recipe_ingredients"])
    instructions = pickFirstExisting(cols, ["instructions", "directions", "steps", "method"])
    url = pickFirstExisting(cols, ["url", "source_url", "recipe_url", "link"])
    image = pickFirstExisting(cols, ["image", "image_url", "picture", "photo"])
    timeCol = pickFirstExisting(cols, ["total_time", "cook_time", "prep_time", "minutes", "time"])
    return ColumnMap(title, ingredients, instructions, url, image, timeCol)


def shardId(term: str, shardCount: int) -> int:
    b = term.encode("utf-8", errors="ignore")
    return (b[0] if b else 0) % shardCount


def ensureDirs(cfg: BuildConfig) -> None:
    (cfg.outDir / "runs").mkdir(parents=True, exist_ok=True)
    (cfg.outDir / "index").mkdir(parents=True, exist_ok=True)


def writeJsonlGz(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def readJsonlGz(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def flushRuns(
    cfg: BuildConfig,
    runNo: int,
    shardTermPostings: List[Dict[str, List[Tuple[int, int]]]],
) -> None:
    runsRoot = cfg.outDir / "runs"
    for sid in range(cfg.shardCount):
        termMap = shardTermPostings[sid]
        if not termMap:
            continue

        items: List[dict] = []
        for term, postings in termMap.items():
            postings.sort(key=lambda x: x[0])
            items.append({"term": term, "postings": postings})
        items.sort(key=lambda x: x["term"])

        shardDir = runsRoot / f"shard_{sid:02d}"
        outPath = shardDir / f"run_{runNo:05d}.jsonl.gz"
        writeJsonlGz(outPath, items)

        termMap.clear()


def mergeRunsForShard(cfg: BuildConfig, sid: int) -> None:
    runsDir = cfg.outDir / "runs" / f"shard_{sid:02d}"
    runFiles = sorted(runsDir.glob("run_*.jsonl.gz"))
    if not runFiles:
        return

    iters = [readJsonlGz(p) for p in runFiles]

    heap: List[Tuple[str, int, dict]] = []
    for i, it in enumerate(iters):
        try:
            row = next(it)
            heap.append((row["term"], i, row))
        except StopIteration:
            pass
    heapq.heapify(heap)

    outPath = cfg.outDir / "index" / f"shard_{sid:02d}.jsonl.gz"
    outPath.parent.mkdir(parents=True, exist_ok=True)

    def emit(term: str, postingsAccum: List[List[int]], f) -> None:
        postingsAccum.sort(key=lambda x: x[0])

        merged: List[List[int]] = []
        lastDoc: Optional[int] = None
        lastTf = 0
        for docId, tf in postingsAccum:
            if lastDoc is None or docId != lastDoc:
                if lastDoc is not None:
                    merged.append([lastDoc, lastTf])
                lastDoc = docId
                lastTf = tf
            else:
                lastTf += tf
        if lastDoc is not None:
            merged.append([lastDoc, lastTf])

        f.write(json.dumps({"term": term, "postings": merged}, ensure_ascii=False) + "\n")

    with gzip.open(outPath, "wt", encoding="utf-8") as f:
        currentTerm: Optional[str] = None
        postingsAccum: List[List[int]] = []

        while heap:
            term, src, row = heapq.heappop(heap)

            if currentTerm is None:
                currentTerm = term

            if term != currentTerm:
                emit(currentTerm, postingsAccum, f)
                currentTerm = term
                postingsAccum = []

            postingsAccum.extend(row["postings"])

            try:
                nxt = next(iters[src])
                heapq.heappush(heap, (nxt["term"], src, nxt))
            except StopIteration:
                pass

        if currentTerm is not None and postingsAccum:
            emit(currentTerm, postingsAccum, f)


def mergeAllShards(cfg: BuildConfig) -> None:
    for sid in range(cfg.shardCount):
        mergeRunsForShard(cfg, sid)


def buildLogicalViewForRow(
    row: dict,
    cmap: ColumnMap,
    cfg: BuildConfig,
) -> Tuple[dict, Dict[str, int]]:
    titleRaw = parseMaybeListString(coerceToText(row.get(cmap.title))) if cmap.title else ""
    ingRaw = parseMaybeListString(coerceToText(row.get(cmap.ingredients))) if cmap.ingredients else ""
    insRaw = parseMaybeListString(coerceToText(row.get(cmap.instructions))) if cmap.instructions else ""

    titleToks = textToknize(titleRaw, minLen=cfg.minTokenLen, keepNumbers=cfg.keepNumbers)
    ingToks = textToknize(ingRaw, minLen=cfg.minTokenLen, keepNumbers=cfg.keepNumbers)
    insToks = textToknize(insRaw, minLen=cfg.minTokenLen, keepNumbers=cfg.keepNumbers)

    tf: Dict[str, int] = {}

    def addAll(prefix: str, toks: List[str]) -> None:
        for t in toks:
            key = f"{prefix}{t}"
            tf[key] = tf.get(key, 0) + 1

    addAll("t:", titleToks)
    addAll("i:", ingToks)
    if cfg.indexInstructions:
        addAll("s:", insToks)

    for t in titleToks:
        tf[t] = tf.get(t, 0) + 1
    for t in ingToks:
        tf[t] = tf.get(t, 0) + 1

    ingredientSet = sorted(set(ingToks))

    docMeta = {
        "title": titleRaw,
        "url": coerceToText(row.get(cmap.url)) if cmap.url else "",
        "image": coerceToText(row.get(cmap.image)) if cmap.image else "",
        "time": coerceToText(row.get(cmap.time)) if cmap.time else "",
        "ingredients_raw": ingRaw,
        "instructions_raw": insRaw,
        "title_tokens": titleToks,
        "ingredient_tokens": ingToks,
        "instruction_tokens": insToks,
        "ingredient_set": ingredientSet,
        "len_title": len(titleToks),
        "len_ingredients": len(ingToks),
        "len_instructions": len(insToks),
    }
    return docMeta, tf


def buildIndex(cfg: BuildConfig) -> None:
    ensureDirs(cfg)

    if not cfg.inputCsv.exists():
        raise FileNotFoundError(f"Missing input: {cfg.inputCsv}")

    cols = sniffColumns(cfg.inputCsv)
    if not cols:
        raise RuntimeError("Can't read CSV header.")

    cmap = detectColumnMap(cols)
    print("Detected column map:", cmap)

    usecols = [c for c in [cmap.title, cmap.ingredients, cmap.instructions, cmap.url, cmap.image, cmap.time] if c]
    if not usecols:
        raise RuntimeError(" Usable columns isn't there. Print the header and do it manually.")

    docstorePath = cfg.outDir / "docs.jsonl.gz"
    docstoreF = gzip.open(docstorePath, "wt", encoding="utf-8") if cfg.storeDocstore else None

    shardTermPostings: List[Dict[str, List[Tuple[int, int]]]] = [dict() for _ in range(cfg.shardCount)]

    docId = 0
    runNo = 0
    docsSinceFlush = 0
    t0 = time.time()

    try:
        reader = pd.read_csv(
            cfg.inputCsv,
            usecols=usecols,
            chunksize=cfg.chunkSize,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
            on_bad_lines="skip",
        )

        for chunkI, df in enumerate(reader):
            records = df.to_dict(orient="records")

            for r in records:
                if cfg.maxDocs is not None and docId >= cfg.maxDocs:
                    break

                meta, tfMap = buildLogicalViewForRow(r, cmap, cfg)
                meta["doc_id"] = docId

                if docstoreF is not None:
                    docstoreF.write(json.dumps(meta, ensure_ascii=False) + "\n")

                for term, tfv in tfMap.items():
                    sid = shardId(term, cfg.shardCount)
                    m = shardTermPostings[sid]
                    if term not in m:
                        m[term] = [(docId, tfv)]
                    else:
                        m[term].append((docId, tfv))

                docId += 1
                docsSinceFlush += 1

                if docsSinceFlush >= cfg.flushDocs:
                    flushRuns(cfg, runNo, shardTermPostings)
                    runNo += 1
                    docsSinceFlush = 0

            elapsed = time.time() - t0
            rate = docId / elapsed if elapsed > 0 else 0.0
            print(f"[chunk {chunkI:05d}] docs={docId:,}  runs={runNo:,}  rate={rate:,.1f} docs/s")

            if cfg.maxDocs is not None and docId >= cfg.maxDocs:
                break

        if docsSinceFlush > 0:
            flushRuns(cfg, runNo, shardTermPostings)
            runNo += 1

    finally:
        if docstoreF is not None:
            docstoreF.close()

    print(f"Finished runs: docs={docId:,}  total_runs={runNo:,}")
    print("The merging runs")
    mergeAllShards(cfg)
    print("Finished:", (cfg.outDir / "index").resolve())
    if cfg.storeDocstore:
        print("Docstore:", docstorePath.resolve())


def main() -> None:
    cfg = BuildConfig()
    buildIndex(cfg)


if __name__ == "__main__":
    main()
