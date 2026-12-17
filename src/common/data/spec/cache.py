"""Once-per-spec mmap cache of loaded roles that returns data equal to loader.load_role."""

import dataclasses
import hashlib
import json
import mmap
import os
import pickle
import resource
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from common.data.languages import lang_codes
from common.data.sources import oldi_data
from common.utils import atomic_io
from common.data.spec import catalog, loader
from common.data.spec.checks import validate
from common.data.spec.schema import DataSpec, SpecError, spec_hash

FORMAT_VERSION = 1
LOCK_STALE_SECONDS = 1800.0
LOCK_POLL_SECONDS = 2.0


class CacheError(RuntimeError):
    """The cache for a role is missing, incomplete or outdated."""


def peak_rss_mb() -> float:
    """Return peak resident memory in MB (ru_maxrss is bytes on macOS, KB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


# --- keys and paths


def _effective_min_langs(role: str, min_langs: int | None) -> int:
    return min_langs if min_langs is not None else (2 if role == "tokenizer_train_anchor" else 1)


def _plan_sha(spec: DataSpec, role: str) -> str | None:
    ref = spec.role(role).plan
    if ref is None:
        return None
    path = os.path.expandvars(ref.path)
    if not os.path.exists(path):
        return "missing"
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cache_key(spec: DataSpec, role: str, langs: Iterable[str] | None = None, min_langs: int | None = None) -> dict[str, Any]:
    """Return the record of everything that changes the loaded data; its sha256 is the cache key."""
    return {"format": FORMAT_VERSION, "spec_hash": spec_hash(spec), "role": role,
            "langs": None if langs is None else sorted(set(langs)),
            "min_langs": _effective_min_langs(role, min_langs), "plan_sha256": _plan_sha(spec, role)}


def _key_sha(key: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def role_cache_dir(cache_dir: str, spec: DataSpec, role: str, langs: Iterable[str] | None = None, min_langs: int | None = None) -> str:
    name = role
    if langs is not None or min_langs is not None:
        name += "@" + _key_sha({"langs": None if langs is None else sorted(set(langs)), "min_langs": min_langs})[:8]
    return os.path.join(os.path.expandvars(cache_dir), spec_hash(spec), name)


def unit_view(spec: DataSpec, role: str, unit: str) -> DataSpec:
    """Return the spec with `role` cut to the declared part `unit`."""
    r = spec.role(role)
    kept = tuple(p for p in r.parts if p.name == unit)
    if not kept:
        raise SpecError(f"{role}: no part {unit!r} (has {[p.name for p in r.parts]})")
    return dataclasses.replace(spec, roles={**spec.roles, role: dataclasses.replace(r, parts=kept)})


def unit_key(spec: DataSpec, role: str, unit: str, langs: Iterable[str] | None = None, min_langs: int | None = None) -> dict[str, Any]:
    """Return the cache key of one declared part, independent of the other parts and roles."""
    view = unit_view(spec, role, unit)
    resolved = []
    for owner, part in view.resolved_parts(role):
        corpus = view.corpora[part.corpus]  # type: ignore[index]
        resolved.append({"owner": owner, "name": part.name, "source": corpus.source, "config": corpus.config,
                         "languages": part.languages if isinstance(part.languages, str) else list(part.languages),
                         "split": dataclasses.asdict(part.split), "caps": dataclasses.asdict(view.effective_caps(owner, part)),
                         "seed": view.role(owner).seed, "plan_sha256": _plan_sha(view, owner)})
    return {"format": FORMAT_VERSION, "kind": "part", "role": role, "unit": unit, "resolved": resolved,
            "langs": None if langs is None else sorted(set(langs)), "min_langs": _effective_min_langs(role, min_langs)}


def unit_cache_dir(cache_dir: str, key: Mapping[str, Any]) -> str:
    """Return the per-part cache directory shared by every spec containing an identical part."""
    return os.path.join(os.path.expandvars(cache_dir), "parts", _key_sha(key)[:16])


def _locate(spec: DataSpec, role: str, cache_dir: str, unit: str | None, langs: Any, min_langs: int | None) -> tuple[DataSpec, dict[str, Any], str]:
    """Return (spec, key record, cache dir) for a whole role or one part."""
    if unit is None:
        return spec, cache_key(spec, role, langs, min_langs), role_cache_dir(cache_dir, spec, role, langs, min_langs)
    key = unit_key(spec, role, unit, langs, min_langs)
    return unit_view(spec, role, unit), key, unit_cache_dir(cache_dir, key)


def _atomic_write_json(path: str, payload: Any) -> None:
    atomic_io.write_json(path, payload, tmp_suffix=f".tmp{os.getpid()}.{threading.get_ident()}", indent=1, sort_keys=True)


def read_done(rdir: str) -> dict[str, Any] | None:
    try:
        with open(os.path.join(rdir, "DONE")) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def cache_status(spec: DataSpec, role: str, cache_dir: str, **loader_kwargs: Any) -> dict[str, Any] | None:
    """Return the DONE record if the cache is complete and its key matches, else None."""
    _, key, rdir = _locate(spec, role, cache_dir, loader_kwargs.get("unit"), loader_kwargs.get("langs"), loader_kwargs.get("min_langs"))
    done = read_done(rdir)
    return done if done and done.get("key_sha256") == _key_sha(key) and done.get("format") == FORMAT_VERSION else None


# --- fill


class _Lock:
    """O_EXCL fill lock per role that is taken over once its mtime is older than LOCK_STALE_SECONDS."""

    def __init__(self, path: str) -> None:
        self.path = path

    def acquire(self, done: Callable[[], bool]) -> bool:
        """Return True with the lock held, or False if the role became DONE while waiting."""
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.time()}".encode())
                os.close(fd)
                return True
            except FileExistsError:
                if done():
                    return False
                try:
                    if time.time() - os.path.getmtime(self.path) > LOCK_STALE_SECONDS:
                        os.remove(self.path)
                        continue
                except FileNotFoundError:
                    continue
                time.sleep(LOCK_POLL_SECONDS)

    def touch(self) -> None:
        try:
            os.utime(self.path)
        except FileNotFoundError:
            pass

    def release(self) -> None:
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


def _encode(text: Any) -> tuple[bytes, int]:
    return (text.encode("utf-8"), 0) if isinstance(text, str) else (bytes(text), 1)


def _write_segment(seg_dir: str, name: str, items: list[tuple[int, str | None, int, int, dict[str, Any]]], norm_report: Any, extra: dict) -> None:
    """Write one segment's files, with name.json written last as the completion marker."""
    keys: list[str] = []
    key_idx: dict[str, int] = {}
    langs: list[str] = []
    lang_idx: dict[str, int] = {}
    pos, lang_local, cut, seen, nkeys, slot_key, slot_len, slot_bytes = [], [], [], [], [], [], [], []
    blobs: list[bytes] = []
    for position, lang, c, gs, group in items:
        pos.append(position)
        cut.append(c)
        seen.append(gs)
        if lang is None:
            lang_local.append(-1)
        else:
            lang_local.append(lang_idx.setdefault(lang, len(lang_idx)))
            if lang_local[-1] == len(langs):
                langs.append(lang)
        nkeys.append(len(group))
        for k, text in group.items():
            if k not in key_idx:
                key_idx[k] = len(keys)
                keys.append(k)
            slot_key.append(key_idx[k])
            raw, is_bytes = _encode(text)
            blobs.append(raw)
            slot_len.append(len(raw))
            slot_bytes.append(is_bytes)
    tag = f".tmp{os.getpid()}.{threading.get_ident()}"
    base = os.path.join(seg_dir, name)
    with open(base + ".bin" + tag, "wb") as f:
        f.write(b"".join(blobs))
    os.replace(base + ".bin" + tag, base + ".bin")
    with open(base + ".npz" + tag, "wb") as f:
        np.savez(f, pos=np.array(pos, dtype=np.int64), lang=np.array(lang_local, dtype=np.int32), cut=np.array(cut, dtype=np.int8), seen=np.array(seen, dtype=np.int32),
                 nkeys=np.array(nkeys, dtype=np.int32), slot_key=np.array(slot_key, dtype=np.int32),
                 slot_len=np.array(slot_len, dtype=np.int64), slot_bytes=np.array(slot_bytes, dtype=np.uint8))
    os.replace(base + ".npz" + tag, base + ".npz")
    with open(base + ".norm.pkl" + tag, "wb") as f:
        pickle.dump(norm_report, f)
    os.replace(base + ".norm.pkl" + tag, base + ".norm.pkl")
    _atomic_write_json(base + ".json", {"keys": keys, "langs": langs, "n_items": len(pos), "n_slots": len(slot_key),
                                       "bytes": int(sum(slot_len)), **extra})


def _parallel_group_loader(workers: int) -> loader.GroupLoader:
    """Like default_group_loader, but fetch the OLDI/FLORES/BOUQuET languages in a thread pool."""

    def load(source: str, hf_split: str | None) -> Iterable[Mapping[str, Any]]:
        if source == "oldi_seed":
            return oldi_data.load_oldi_seed("all", workers=workers)
        if source == "flores_plus":
            return oldi_data.load_flores_plus(split=hf_split or "dev", langs="all", workers=workers)
        if source == "bouquet":
            return (oldi_data.load_bouquet_dev("all", workers=workers) if hf_split == "dev"
                    else oldi_data.load_bouquet_test("all", workers=workers))
        return loader.default_group_loader(source, hf_split)

    return load


def _plan_tasks(spec: DataSpec, role: str, langs: Iterable[str] | None) -> list[dict[str, Any]]:
    """Return one fill entry per part with its source, kind, normalizer settings and languages."""
    parts = []
    for owner, part in spec.resolved_parts(role):
        source = spec.corpora[part.corpus].source  # type: ignore[index]
        info = catalog.source_info(source)
        part_langs = loader._part_languages(spec, part, source, langs)
        if info.kind == "stream" and part_langs is None:
            raise SpecError(f"{owner}.{part.name}: a stream source needs explicit languages (use '@mix...' or a list)")
        parts.append({"owner": owner, "part": part, "source": source, "kind": info.kind, "hint": None if info.kind == "stream" else info.hint,
                      "langs": part_langs})
    return parts


def _fill_stream_task(spec, pinfo, lang, stream_factory, budgets, seg_dir, name) -> None:
    owner, part = pinfo["owner"], pinfo["part"]
    report = loader.LoadReport(owner, spec_hash(spec))
    norm = lang_codes.Normalizer(None, keep_extension=pinfo["langs"] is None)
    gen = loader._stream_items(spec, owner, part, pinfo["source"], (lang,), stream_factory, norm, report, budgets)[lang]
    items = []
    try:
        while True:
            before = report.truncated.get(part.name)
            try:
                item = next(gen)
            except StopIteration:
                break
            after = report.truncated.get(part.name)
            cut = -1 if after is None else after - (before or 0)
            items.append((item.position, item.lang, cut, norm.report.groups_seen, item.group))
    finally:
        gen.close()  # Release the HF stream and its buffers now, not at GC time.
    _write_segment(seg_dir, name, items, norm.report, {"part": part.name, "lang": lang})


def _fill_split_task(spec, pinfo, group_loader, min_langs, seg_dir, name) -> None:
    owner, part = pinfo["owner"], pinfo["part"]
    norm = lang_codes.Normalizer(pinfo["hint"], keep_extension=pinfo["langs"] is None)
    items = [(it.position, it.lang, -1, 0, it.group)
             for it in loader._split_items(spec, owner, part, pinfo["source"], pinfo["langs"], group_loader, norm, min_langs)]
    _write_segment(seg_dir, name, items, norm.report, {"part": part.name, "lang": None})


def _merge_norm(reports: list[Any]) -> dict[str, Any]:
    merged = lang_codes.NormalizationReport()
    for r in reports:
        merged.resolutions.update(r.resolutions)
        merged.collisions.extend(r.collisions)
        merged.groups_seen += r.groups_seen
        merged.keys_dropped.update(r.keys_dropped)
    return json.loads(json.dumps(merged.to_dict()))


def _finalize(rdir: str, spec: DataSpec, role: str, plan: list[dict[str, Any]], seg_names: dict[tuple[int, int], str]) -> dict[str, Any]:
    """Concatenate the segments into texts.bin, index.npz and manifest.json atomically and return the totals."""
    seg_dir = os.path.join(rdir, "segments")
    key_table: dict[str, int] = {}
    lang_table: dict[str, int] = {}
    cols: dict[str, list[np.ndarray]] = {c: [] for c in ("pos", "lang", "cut", "seen", "nkeys", "slot_key", "slot_len", "slot_bytes")}
    segs, parts_meta, normalization = [], [], {}
    n_items = 0
    tmp = f".tmp{os.getpid()}"
    with open(os.path.join(rdir, "texts.bin" + tmp), "wb") as out:
        for pi, p in enumerate(plan):
            seg_start = len(segs)
            norm_reports = []
            for si in range(len(p["langs"]) if p["kind"] == "stream" else 1):
                base = os.path.join(seg_dir, seg_names[(pi, si)])
                with open(base + ".json") as f:
                    meta = json.load(f)
                arrs = np.load(base + ".npz")
                kmap = np.array([key_table.setdefault(k, len(key_table)) for k in meta["keys"]], dtype=np.int32)
                lmap = np.array([lang_table.setdefault(x, len(lang_table)) for x in meta["langs"]] + [-1], dtype=np.int32)
                cols["pos"].append(arrs["pos"])
                cols["lang"].append(lmap[arrs["lang"]])  # Local -1 indexes the trailing -1 entry.
                cols["cut"].append(arrs["cut"])
                cols["seen"].append(arrs["seen"])
                cols["nkeys"].append(arrs["nkeys"])
                cols["slot_key"].append(kmap[arrs["slot_key"]] if len(arrs["slot_key"]) else arrs["slot_key"])
                cols["slot_len"].append(arrs["slot_len"])
                cols["slot_bytes"].append(arrs["slot_bytes"])
                with open(base + ".bin", "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 22)
                with open(base + ".norm.pkl", "rb") as f:
                    norm_reports.append(pickle.load(f))
                segs.append({"part": pi, "lang": meta["lang"], "item_start": n_items, "item_end": n_items + meta["n_items"]})
                n_items += meta["n_items"]
            parts_meta.append({"name": p["part"].name, "owner": p["owner"], "source": p["source"], "kind": p["kind"],
                               "langs": list(p["langs"]) if p["kind"] == "stream" else None, "seg_start": seg_start, "seg_end": len(segs)})
            normalization[p["part"].name] = _merge_norm(norm_reports) if norm_reports else lang_codes.NormalizationReport().to_dict()
        total_bytes = out.tell()
    os.replace(os.path.join(rdir, "texts.bin" + tmp), os.path.join(rdir, "texts.bin"))
    arr = {c: (np.concatenate(v) if v else np.zeros(0, dtype=np.int64)) for c, v in cols.items()}
    key_start = np.zeros(n_items + 1, dtype=np.int64)
    np.cumsum(arr["nkeys"], out=key_start[1:])
    slot_off = np.zeros(len(arr["slot_len"]) + 1, dtype=np.int64)
    np.cumsum(arr["slot_len"], out=slot_off[1:])
    with open(os.path.join(rdir, "index.npz" + tmp), "wb") as f:
        np.savez(f, pos=arr["pos"], lang=arr["lang"], cut=arr["cut"], seen=arr["seen"], key_start=key_start, slot_key=arr["slot_key"],
                 slot_off=slot_off, slot_bytes=arr["slot_bytes"])
    os.replace(os.path.join(rdir, "index.npz" + tmp), os.path.join(rdir, "index.npz"))
    _atomic_write_json(os.path.join(rdir, "manifest.json"), {
        "format": FORMAT_VERSION, "role": role, "parts": parts_meta, "segs": segs, "keys": list(key_table), "langs": list(lang_table),
        "normalization": normalization})
    return {"items": n_items, "texts": int(len(arr["slot_len"])), "bytes": int(total_bytes), "segments": len(segs)}


def fill_role_cache(spec: DataSpec, role: str, cache_dir: str, workers: int = 8, force: bool = False,
                    log: Callable[[str], None] | None = None, unit: str | None = None, **loader_kwargs: Any) -> dict[str, Any]:
    """Load `role` into the cache once, resumably and safe against concurrent fillers, and return its DONE record.

    Args:
        workers: threads fetching languages.
        unit: cache only this declared part, under a key independent of the other parts.
        loader_kwargs: as for loader.load_role (`order` is ignored).
    """
    log = log or (lambda m: None)
    langs, min_langs = loader_kwargs.get("langs"), loader_kwargs.get("min_langs")
    langs = None if langs is None else tuple(langs)
    if loader_kwargs.get("validate_spec", True):
        validate(spec).raise_if_errors()
    full_hash = spec_hash(spec)
    spec, key, rdir = _locate(spec, role, cache_dir, unit, langs, min_langs)
    key_sha = _key_sha(key)
    os.makedirs(rdir, exist_ok=True)

    def complete() -> bool:
        d = read_done(rdir)
        return bool(d) and d.get("key_sha256") == key_sha

    if complete() and not force:
        return read_done(rdir)  # type: ignore[return-value]
    lock = _Lock(os.path.join(rdir, "fill.lock"))
    if not lock.acquire(lambda: complete() and not force):
        return read_done(rdir)  # type: ignore[return-value]
    t0 = time.time()
    try:
        if force:
            for stale in ("DONE", "texts.bin", "index.npz", "manifest.json"):
                if os.path.exists(os.path.join(rdir, stale)):
                    os.remove(os.path.join(rdir, stale))
            shutil.rmtree(os.path.join(rdir, "segments"), ignore_errors=True)
        elif read_done(rdir) is not None:  # A DONE with a different key means outdated data, so its segments are never reused.
            os.remove(os.path.join(rdir, "DONE"))
            shutil.rmtree(os.path.join(rdir, "segments"), ignore_errors=True)
        seg_dir = os.path.join(rdir, "segments")
        os.makedirs(seg_dir, exist_ok=True)
        key_file = os.path.join(seg_dir, "KEY")  # Segments belong to one key; a different key wipes them.
        if os.path.exists(key_file) and open(key_file).read().strip() != key_sha:
            shutil.rmtree(seg_dir)
            os.makedirs(seg_dir)
        with open(os.path.join(seg_dir, "KEY"), "w") as f:
            f.write(key_sha)
        plan = _plan_tasks(spec, role, langs)
        stream_factory = loader_kwargs.get("stream_factory") or loader.default_stream_factory
        group_loader = loader_kwargs.get("group_loader") or _parallel_group_loader(workers)
        min_l = _effective_min_langs(role, min_langs)
        budgets = None
        tasks: list[tuple[tuple[int, int], Callable[[], None]]] = []
        seg_names: dict[tuple[int, int], str] = {}
        for pi, p in enumerate(plan):
            if p["kind"] == "stream":
                if spec.effective_caps(p["owner"], p["part"]).plan_fraction is not None and budgets is None:
                    budgets = loader.plan_budgets(spec, p["owner"])
                for si, lang in enumerate(p["langs"]):
                    name = f"{pi:03d}_{si:05d}"
                    seg_names[(pi, si)] = name
                    tasks.append(((pi, si), lambda p=p, lang=lang, name=name: _fill_stream_task(spec, p, lang, stream_factory, budgets, seg_dir, name)))
            else:
                name = f"{pi:03d}_split"
                seg_names[(pi, 0)] = name
                tasks.append(((pi, 0), lambda p=p, name=name: _fill_split_task(spec, p, group_loader, min_l, seg_dir, name)))
        pending = [t for t in tasks if not os.path.exists(os.path.join(seg_dir, seg_names[t[0]] + ".json"))]
        # Split tasks first: they are the long poles.
        pending.sort(key=lambda t: plan[t[0][0]]["kind"] == "stream")
        log(f"{role}: {len(tasks)} tasks, {len(tasks) - len(pending)} already cached, {len(pending)} to fetch with {workers} workers")
        done_n = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(fn) for _, fn in pending]
            try:
                for fut in futures:
                    fut.result()
                    lock.touch()
                    done_n += 1
                    if done_n % 50 == 0:
                        log(f"{role}: {done_n}/{len(pending)} fetched")
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
        totals = _finalize(rdir, spec, role, plan, seg_names)
        payload = {"format": FORMAT_VERSION, "key": key, "key_sha256": key_sha, "spec_hash": full_hash, "role": role, "unit": unit,
                   **totals, "workers": workers, "fill_seconds": round(time.time() - t0, 3), "peak_rss_mb": round(peak_rss_mb(), 1),
                   "code_version": _code_version(), "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        shutil.rmtree(seg_dir, ignore_errors=True)
        _atomic_write_json(os.path.join(rdir, "DONE"), payload)  # LAST
        return payload
    finally:
        lock.release()


def _code_version() -> str:
    try:
        from common.utils import run_info

        return str(run_info.git_info().get("commit") or "unknown")
    except Exception:  # noqa: BLE001  informational only
        return "unknown"


# --- lazy read side


class _Store:
    """The mmapped texts.bin and index arrays of one cached role."""

    def __init__(self, rdir: str) -> None:
        with open(os.path.join(rdir, "manifest.json")) as f:
            self.manifest = json.load(f)
        idx = np.load(os.path.join(rdir, "index.npz"))
        self.pos, self.lang, self.cut, self.seen = idx["pos"], idx["lang"], idx["cut"], idx["seen"]
        self.key_start, self.slot_key, self.slot_off, self.slot_bytes = idx["key_start"], idx["slot_key"], idx["slot_off"], idx["slot_bytes"]
        self.keys: list[str] = self.manifest["keys"]
        self.langs: list[str] = self.manifest["langs"]
        path = os.path.join(rdir, "texts.bin")
        self._file = open(path, "rb")
        self.buf: Any = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(path) else b""
        segs = self.manifest["segs"]
        self.item_seg = np.zeros(len(self.pos), dtype=np.int32)
        for i, s in enumerate(segs):
            self.item_seg[s["item_start"]:s["item_end"]] = i

    def text(self, slot: int, as_str: bool = True) -> Any:
        raw = bytes(self.buf[int(self.slot_off[slot]):int(self.slot_off[slot + 1])])
        return raw.decode("utf-8") if (as_str and not self.slot_bytes[slot]) else raw

    def slot_range(self, item: int) -> tuple[int, int]:
        return int(self.key_start[item]), int(self.key_start[item + 1])

    def group_dict(self, item: int) -> dict[str, Any]:
        a, b = self.slot_range(item)
        return {self.keys[int(self.slot_key[s])]: self.text(s) for s in range(a, b)}  # str, or bytes for bytes slots


class LazyGroup(Mapping):
    """{lang: text} of one cached item that decodes a text only when read."""

    __slots__ = ("_store", "_item", "_index")

    def __init__(self, store: _Store, item: int) -> None:
        self._store, self._item = store, item
        self._index: dict[str, int] | None = None

    def _slots(self) -> dict[str, int]:
        if self._index is None:
            a, b = self._store.slot_range(self._item)
            self._index = {self._store.keys[int(self._store.slot_key[s])]: s for s in range(a, b)}
        return self._index

    def __getitem__(self, key: str) -> Any:
        return self._store.text(self._slots()[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._slots())

    def __len__(self) -> int:
        a, b = self._store.slot_range(self._item)
        return b - a

    def __repr__(self) -> str:
        return f"LazyGroup({dict(self)!r})"


class _LazySeq(Sequence):
    def _norm(self, i: int) -> int:
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        return i

    def __iter__(self) -> Iterator[Any]:
        for i in range(len(self)):
            yield self[i]


class LazyGroups(_LazySeq):
    """List-like of LazyGroup in the role's item order."""

    def __init__(self, store: _Store, sel: np.ndarray) -> None:
        self._store, self._sel = store, sel

    def __len__(self) -> int:
        return len(self._sel)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return LazyGroup(self._store, int(self._sel[self._norm(i)]))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None  # type: ignore[assignment]


class LazyTexts(_LazySeq):
    """List-like of one language's texts, with append() for FantaTrainer._report_context."""

    def __init__(self, store: _Store, slots: np.ndarray) -> None:
        self._store, self._slots, self._extra = store, slots, []

    def __len__(self) -> int:
        return len(self._slots) + len(self._extra)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        i = self._norm(i)
        if i >= len(self._slots):
            return self._extra[i - len(self._slots)]
        raw = self._store.text(int(self._slots[i]), as_str=False)
        return raw if isinstance(raw, str) else raw.decode("utf-8", "replace")

    def append(self, text: Any) -> None:
        self._extra.append(text)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None  # type: ignore[assignment]


class LazyItems(_LazySeq):
    """List-like of loader.Item built on access, equal to a list of Items."""

    def __init__(self, store: _Store, sel: np.ndarray, role: str) -> None:
        self._store, self._sel, self._role = store, sel, role
        self._parts = store.manifest["parts"]
        self._seg_part = np.array([s["part"] for s in store.manifest["segs"]], dtype=np.int32)

    def __len__(self) -> int:
        return len(self._sel)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        s = int(self._sel[self._norm(i)])
        st = self._store
        part = self._parts[int(self._seg_part[st.item_seg[s]])]
        lang = int(st.lang[s])
        return loader.Item(part["owner"], part["name"], part["source"], int(st.pos[s]), st.group_dict(s), None if lang < 0 else st.langs[lang])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and len(self) == len(other) and all(a == b for a, b in zip(self, other))

    __hash__ = None  # type: ignore[assignment]


class CachedRoleData(loader.RoleData):
    """loader.RoleData with lazily decoded items."""

    def __init__(self, items: LazyItems, report: loader.LoadReport, store: _Store, sel: np.ndarray, info: dict[str, Any]) -> None:
        super().__init__(items, report)  # type: ignore[arg-type]
        self._store, self._sel, self.cache_info = store, sel, info

    def groups(self) -> LazyGroups:  # type: ignore[override]
        return LazyGroups(self._store, self._sel)

    def texts_by_language(self) -> dict[str, LazyTexts]:
        st, sel = self._store, self._sel
        starts, ends = st.key_start[sel], st.key_start[sel + 1]
        counts = ends - starts
        slots = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts) + np.arange(int(counts.sum()))
        keys = st.slot_key[slots]
        order = np.argsort(keys, kind="stable")  # Stable: item order within a language is the role's item order.
        slots, keys = slots[order], keys[order]
        out: dict[str, LazyTexts] = {}
        bounds = np.flatnonzero(np.diff(keys)) + 1 if len(keys) else np.array([], dtype=np.int64)
        for chunk in np.split(np.arange(len(keys)), bounds) if len(keys) else []:
            out[st.keys[int(keys[chunk[0]])]] = LazyTexts(st, slots[chunk])
        return out

    def __eq__(self, other: object) -> bool:
        return isinstance(other, loader.RoleData) and self.items == other.items and self.report == other.report

    __hash__ = None  # type: ignore[assignment]


def _select(spec: DataSpec, store: _Store, order: str) -> np.ndarray:
    """Return the storage indices of the items load_role would yield, in its order."""
    segs, chunks = store.manifest["segs"], []
    for pi, p in enumerate(store.manifest["parts"]):
        a, b = p["seg_start"], p["seg_end"]
        if p["kind"] != "stream":
            chunks.append(np.arange(segs[a]["item_start"], segs[a]["item_end"]) if b > a else np.zeros(0, dtype=np.int64))
            continue
        start = segs[a]["item_start"] if b > a else 0
        counts = np.array([segs[i]["item_end"] - segs[i]["item_start"] for i in range(a, b)], dtype=np.int64)
        if order == "interleaved":
            seg_of = np.repeat(np.arange(len(counts)), counts)
            rank = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
            idx = start + np.lexsort((seg_of, rank))
        else:
            by_lang = sorted(range(a, b), key=lambda i: segs[i]["lang"])
            idx = np.concatenate([np.arange(segs[i]["item_start"], segs[i]["item_end"]) for i in by_lang]) if by_lang else np.zeros(0, dtype=np.int64)
        cap = spec.effective_caps(p["owner"], _part_of(spec, p)).max_groups
        chunks.append(idx[:cap] if cap else idx)
    return np.concatenate(chunks).astype(np.int64) if chunks else np.zeros(0, dtype=np.int64)


def _part_of(spec: DataSpec, p: Mapping[str, Any]) -> Any:
    for owner, part in spec.resolved_parts(p["owner"]):
        if part.name == p["name"] and owner == p["owner"]:
            return part
    raise CacheError(f"part {p['name']!r} of {p['owner']!r} is not in the spec")


def _report(spec: DataSpec, role: str, store: _Store, sel: np.ndarray) -> loader.LoadReport:
    """Rebuild the LoadReport iter_role would produce for the selected items."""
    rep = loader.LoadReport(role, spec_hash(spec))
    parts = store.manifest["parts"]
    part_of_item = np.array([s["part"] for s in store.manifest["segs"]], dtype=np.int32)[store.item_seg[sel]] if len(sel) else np.zeros(0, dtype=np.int32)
    for pi, p in enumerate(parts):
        mine = sel[part_of_item == pi]
        if len(mine):
            rep.items[p["name"]] = int(len(mine))
            counts = rep.languages.setdefault(p["name"], {})
            nbytes = rep.bytes.setdefault(p["name"], {})
            starts, ends = store.key_start[mine], store.key_start[mine + 1]
            n = ends - starts
            slots = np.repeat(starts - (np.cumsum(n) - n), n) + np.arange(int(n.sum()))
            keys = store.slot_key[slots]
            lens = store.slot_off[slots + 1] - store.slot_off[slots]
            for k in np.unique(keys):
                m = keys == k
                counts[store.keys[int(k)]] = int(m.sum())
                nbytes[store.keys[int(k)]] = int(lens[m].sum())
        if p["kind"] == "stream" and len(mine):
            for li in np.unique(store.lang[mine]):
                pos = store.pos[mine[store.lang[mine] == li]]
                rep.ranges.setdefault(p["name"], {})[store.langs[int(li)]] = [int(pos.min()), int(pos.max()) + 1]
            cuts = store.cut[mine]
            if (cuts >= 0).any():
                rep.truncated[p["name"]] = int(cuts[cuts >= 0].sum())
        norm = store.manifest["normalization"][p["name"]]
        a, b = p["seg_start"], p["seg_end"]
        total = sum(store.manifest["segs"][i]["item_end"] - store.manifest["segs"][i]["item_start"] for i in range(a, b))
        if p["kind"] == "stream" and len(mine) < total:  # max_groups cut the interleaved stream short: only the pulled rows were seen.
            last = {int(li): int(store.seen[mine[store.lang[mine] == li][-1]]) for li in np.unique(store.lang[mine])}
            norm = {**norm, "groups_seen": sum(last.values())}
        rep.normalization[p["name"]] = norm
    return rep


def load_role_cached(spec: DataSpec, role: str, cache_dir: str, **loader_kwargs: Any) -> CachedRoleData:
    """loader.load_role served from the cache, raising CacheError if it is missing or outdated."""
    langs, min_langs = loader_kwargs.get("langs"), loader_kwargs.get("min_langs")
    langs = None if langs is None else tuple(langs)
    unit = loader_kwargs.get("unit")
    full_hash = spec_hash(spec)
    spec, _, rdir = _locate(spec, role, cache_dir, unit, langs, min_langs)
    done = cache_status(spec, role, cache_dir, langs=langs, min_langs=min_langs, unit=unit)
    if done is None:
        what = f"role {role!r}" + (f" part {unit!r}" if unit else "")
        raise CacheError(
            f"spec cache for {what} is missing, incomplete or stale at {rdir} (spec hash {full_hash[:12]}). Fill it first: "
            f"python -m scripts.data_prep.fill_spec_cache --spec <spec.yml> --cache-dir {cache_dir} --roles {role}")
    store = _Store(rdir)
    sel = _select(spec, store, loader_kwargs.get("order", "interleaved"))
    report = _report(spec, role, store, sel)
    info = {"dir": rdir, "key_sha256": done["key_sha256"], "spec_hash": done["spec_hash"], "unit": unit, "format": done["format"],
            "items": done["items"], "bytes": done["bytes"], "completed_at": done["completed_at"], "code_version": done.get("code_version")}
    return CachedRoleData(LazyItems(store, sel, role), report, store, sel, info)
