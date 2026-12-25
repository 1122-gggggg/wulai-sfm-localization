"""`acam`: videos in, localizable map (plus a transfer bundle) out."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__, engine_check, plan, runner
from .calibration import load_calibration
from .config import REPO, Paths, load_paths
from .hw import GIB, format_gpu_processes, free_bytes, gpu, gpu_free_mib, gpu_processes, read_meminfo, scope_available
from .report import to_markdown
from .videos import aspect_mismatches, find_videos, probe

COMMANDS = {"map", "doctor", "pack", "localize", "setup", "export-site"}
MIN_AVAILABLE_GIB = 10
OPTIONAL_ROWS = ("memory cgroup", "gpu memory free")  # reported, never block a run


def say(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------- doctor
def doctor(paths: Paths) -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []
    for name, path in paths.required_files().items():
        rows.append((name, path.exists(), str(path)))
    gpu_info = gpu()
    rows.append(("gpu", gpu_info is not None, json.dumps(gpu_info) if gpu_info else "nvidia-smi found no GPU"))
    mem = read_meminfo()
    rows.append(("ram>=24GiB", mem.total >= 24 * GIB,
                 f"{mem.total / GIB:.1f} GiB total, {mem.available / GIB:.1f} available, swap {mem.swap_total / GIB:.1f}"))
    rows.append(("ffmpeg/ffprobe", bool(subprocess.run("command -v ffprobe ffmpeg", shell=True, capture_output=True).stdout), ""))
    status = engine_check.probe(str(paths.python), env=runner.engine_env(paths))
    facts = status.facts
    rows.append(("engine python (torch+cuda, pycolmap)", bool(facts.get("cuda")) and "pycolmap" in facts,
                 status.summary()))
    if "torch" in facts:
        rows.append(("gluemap + pygluemap (patched build, pybind ABI)", status.ok,
                     "ok" if status.ok else "; ".join(status.problems)))
    rows.append(("memory cgroup (systemd-run --user)", scope_available(), "optional: protects the host from OOM"))
    if gpu_info:
        busy = gpu_processes()
        rows.append(("gpu memory free now", True, f"{gpu_free_mib() or 0} MiB free"
                     + (f"; in use by {format_gpu_processes(busy)}" if busy else "") + " (informational)"))
    return rows


def cmd_doctor(args: argparse.Namespace) -> int:
    rows = doctor(load_paths())
    for name, ok, detail in rows:
        # A missing optional feature must not read as a failed install.
        status = "ok" if ok else "略過（選配，不影響使用）" if name.startswith(OPTIONAL_ROWS) else "FAIL"
        say(f"  [{status}] {name}: {detail}")
    blockers = [name for name, ok, _ in rows if not ok and not name.startswith(OPTIONAL_ROWS)]
    say("ready" if not blockers else f"not ready: {', '.join(blockers)}")
    return 0 if not blockers else 1


# --------------------------------------------------------------------------- map
def safe_name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return name or "site"


def screen_videos(paths: Paths, videos: list[Path], meta: Path) -> list[dict]:
    out = meta / "screening.json"
    cmd = [str(paths.python), "-m", "acam.screen", *[str(v) for v in videos], "--out", str(out),
           "--workers", str(min(4, os.cpu_count() or 1))]
    result = subprocess.run(cmd, env=runner.engine_env(paths), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"video screening failed:\n{result.stderr[-1500:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def stage_corpus(corpus: Path, keep: list[str], sources: dict[str, Path]) -> str:
    """The engine reads a folder and refuses symlinked sources: hard-link the videos that passed
    (free on the same filesystem), or copy when the output lives on another disk."""

    if corpus.exists():
        shutil.rmtree(corpus)
    corpus.mkdir(parents=True)
    mode = "hardlink"
    for name in keep:
        try:
            os.link(sources[name], corpus / name)
        except OSError:
            shutil.copy2(sources[name], corpus / name)
            mode = "copy"
    return mode


def undistorted_copy(paths: Paths, video: Path, calibration: Path, out: Path) -> Path:
    """The footage of a camera calibrated with `acam.camera`, without its lens distortion.

    A finished file is reused only for the same video and the same camera."""
    stat = video.stat()
    key = hashlib.sha256(calibration.read_bytes() + f"{stat.st_size} {stat.st_mtime_ns}".encode()).hexdigest()[:12]
    target = out / key / f"{video.stem}.mp4"
    if not target.is_file():
        done = subprocess.run([str(paths.python), "-m", "acam.camera", "undistort", str(video), "--profile",
                               str(calibration), "--out", str(target)],
                              env=runner.engine_env(paths), stderr=subprocess.PIPE, text=True)
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip()[-1500:])
    return target


def cmd_map(args: argparse.Namespace) -> int:
    paths = load_paths()
    source = args.videos.expanduser().resolve()
    videos = find_videos(source)
    if not videos:
        say(f"no videos in {source}")
        return 2
    out = args.out.expanduser().resolve()
    if out == source or source in out.parents:
        say("--out must not be inside the video folder")
        return 2
    name = safe_name(args.name or source.name)
    base = out / name
    meta = base / "acam"
    intrinsics_src = args.intrinsics.expanduser().resolve()
    stored_calibration = meta / "intrinsics.json"
    try:
        calibration = load_calibration(intrinsics_src)
        if stored_calibration.is_file() and load_calibration(stored_calibration) != calibration:
            say(f"camera calibration differs from the saved calibration in {base}; use a new run name")
            return 2
    except (OSError, ValueError) as error:
        say(f"invalid camera calibration: {error}")
        return 2
    meta.mkdir(parents=True, exist_ok=True)
    mem = read_meminfo()
    say(f"a_click_a_map {__version__}: {len(videos)} video(s) in {source}")
    say(f"  calibration: supplied PINHOLE {calibration['image_width']}x{calibration['image_height']} ({intrinsics_src})")
    if not args.skip_checks:
        rows = doctor(paths)
        blockers = [(n, d) for n, ok, d in rows if not ok and not n.startswith(OPTIONAL_ROWS)]
        if blockers:
            for n, d in blockers:
                say(f"  [FAIL] {n}: {d}")
            say("run `bash 安裝.sh` first (or --skip-checks)")
            return 3
        g = gpu()
        if g and g["memory_total_mib"] < 16000:
            say(f"  WARNING: GPU has {g['memory_total_mib'] / 1024:.0f} GiB; the pipeline peaked at ~12 GiB VRAM on 2000 keyframes")
        free_mib = gpu_free_mib()
        if free_mib is not None and free_mib < runner.VRAM_NEED_MIB:
            busy = gpu_processes()
            say(f"  WARNING: only {free_mib} MiB GPU memory free (mapping needs ~{runner.VRAM_NEED_MIB} MiB)"
                + (f"; in use by {format_gpu_processes(busy)}" if busy else "")
                + ". Mapping waits for it to free up after a GPU out-of-memory and then resumes.")
    if mem.available < MIN_AVAILABLE_GIB * GIB and not args.force:
        top = subprocess.run("ps -eo rss,comm --sort=-rss | head -6", shell=True, capture_output=True, text=True).stdout
        say(f"only {mem.available / GIB:.1f} GiB RAM available now (need >= {MIN_AVAILABLE_GIB}); close other programs or use --force.\n"
            f"largest processes (RSS kB):\n{top}")
        return 3

    sources = {v.name: v for v in videos}

    # ---- [0] screening ---------------------------------------------------------------
    say("[0/4] screening videos (blur, exposure, texture, readability, motion)")
    screening = screen_videos(paths, videos, meta)
    infos = {Path(r["path"]).name: r for r in screening}
    excluded: dict[str, str] = {}
    for row in screening:
        label = Path(row["path"]).name
        say(f"  {row['verdict']:6s} {label}: {row['width']}x{row['height']} {row['fps']:.1f}fps {row['duration']:.0f}s"
            + (f" - {'; '.join(row['reasons'])}" if row["reasons"] else ""))
        if row["verdict"] == "REJECT" and not args.keep_bad:
            excluded[label] = "; ".join(row["reasons"])
    probed = {v.name: probe(v) for v in videos if v.name not in excluded}
    bad = aspect_mismatches(list(probed.values()), calibration)
    if bad:
        say("these videos do not match the calibration's aspect ratio "
            f"({calibration['image_width']}x{calibration['image_height']}): " + ", ".join(v.path.name for v in bad))
        say("use one camera and recording mode per run; split mixed footage and supply its matching --intrinsics")
        return 2
    keep = [v.name for v in videos if v.name not in excluded]
    if not keep:
        say("no video passed screening")
        return 2

    # ---- budget for THIS machine -------------------------------------------------------
    budget = plan.plan_budget(
        [plan.VideoBudget(n, infos[n]["duration"], infos[n]["score"] or 0.5) for n in keep], mem.total,
        max_keyframes=args.max_keyframes)
    for dropped_name, why in budget.dropped:
        excluded[dropped_name] = why
    keep = budget.keep
    scale = args.sampling_scale if args.sampling_scale else budget.sampling_scale
    say(f"  machine: {mem.total / GIB:.0f} GiB RAM ({mem.available / GIB:.0f} available) -> keyframe cap "
        f"{plan.keyframe_cap(mem.total, args.max_keyframes)} at the validated setting")
    for note in budget.notes:
        say(f"  budget: {note}")
    spkf = plan.measured_spkf(out)
    spkf_note = "measured on this machine" if spkf else "RTX 5090 reference"
    spkf = spkf or plan.SECONDS_PER_KEYFRAME
    say(f"  using {len(keep)} of {len(videos)} video(s), sampling x{scale:.2f}, ~{budget.est_keyframes} keyframes, "
        f"~{plan.eta_hours(budget.est_keyframes, spkf):.1f} h ({spkf_note}, {spkf:.1f}s/keyframe)")
    need = 15 * GIB + budget.est_keyframes * 8 * 2**20
    if calibration.get("raw_lens"):
        need += int(sum(infos[k]["duration"] for k in keep) * 8 * 2**20)  # undistorted copies, about 60 Mbit/s
    elif out.exists() and os.stat(out).st_dev != os.stat(source).st_dev:
        need += sum(sources[k].stat().st_size for k in keep)  # videos get copied next to the run
    if free_bytes(out) < need:
        say(f"not enough free disk in {out}: {free_bytes(out) / GIB:.0f} GiB free, ~{need / GIB:.0f} GiB needed")
        return 3

    job = runner.MapJob(site=safe_name(name), corpus=base / "corpus", run=base / "run", workspace=base / "workspace",
                        meta=meta, intrinsics=meta / "intrinsics.json")
    if not stored_calibration.is_file():
        stored_calibration.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")

    if runner.finished(job.run):
        say(f"mapping already finished in {job.run}; skipping to report/pack")
        mapping = json.loads((meta / "mapping_summary.json").read_text(encoding="utf-8"))
        excluded.update(json.loads((meta / "excluded.json").read_text(encoding="utf-8")) if (meta / "excluded.json").exists() else {})
    else:
        say("[1/4] preprocessing: hashing sources, extracting adaptive keyframes")
        if calibration.get("raw_lens"):
            try:
                for index, video_name in enumerate(keep, 1):
                    say(f"      removing lens distortion {index}/{len(keep)}: {video_name}")
                    sources[video_name] = undistorted_copy(paths, sources[video_name], stored_calibration,
                                                           base / "undistorted")
            except RuntimeError as error:
                say(f"cannot undistort the videos: {error}")
                return 2
        tracks = budget.tracks
        weak_changed = True
        for round_ in range(1, 4):
            if round_ == 1 or weak_changed:
                mode = stage_corpus(job.corpus, keep, sources)
                if mode == "copy":
                    say("      note: --out is on another filesystem than the videos, so they were copied")
                weak_changed = False
            n_images = runner.preprocess(paths, job, tracks, scale)
            weak = {k: v for k, v in runner.weak_sources(job.run).items() if not args.keep_bad}
            if weak and len(weak) < len(keep):
                for k, v in weak.items():
                    say(f"      excluded {k}: {v}")
                excluded.update(weak)
                keep = [k for k in keep if k not in weak]
                runner.reset_run(job)
                weak_changed = True
                continue
            if weak:
                say("      every video looks unusable after frame analysis; aborting")
                return 2
            retry_scale = None if args.sampling_scale else plan.rescale_after_preprocess(n_images, scale, mem.total, args.max_keyframes)
            if retry_scale is not None and retry_scale >= plan.MIN_SCALE * 0.8 and round_ < 3:
                say(f"      {n_images} keyframes exceed the memory cap; re-extracting at sampling x{retry_scale:.2f}")
                scale = retry_scale
                runner.reset_run(job)
                continue
            break
        if args.tracks == "auto":
            tracks, points, fits = plan.choose_tracks(n_images, mem.total)
        else:
            tracks = int(args.tracks)
            points = n_images * plan.points_per_image(tracks)
            fits = points <= plan.point_budget(mem.total)
        say(f"      {n_images} keyframes -> num_track_per_img={tracks} "
            f"(~{points / 1e6:.1f} M track points, budget {plan.point_budget(mem.total) / 1e6:.1f} M on {mem.total / GIB:.0f} GiB RAM)")
        if not fits:
            say("      WARNING: even the smallest setting exceeds the memory budget; expect OOM (more RAM or fewer videos)")
        (meta / "excluded.json").write_text(json.dumps(excluded, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.dry_run:
            say("dry run: stopping before the GlueMap/EDM run")
            return 0
        say(f"[2/4] mapping: GlueMap poses -> EDM retriangulation -> MegaLoc bank (~{plan.eta_hours(n_images, spkf):.1f} h; "
            "memory-guarded, auto-retry on OOM)")
        started = time.time()
        mapping = runner.run_map(paths, job, tracks=tracks, scale=scale, max_attempts=args.max_attempts)
        mapping.update(minutes=round((time.time() - started) / 60, 1), sampling_scale=scale)
        (meta / "mapping_summary.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    if args.dense:
        say("=== densification (MVSFormer++) ===")
        from .dense import run_dense
        try:
            dense_summary = run_dense(paths, job.run, python=str(paths.python))
        except (ValueError, RuntimeError, OSError) as error:
            say(f"densification failed: {error}")
            return 6
        say(f"      dense cloud: {dense_summary.get('dense_ply')} "
            f"({dense_summary.get('points', 0):,} points, {dense_summary.get('seconds', 0):.0f}s"
            f"{', resumed' if dense_summary.get('skipped') else ''})")
    say("[3/4] report: registration and cross-video connectivity")
    report_path = base / "map_report.json"
    result = subprocess.run([str(paths.python), "-m", "acam.report", str(job.run), "--out", str(report_path)],
                            env=runner.engine_env(paths), capture_output=True, text=True)
    if result.returncode != 0:
        say(result.stderr[-1500:])
        return 4
    report = json.loads(report_path.read_text(encoding="utf-8"))
    markdown = to_markdown(report, name, mapping, screening=infos, excluded=excluded)
    (base / "MAP_REPORT.md").write_text(markdown, encoding="utf-8")
    say(markdown)

    archive = None
    if not args.no_pack:
        say("[4/4] packing the localization/densification bundle")
        from .pack import pack
        freeze = subprocess.run([str(paths.python), "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        archive = pack(job.run, base, f"{name}_bundle", with_megaloc_weights=not args.no_megaloc_weights,
                       mapping_summary=markdown, freeze=freeze)
        say(f"      {archive} ({archive.stat().st_size / GIB:.2f} GiB)")
    for query in args.query or []:
        say(f"[localize] {query.name}")
        run_localize(paths, job.run, query, base / "localize_test")
    say(f"done: map in {job.run / 'artifacts/mapping/edm/model'}" + (f", bundle {archive}" if archive else ""))
    # A few unregistered frames do not spoil a connected map; the report and the desktop app show how many.
    return 0 if report["connected"] else 5


def run_localize(paths: Paths, run: Path, video: Path, out: Path) -> int:
    route = safe_name(video.stem)
    camera = run.parent / "acam/intrinsics.json"
    if camera.is_file() and load_calibration(camera).get("raw_lens"):
        try:
            video = undistorted_copy(paths, video, camera, out / "undistorted")
        except RuntimeError as error:
            say(f"cannot undistort the video: {error}")
            return 2
    result = subprocess.run([str(paths.python), "-m", "acam.localize_run", str(run), "--video", str(video.resolve()),
                             "--route", route, "--out", str(out)], env=runner.engine_env(paths), text=True)
    return result.returncode


def cmd_localize(args: argparse.Namespace) -> int:
    return run_localize(load_paths(), args.run.resolve(), args.video, args.out.resolve())


def cmd_pack(args: argparse.Namespace) -> int:
    from .pack import pack
    paths = load_paths()
    run = args.run.resolve()
    freeze = subprocess.run([str(paths.python), "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    archive = pack(run, args.out.resolve(), args.name, with_megaloc_weights=not args.no_megaloc_weights, freeze=freeze)
    say(str(archive))
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    script = REPO / "scripts/setup.sh"
    return subprocess.run(["bash", str(script), *args.rest]).returncode


def cmd_export_site(args: argparse.Namespace) -> int:
    from .export_site import export_site, site_id_for
    import datetime
    try:
        query = load_calibration(args.query_intrinsics) if args.query_intrinsics else None
        site_id = args.site_id or site_id_for(args.run, args.display_name, query)
        site = export_site(args.run, args.out, site_id=site_id, display_name=args.display_name or site_id,
                           release_id=args.release_id or (f"{site_id}_{datetime.date.today():%Y%m%d}" if args.site_id
                                                          else site_id),  # stable: the ID names the content
                           zip_output=args.zip_output, zip_name=args.zip_name, replace=args.replace,
                           query_calibration=query)
    except (ValueError, OSError) as error:
        say(f"export-site failed: {error}")
        return 3
    say(str(site))
    return 0


# --------------------------------------------------------------------------- argparse
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="acam", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("map", help="videos -> map + bundle (default command)")
    m.add_argument("videos", type=Path, help="folder with the videos (one calibrated camera group)")
    m.add_argument("--out", type=Path, default=Path("acam_out"))
    m.add_argument("--name", help="run name (default: video folder name)")
    m.add_argument("--intrinsics", required=True, type=Path, help="undistorted PINHOLE calibration JSON for this camera mode")
    m.add_argument("--tracks", default="auto", help="num_track_per_img: 'auto' (RAM-based) or an integer 256..1024")
    m.add_argument("--max-attempts", type=int, default=3)
    m.add_argument("--max-keyframes", type=int, help="hard cap on keyframes (default: from this machine's RAM)")
    m.add_argument("--sampling-scale", type=float, help="override keyframe sampling density (default: automatic, 0.5-1.0)")
    m.add_argument("--keep-bad", action="store_true", help="do not exclude videos that fail screening")
    m.add_argument("--force", action="store_true", help="start even if little RAM is available right now")
    m.add_argument("--query", type=Path, action="append", help="query video to localize afterwards (repeatable)")
    m.add_argument("--no-pack", action="store_true")
    m.add_argument("--dense", action="store_true", help="MVSFormer++ densification after EDM (needs its weights, see setup)")
    m.add_argument("--no-megaloc-weights", action="store_true", help="leave MegaLoc weights out of the bundle")
    m.add_argument("--dry-run", action="store_true", help="preprocess and plan only")
    m.add_argument("--skip-checks", action="store_true")
    m.set_defaults(func=cmd_map)
    d = sub.add_parser("doctor", help="check the environment")
    d.set_defaults(func=cmd_doctor)
    p = sub.add_parser("pack", help="pack a finished run directory")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--name", default="map_bundle")
    p.add_argument("--no-megaloc-weights", action="store_true")
    p.set_defaults(func=cmd_pack)
    q = sub.add_parser("localize", help="EDM+KLT localization of a video against a finished run")
    q.add_argument("run", type=Path)
    q.add_argument("video", type=Path)
    q.add_argument("--out", type=Path, default=Path("localize_out"))
    q.set_defaults(func=cmd_localize)
    s = sub.add_parser("setup", help="clone/patch third-party code and download checkpoints")
    e = sub.add_parser("export-site", help="export a finished run as a localization site folder or ZIP")
    e.add_argument("run", type=Path, help="finished run dir (contains artifacts/ and products/)")
    e.add_argument("--out", type=Path, required=True, help="output directory")
    e.add_argument("--site-id", default="",
                   help="path-safe slug, e.g. riverside02 (default: from --display-name and the map content)")
    e.add_argument("--display-name", default="")
    e.add_argument("--release-id", default="")
    e.add_argument("--query-intrinsics", type=Path,
                   help="calibration of the camera that will localize (default: the camera that filmed the map)")
    e.add_argument("--zip", dest="zip_output", action="store_true", help="write <site_id>.zip instead of a folder")
    e.add_argument("--zip-name", default="", help="file name of the ZIP (default: <site_id>.zip)")
    e.add_argument("--replace", action="store_true", help="replace an existing ZIP once the new one is complete")
    e.set_defaults(func=cmd_export_site)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(func=cmd_setup)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "map")  # `./run.sh /path/to/videos`
    args = build_parser().parse_args(argv)
    return int(args.func(args))
