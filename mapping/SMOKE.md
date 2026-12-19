# End-to-end smoke test (2026-10-19, author's machine)

Existing engine environment (RTX 5090, 30.5 GiB RAM, torch 2.7.1+cu128, pycolmap 4.0.4);
`./run.sh doctor` all green. Not a from-scratch environment build.

Corpus: three 40 s clips cut from one 2688x1512 video (`P1240124`, 60-100 s, 90-130 s, 120-160 s;
10 s overlaps), run as

```
./run.sh videos/ --intrinsics configs/river_intrinsics_undistorted.json --out out --name smoke --query query_d.MP4
```

| step | result |
|---|---|
| preprocessing | 139 keyframes -> `num_track_per_img=1024` (2.2 M points, budget 15.4 M) |
| mapping | 1 attempt, rc 0, 14 min wall clock, cgroup peak 18.4 GiB (includes page cache) |
| report | 139/139 registered, 372,469 EDM points, 139 MegaLoc references, 3 videos connected |
| bundle | `smoke_bundle.tar.zst`, 1.13 GiB; `sha256sum -c`, `install.py --verify` (139 JPEG hashes) pass |
| localize, query 200-225 s (outside the mapped 60-160 s) | **0 / 599 poses, all NO_POSE** (the drone is off the map; the loop abstained, no false lock) |
| localize, query 65-85 s (inside the map) | 98.54% pose coverage (431 FAST_TRACK, 41 RELOC_SEED, 7 NO_POSE) |
| same query via the extracted bundle (`install.py` + `run_localize.py`, bundle's own code and MegaLoc) | 98.54% (433 / 39 / 7) |

What this does and does not show:

- It shows that every stage is wired: preprocess -> GlueMap -> EDM -> MegaLoc bank -> report -> bundle -> relocated
  localization. The in-map query re-uses mapped frames, so 98.5% is an integration check, **not** an accuracy or
  generalization number.
- The OOM retry path (`runner.run_map` lowering `num_track_per_img` and moving caches) is covered by unit tests of its
  parts (`transplant_caches`, `reduce_tracks`, `is_oom_exit`) but was **not** triggered in this smoke test.
- Run-to-run counts differ by a few frames (GPU nondeterminism).


## Second smoke test: bad videos and a small memory cap (2026-10-19)

Corpus of 9 files: three good 40 s clips (2688x1512) plus six deliberately bad ones made with ffmpeg
(`blur` sigma 15, `dark`, `static` single frame, `tiny` 320x180, `truncated` 2 MB, `mixed30` = 14 s good + 6 s blur),
run with `--max-keyframes 60` to force the memory-budget path on a machine that could hold far more.

| step | result |
|---|---|
| screening (49 s with 4 workers) | REJECT blur, dark, tiny, truncated; WARN mixed30 (29% poor), static (static camera); OK the 3 clips |
| budget | cap 60 keyframes -> sampling x0.50, 2 more videos dropped for memory (`clip_c`, `static`), 3 of 9 used |
| preprocessing | 56 keyframes (estimate 58) |
| mapping | 1 attempt, rc 0, 6 min; 56/56 registered, 149,235 points, the 3 videos connected |
| report | lists every excluded file with its reason; per-video screening verdict in the table |
| localize (query 65-85 s, inside the map) | 98.54% (427 FAST_TRACK, 45 RELOC_SEED, 7 NO_POSE) from only 56 keyframes |

Also verified separately: the 11 real Wulai videos all screen OK; the engine refuses symlinked sources, so the
staged corpus uses hard links (copies only if `--out` is on another filesystem). A first version used symlinks and
failed on that rule; fixed. Not verified: the post-preprocess re-extraction loop (`rescale_after_preprocess`,
`weak_sources` exclusion) end to end; both have unit tests only.


## Third smoke test: two real Wulai videos on a rebuilt engine env (2026-12-11)

Inputs: `wulai/mapping/P0720072.MP4` (497 s) and `P0730073.MP4` (108 s), both 1920x1080 30 fps, built with the
ANAFI calibration (`configs/river_intrinsics_undistorted.json`, same 16:9 aspect). Same RTX 5090 / 30.5 GiB host.
The original `gluemap` env was gone, so the engine ran from a new venv layered on the `target-site-gluemap` conda
env (torch 2.7.1+cu128, pycolmap 4.0.4) with `pygluemap` built from the patched source.

```
./run.sh videos/ --intrinsics configs/river_intrinsics_undistorted.json --out out --name wulai7273 --dense \
    --query q_P0730073_20-45s.MP4
```

Getting there exposed five install/portability faults, each fixed or now caught by `./run.sh doctor`:

| fault | symptom before | now |
|---|---|---|
| `pygluemap` built from an unpatched GlueMap | import OK, BA fails (`set_pose_manifold` missing) | doctor FAIL |
| `pygluemap` built with pip build isolation (pybind11 internals v12 vs pycolmap/pyceres v11) | import OK, BA: `ReprojErrorCost(): incompatible function arguments` | doctor FAIL; `setup.sh --build` builds without isolation against pybind11 3.0.3 |
| no `pytorch_lightning` (SALAD retrieval) | mapping dies at retrieval | doctor FAIL |
| kornia 0.8.3 (pin is 0.8.2) | mapping dies after ~8 min in VGGSfM track refinement (`kornia.utils.grid`) | doctor FAIL |
| audited-torch / EDM site-packages hard-coded to the author's disks | mapping dies after GlueMap (53 min): "torch was loaded from an unapproved location" | defaults to the tree torch resolves from |

| step | result |
|---|---|
| screening | both OK |
| preprocessing | 549 keyframes (estimate 695) -> `num_track_per_img=1024` |
| mapping | GlueMap 53 min (star 23 min, refinement 29 min) + EDM + MegaLoc; peak 8.4 GiB cgroup |
| dense (MVSFormer++) | 53.0 M points, 261 s |
| report | 549/549 registered, 975,140 EDM points, 533 MegaLoc references; **videos NOT connected** (exit 5) |
| bundle | 2.9 GiB; `sha256sum -c` OK; `install.py --verify` 0 mismatches |
| localize, query = P0730073 20-45 s (inside the map) | 98.8% (684 FAST_TRACK, 56 RELOC_SEED, 9 NO_POSE) |
| same query via the extracted bundle | 98.3% (693 / 43 / 13) |

Why not connected: retrieval proposed 13 cross-video pairs out of 10,164; 2 verified (33 and 532 inliers), both at the
shared take-off street, seen from very different depths. That is too little co-visibility for one frame, and the report
says so instead of claiming a joint map. Treat the result as two maps, or add footage that overlaps more. As before, the
in-map query re-uses mapped frames: an integration check, not an accuracy number.
