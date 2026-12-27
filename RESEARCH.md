# Research notes

## Saccade-2

Saccade-2 replaces the single heatmap model with a system of small networks and rules. Both sizes share the same base, symbol networks and rules (17,568,479 parameters). They differ only in the core that compares the instruction with every element: one small core in saccade-2-nano (5,990,368) and two larger cores in saccade-2 (25,594,496).

On the FoveaBench-Real v2 dev split the two sizes differ in 17 of 564 tasks, 13 in favour of the large one (exact McNemar p = 0.049). On 1,074 local tasks, 720 (nano) and 726 (large) were correct. These local tasks were used during development.

The contour bank contains no Windows font shapes. 300 of its 715 patterns were rebuilt from Fluent UI System Icons, which cost both models 3 of the 1,074 local tasks (p = 0.25) and 1 of the 564 dev tasks.

The code under `saccade/saccade2` is for inference only. The Saccade-2 training code is not part of this repository.

# Saccade-1.1

## Where errors enter

The heatmap proposes locations. A ranker chooses among five peaks, then a spatial head can adjust the choice for explicit relations. A stronger ranker alone cannot recover a missing target.

In the exported vision-only RC2 run on FoveaBench-Real public development data (399 instructions, 42 screenshots, default backend), 238 predictions landed inside the target box. Of the 161 misses, 70 had a correct candidate and 91 did not. Source files are the aggregate comparison compare3.md and the per-query top5_hits flags in rc2.jsonl. These results motivated exploring a different architecture for Saccade-2.

## Measurement correction

In the internal rb_dev ranker study (619 instructions, 63 screenshots), correcting token selection changed Structure Assist from 359 to 368 hits with the same weights. Vision alone scored 347 hits. The corrected RC2 development record is the source. The earlier baseline used the old token budget. The internal split includes public development screenshots.

## Training code scope

The scripts directory under training contains two research utilities. Run these commands from the repository root to inspect their interfaces.

~~~sh
python training/scripts/train_spatial.py --help
python training/scripts/train_ranker.py --help
~~~

The spatial script builds synthetic layouts. The ranker script compares cosine features using a local 6M export and a separately prepared OS-Atlas cache. Pass a storage root containing osatlas with win2 and web metadata arrays (meta_blob.npy and meta_off.npy), win_images, web_images, train_names.txt and hold_names.txt. Windows cache rows are checked against the holdout. Use a fresh output directory.

These utilities cover component experiments only. They do not reconstruct the full frozen model. No private data, caches or raw experiment logs are included.
