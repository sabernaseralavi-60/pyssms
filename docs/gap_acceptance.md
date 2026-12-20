# Gap acceptance (`trajflow.behavior.gap_acceptance`)

## Offered lags and gaps

```python
from trajflow.behavior.gap_acceptance import crossing_times, offered_gaps

arr = crossing_times(tr, a_decision, b_decision, direction=1)   # subjects reach the decision line
dep = crossing_times(tr, a_entry, b_entry, direction=1)         # ... and enter
con = crossing_times(tr, a_conflict, b_conflict, direction=-1)  # priority stream passes
obs = offered_gaps(subject, arrival, departure, con["t"], observed=(t_first, t_last))
obs.describe()      # subjects by status, rows by kind and decision, censoring counts
```

The lines are the caller's: trajflow assumes no site geometry. `crossing_times` interpolates the crossing time of each road user through a line segment (optionally in one direction). `offered_gaps` applies these definitions:

* **lag**: from the subject's arrival at the decision point to the first passage of the conflicting stream after it; **gap**: between two consecutive passages; the subject is offered the lag and then every gap that opens before it departs;
* **accepted**: the lag or gap in which the subject departs; **rejected**: those that closed before;
* **censoring** (never hidden): arrival before the observed window of the conflicting stream (`left_censored`, no rows); no departure by the end of the window or of the subject's track (`right_censored`; its open gap is no row); an accepted offer whose closing passage is after the window (`size_censored`: the size is a lower bound); departure before arrival (`invalid`).

Each row has the size, start and end, `wait` (time since arrival), the order (0 = lag), the number rejected before, and the subject's covariates. Passage times use the same reference point of the bodies for every road user (centres in `Trajectories`); the gap is therefore a headway between passages, not a clear gap.

## Site lines as data: Lanelet2 maps

```python
from trajflow import catalog, maps
from trajflow.behavior.gap_acceptance import yield_approaches, YieldLineExtractor

rec = catalog.recording("rounD", 0)
tr = rec.read()
lmap, report = maps.register(maps.recording_map(rec), tr)   # map in the trajectories' frame
approaches = yield_approaches(lmap, decision_distance=15.0)  # one per yield lanelet
obs = YieldLineExtractor(approaches, prefix="rounD00/").extract(tr)
lines = [a.to_dict() for a in approaches]                   # the lines, as JSON-ready data
```

`maps` reads the Lanelet2 files shipped with the LevelX data sets without the Lanelet2 library: WGS84 nodes are projected to UTM (Krueger series to order n^6; equal to pyproj to 1e-10 m) and the recording's `xUtmOrigin`/`yUtmOrigin` is subtracted. Lanelets are oriented so that travel runs from the first to the last point with the left bound on the left; successors are lanelets whose bounds start where the other's end. `register` checks the map against the moving vehicles (direction-aware trimmed ICP to the centre lines; parked vehicles excluded) and records the offset: on rounD and inD it is below 0.6 m. `levelx_map_path` refuses a location with several maps (inD location 1, with and without construction): give the file.

`yield_approaches` turns each `yield` member of a `right_of_way` element into a `YieldApproach`: entry line (where a `ref_line` crosses the yield lanelet, else its end), decision line (`decision_distance` m upstream; shorter, and recorded, when the chain of predecessors ends), and conflict lines on the priority lanelets (the element's `right_of_way` lanelets and those reachable from them) that merge into or cross the yield path within `horizon` m. Every line says where it came from, and `to_dict`/`from_dict` store the full geometry, so lines can also be written by hand for a site whose map is incomplete. `approach_gaps` applies `offered_gaps`; the conflicting stream excludes the subject and road users that crossed the same entry line, and with `conflicts="path"` each subject faces only the conflicts on the lanelets it was seen in after departing.

Limitations: the map's annotation decides the result. At rounD location 0 the lanelets of several entries are not connected to their neighbours, so 6 of its 8 yield lanelets get no conflict line and many tracks begin inside the yield lanelet (`entered_without_arrival` counts them); `maps.repair_topology` adds the missing successor links: by default from the trajectories (`"observed"`: road users moving directly from one lanelet to the next, at least `min_count` of them, with the next lanelet starting at most `max_jump` m ahead and `lateral_tol` m aside), or from the geometry alone (`"geometric"`: centre-line end and start within `tol` m, headings within `heading_tol` degrees). Links are only added, and recorded in `settings`. At rounD location 0 (recording 02) both give conflict lines to all 8 approaches (before: 2) and the same offered gaps. Passages use body centres, and with several conflict lines (a crossing of two lanes) the streams are merged into one sequence of passages.

## Merges: adjacent gaps

```python
from trajflow.behavior.gap_acceptance import AdjacentGapExtractor
tr = catalog.recording("NGSIM", "I-80/0400pm-0415pm").read(coordinates="local", extra_columns=("lane_id",))
obs = AdjacentGapExtractor(ramp_lane=7, target_lane=6, axis="y").extract(tr)
```

A merging driver is offered the space between two consecutive vehicles of the target lane, not passages at a line. `merge_subjects` finds the subjects (in the ramp lane; arrival where they pass the start of the merge area, by default the smallest position at which any subject entered the target lane; departure at their first sample in the target lane). `adjacent_gaps` gives one row per `(lag, lead)` pair offered over the decision interval, sized when first offered (rear of the lead minus front of the lag, divided by the lag's speed), with `lead_gap`, `lag_gap`, speed differences and the subject's speed as covariates; the pair at the last sample before the departure is accepted. A missing lead or lag (outside the observed section) or a queued lag makes the size a lower bound (`size_censored`); a pair whose lead and lag overlap is a data error and makes the subject `invalid` (counted). The rows are `GapObservations`, so every estimator above applies. `lead_id` and `lag_id` (`-1`: none) identify the pair.

**Curved roads and Lanelet2 lane drops (exiD on-ramps).** The longitudinal coordinate can be any position column with its velocity column (`axis="s"` uses `s` and `v_s`, as written by `RoadCoordinates.annotate`). `maps.lane_drops(lmap)` finds lanes that end: a road lanelet without successor whose width at its end is at most `end_width` (0.5 m; a taper), its lane back along unique predecessors, the merge section (the run of lanelets at its end whose bound on `side`, `"left"` by default, is shared with a same-direction neighbour, `LaneletMap.neighbours`, and is a `dashed` or `virtual` line, `maps.crossable`; `markings="all"` counts every shared bound), and the target lane (the section's neighbours joined along links and extended `extend` = 100 m upstream and downstream). Ending lanes without a crossable section, or whose target is not one chain, are returned as skipped with the reason. `lanelet_merge(traj, lmap, drop)` keeps the rows on the drop's lanelets (from the provider's lanelet ids, exiD `laneletId`), codes them (`merge_lane`: 1 ending, 2 target) and adds `merge_s`, `merge_d`, `merge_v_s`, `merge_v_d` along the target lane's centre line; `lanelet_merge_gaps` then applies `merge_subjects` and `adjacent_gaps` with the merge start of the map (where the crossable marking starts; `"first_observed"` or a number are also accepted) and the target centre line as the section. `neighbour_agreement(gaps, frame)` compares each pair, at the sample where it was first offered, with the provider's neighbour columns (exiD `leftLeadId`, `leftRearId`; a vehicle alongside is in neither of them but is a lead or lag here, so disagreement is a count to inspect). On exiD recording 00 (aggregates only, not findings) three on-ramp drops are found; for the drop at lanelet 1910 the leads agree in 93 % and the lags in 87 % of the offered pairs; at the right lane of the two-lane ramp (lanelet 1901) most lags named by the provider are in a lane further left, not in the adjacent one; the camera view starts after the marking of the third drop, so its subjects are all left-censored.

## Extractors

| extractor | name in `GAP_EXTRACTORS` | input |
|---|---|---|
| `YieldLineExtractor(approaches, prefix=, **approach_gaps options)` | `yield_lines` | trajectories and `YieldApproach` lines |
| `AdjacentGapExtractor(ramp_lane, target_lane, lane_column=, axis=, merge_start=, prefix=)` | `adjacent_gaps` | trajectories with a lane column (for a Lanelet2 lane drop: the output of `lanelet_merge`, `lane_column="merge_lane"`, `axis="merge_s"`) |

`concat_gaps` stacks observations of several approaches or recordings (subject ids must be unique: use `prefix`). New extractors are registered in `GAP_EXTRACTORS` (entry points `trajflow.gap_extractors`) and checked with `trajflow.testing.check_gap_extractor(extractor, traj)`.

## Critical gaps and acceptance models

| estimator | name in `GAP_ESTIMATORS` | estimate | main assumptions and limitations |
|---|---|---|---|
| `Raff` | `raff` | size at which the number of accepted lags shorter equals the number of rejected lags longer (Raff and Hart, 1950); lags only by default | depends on the offered lags (traffic volume); drivers who reject many weigh more; not the mean of a critical-gap distribution |
| `Greenshields` | `greenshields` | size accepted by half of the offers (Greenshields et al., 1947), from binned shares | depends on bins and offered sizes; assumes the share rises with size (a decrease is reported) |
| `MaximumLikelihood` | `maximum_likelihood` | log-normal (or normal) distribution of critical gaps; each consistent driver's lies between its largest rejected and its accepted gap; median reported, mean and spread in `details` | one fixed critical gap per driver for lags and gaps, independent of waiting; inconsistent drivers excluded and counted; never-accepting drivers included as right-censored (option) |
| `AcceptanceModel`, `ProbitAcceptance` | `logit`, `probit` | binary logit or probit on every offer (`size`, `wait`, `lag`, `n_rejected_before`, covariates); critical gap = size with probability 0.5 at the mean of the other attributes, delta-method error | offers of one driver are dependent (errors also clustered by subject); drivers with large critical gaps wait longer, so a negative `wait` effect can be selection, not impatience |

The maximum-likelihood procedure is the one Brilon, Koenig and Troutbeck (1999) recommend among the methods they compared. All estimators exclude size-censored offers and count them. The binary logit is a conditional logit with alternatives accept and reject: `acceptance_choice_data(obs, attributes)` gives the offers as `ChoiceData` (chooser = subject), so the discrete-choice models apply unchanged, for instance a panel mixed logit (`BiogemeMixedLogit(["asc_accept"])`: a random critical gap per driver).

Tests: hand-computed lags, gaps and censoring; Raff and Greenshields by hand; the maximum likelihood recovers the known log-normal distribution of `testing.synthetic_gaps` within four standard errors; logit and probit equal statsmodels (coefficients 1e-6, errors 1e-4) and the logit equals `MNL` on `acceptance_choice_data`. Site lines and extractors: the synthetic junction of `testing.synthetic_yield_site` (known passages) is reproduced exactly by `approach_gaps` (arrivals exact, departures within half a time step, the same rows as `offered_gaps` on the true times), the adjacent gaps of `testing.synthetic_merge` equal the offered headways, and a hand-built Lanelet2 file checks projection, orientation, topology and conflict detection. Opt-in tests (`pytest -m data`) run the extractors on rounD, inD and NGSIM I-80 with wide plausibility bounds; **no critical gap from real data is reported or claimed**.

## Overtaking on two-lane roads

```python
from trajflow.behavior.gap_acceptance import MaximumLikelihood, overtaking_gaps, overtaking_maneuvers

obs = overtaking_gaps(tr, overtaker, passive, arrival, departure, observed=(t0, t1))
MaximumLikelihood(never=True).fit(obs)    # critical gaps with a share that never overtakes
overtaking_maneuvers(tr, overtaker, passive, t_start, t_end)   # used time and distance, net gap, margin
```

Following Hoogendoorn (TU Delft reader, ch. 12), the gap in time is the interval between two successive meetings of the passive vehicle with oncomers (the oncoming headway divided by `1 + v_p / v_opp`, `relative_gap`); the lag runs from the overtaker's arrival (given by the caller) to the first meeting. The meetings are the conflicting stream of `offered_gaps`, so censoring and every estimator apply unchanged. Gaps in distance are row covariates: `passive_distance` (distance the passive vehicle travels during the gap) and `oncomer_distance`, `oncomer_speed` (the closing oncomer as seen from the overtaker when the gap opens). `MaximumLikelihood(never=True)` estimates `F*(g) = (1 - p) F(g)` with a share `p` of drivers who never accept (the reader's Fig. 12.1), identified by the drivers never seen to accept. `overtaking_maneuvers` gives, for completed overtakings, the gross gap `t3 - t2`, the net gap `t3 - t4` (from the opening oncomer meeting the overtaker to the closing one meeting the passive vehicle) and the margin left when the overtaker is back. Checks: meetings equal the analytical ones of `testing.synthetic_overtaking`; with 800 drivers the median critical gap, spread and never-share are recovered (11.7–12.0 s for 12 s, `p` 0.20–0.21 for 0.2); the reader's Table 12.1 (one offer per driver: share accepted = critical-gap distribution). Limitations: one road axis; flying and aborted overtakings are not separated; sight distance is assumed sufficient. The local data sets are motorways and urban sites, so no real two-lane-road data has been run.
