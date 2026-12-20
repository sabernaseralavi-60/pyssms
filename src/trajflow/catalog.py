r"""Local catalogue of the trajectory data sets a user holds a licence for.

The data sets are **not** shipped and cannot be downloaded by ``trajflow``: each user requests
access from the provider (see :func:`access_guide`) and unpacks the files into one folder, the
*data home*. The data home is the ``home`` argument of every function here or, when that is not
given, the environment variable ``TRAJFLOW_DATA_HOME`` (or the older ``PYSSMS_DATA_HOME``). Below
it, each data set keeps the folder name
and layout of the provider's download:

==========  ==============================  ==================================================
data set    folder (case-insensitive glob)  recordings
==========  ==============================  ==================================================
highD       ``highD-dataset-v*``            ``data/NN_tracks.csv`` (+ ``NN_tracksMeta.csv``,
                                            ``NN_recordingMeta.csv``)
inD         ``inD-dataset-v*``              as highD
rounD       ``rounD-dataset-v*``            as highD
exiD        ``exiD-dataset-v*``             as highD
uniD        ``uniD-dataset-v*``             as highD
NGSIM       ``ngsim``                       ``<site>/**/trajectories-*.txt``, one per period
==========  ==============================  ==================================================

If several versions of a LevelX data set are present, the highest version number is used unless
``folder`` names another one. Nothing here writes, moves or copies a data file; a
:class:`Recording` only knows paths, and :meth:`Recording.read` calls the documented readers of
:mod:`trajflow.io`, which say how units, centres, headings and time are converted. The conventions
are summarised per data set in :data:`DATASETS` and :func:`describe`.

Coordinates are local to each data set (and, for LevelX, to each recording or location); they
must not be combined across data sets as if they were one frame.
"""

from __future__ import annotations

import csv
import fnmatch
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from trajflow import io
from trajflow.summary import Describable
from trajflow.trajectories import Trajectories

__all__ = [
    "DATASETS",
    "DatasetInfo",
    "LEGACY_ENV_VAR",
    "Recording",
    "access_guide",
    "available",
    "data_home",
    "dataset_folder",
    "describe",
    "iter_trajectories",
    "recording",
    "recordings",
]

ENV_VAR = "TRAJFLOW_DATA_HOME"
LEGACY_ENV_VAR = "PYSSMS_DATA_HOME"  # still read when ENV_VAR is not set

_LEVELX_SI = {
    "time": "s; t = frame / frameRate of NN_recordingMeta.csv (recording-relative, frame-derived)",
    "position": "m (source m), centre of the body",
    "speed": "m/s (source m/s)",
    "acceleration": "m/s^2 (source m/s^2), only as extra columns",
    "size": "m (source m); zero sizes (pedestrians) replaced by vru_size",
    "heading": "rad, counter-clockwise from x",
}
_LEVELX_LICENCE = (
    "Non-commercial use only under the licence each user signs with fka GmbH / ika RWTH Aachen; "
    "the data set and modified versions of it must not be distributed; cite the data set's "
    "preferred publication (see the LICENSE file shipped with the download)."
)
_LEVELX_TOOLS = "https://github.com/ika-rwth-aachen/drone-dataset-tools"


@dataclass(frozen=True)
class DatasetInfo(Describable):
    """What ``trajflow`` knows about one data set: where it lives and how it is read.

    Attributes:
        name: Canonical name (``"highD"``, ``"inD"``, ``"rounD"``, ``"exiD"``, ``"uniD"``,
            ``"NGSIM"``).
        family: ``"LevelX"`` or ``"NGSIM"``.
        folder_glob: Case-insensitive glob of the data set's folder below the data home.
        reader: Name of the reader in :mod:`trajflow.io`.
        layout: Source layout (``"highD"`` corner box, ``"xCenter"``, ``"ngsim"``).
        nominal_frame_rate: Frame rate of the source (Hz); LevelX recordings state their own in
            ``NN_recordingMeta.csv``, which takes precedence.
        site_kind: Kind of road the recordings cover.
        units: Units after reading (with the source units in brackets).
        coordinates: Coordinate frame after reading.
        neighbour_columns: Source columns naming other road users (see
            :data:`trajflow.io.LEVELX_EXTRA_NAMES`); empty where the source has none.
        licence: Short summary of the terms; the provider's licence text is binding.
        access_url: Official page where access is requested or the data are published.
        tools_url: Provider's reference tools, if any.
        handedness: ``"right"`` (x, y counter-clockwise, as in UTM and State Plane) or
            ``"left"`` (image frame with y pointing down, as highD); decides which side is left.
    """

    name: str
    family: str
    folder_glob: str
    reader: str
    layout: str
    nominal_frame_rate: float
    site_kind: str
    units: Mapping[str, str]
    coordinates: str
    neighbour_columns: tuple[str, ...]
    licence: str
    access_url: str
    tools_url: str | None = None
    handedness: str = "right"


def _levelx(name: str, layout: str, site: str, coords: str, nb: tuple[str, ...]) -> DatasetInfo:
    return DatasetInfo(
        name=name, family="LevelX", folder_glob=f"{name}-dataset-v*", reader="read_levelx",
        layout=layout, nominal_frame_rate=25.0, site_kind=site, units=_LEVELX_SI,
        coordinates=coords, neighbour_columns=nb, licence=_LEVELX_LICENCE,
        access_url=f"https://www.levelxdata.com/{name.lower()}-dataset", tools_url=_LEVELX_TOOLS,
    )  # fmt: skip


_UTM = (
    "local metric frame of the recording as given by the source (no rotation or shift by the "
    "reader); its UTM origin is xUtmOrigin/yUtmOrigin in NN_recordingMeta.csv"
)

_HIGHD_COORDS = (
    "image-aligned frame of each recording as given by the source (x along the road, y as "
    "in the source image, not flipped); the reader moves the upper-left corner of the box to "
    "the centre and takes the heading from the velocity"
)

#: The data sets the catalogue can find, by canonical name.
DATASETS: dict[str, DatasetInfo] = {
    "highD": replace(
        _levelx(
            "highD",
            "highD",
            "German motorways",
            _HIGHD_COORDS,
            (
                "precedingId",
                "followingId",
                "leftPrecedingId",
                "leftAlongsideId",
                "leftFollowingId",
                "rightPrecedingId",
                "rightAlongsideId",
                "rightFollowingId",
            ),
        ),
        handedness="left",
    ),
    "inD": _levelx("inD", "xCenter", "German urban intersections", _UTM, ()),
    "rounD": _levelx("rounD", "xCenter", "German roundabouts", _UTM, ()),
    "exiD": _levelx(
        "exiD",
        "xCenter",
        "German motorway entries and exits",
        _UTM,
        (
            "leadId",
            "rearId",
            "leftLeadId",
            "leftRearId",
            "leftAlongsideId",
            "rightLeadId",
            "rightRearId",
            "rightAlongsideId",
        ),
    ),
    "uniD": _levelx("uniD", "xCenter", "university campus (shared space)", _UTM, ()),
    "NGSIM": DatasetInfo(
        name="NGSIM",
        family="NGSIM",
        folder_glob="ngsim",
        reader="read_ngsim",
        layout="ngsim",
        nominal_frame_rate=10.0,
        site_kind="US freeways (US-101, I-80) and arterials "
        "(Lankershim Boulevard, Peachtree Street)",
        units={
            "time": "s; t = Frame ID / 10 (period-relative, frame-derived); epoch ms in meta",
            "position": "m (source ft), front centre moved back by half the length",
            "speed": "m/s (source ft/s), along a heading estimated from positions",
            "acceleration": "m/s^2 (source ft/s^2), only as the extra column a_lon",
            "size": "m (source ft)",
            "heading": "rad, estimated by the reader (not in the source; not causal)",
        },
        coordinates="State Plane (global, default) or section coordinates (local); see "
        "trajflow.io.read_ngsim",
        neighbour_columns=("Preceding", "Following"),
        licence="FHWA NGSIM data, modified Creative Commons Attribution 2.0: credit FHWA and the "
        "NGSIM program; redistribution allowed under the same terms (see ngsim-license.htm)",
        access_url="https://data.transportation.gov/d/8ect-6jqj",
    ),
}
_ALIASES = {k.lower(): k for k in DATASETS}


def _info(name: str) -> DatasetInfo:
    try:
        return DATASETS[_ALIASES[name.lower()]]
    except KeyError:
        raise KeyError(f"unknown data set {name!r}; choose from {sorted(DATASETS)}") from None


def data_home(home: str | Path | None = None) -> Path:
    """The data home: ``home`` if given, else ``$TRAJFLOW_DATA_HOME``, else ``$PYSSMS_DATA_HOME``.

    Raises:
        FileNotFoundError: Neither is set, or the folder does not exist.
    """
    env = os.environ.get(ENV_VAR) or os.environ.get(LEGACY_ENV_VAR)
    raw = home if home is not None else env
    if not raw:
        raise FileNotFoundError(
            f"no data home: pass home=... or set {ENV_VAR} (or {LEGACY_ENV_VAR}) to the folder "
            "that holds the unpacked "
            "data sets (see trajflow.catalog.access_guide())"
        )
    p = Path(raw).expanduser()
    if not p.is_dir():
        raise FileNotFoundError(f"data home {p} does not exist or is not a folder")
    return p


def _version_key(name: str) -> tuple[int, ...]:
    m = re.search(r"v(\d+(?:\.\d+)*)$", name, flags=re.IGNORECASE)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def dataset_folder(name: str, home: str | Path | None = None) -> Path | None:
    """Folder of data set ``name`` below the data home, or ``None`` if it is not there."""
    info, root = _info(name), data_home(home)
    pat = info.folder_glob.lower()
    hits = [p for p in root.iterdir() if p.is_dir() and fnmatch.fnmatch(p.name.lower(), pat)]
    if not hits:
        return None
    return max(hits, key=lambda p: (_version_key(p.name), p.name))


def available(home: str | Path | None = None) -> dict[str, Path]:
    """Data sets found below the data home, ``{name: folder}``."""
    out = {}
    for name in DATASETS:
        f = dataset_folder(name, home)
        if f is not None:
            out[name] = f
    return out


@lru_cache(maxsize=1024)
def _first_row(path: Path, mtime_ns: int) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path.name}: no data row")
    return {k.strip(): v.strip() for k, v in rows[0].items() if k is not None}


def _num(v: str) -> str | float:
    try:
        return float(v)
    except ValueError:
        return v


@dataclass(frozen=True)
class Recording:
    """One recording of a data set: paths and metadata, no trajectories in memory.

    Attributes:
        dataset: Canonical data set name.
        recording_id: ``"01"``-style number for LevelX, ``"<site>/<period>"`` for NGSIM.
        tracks: The trajectory file.
        tracks_meta: ``NN_tracksMeta.csv`` (LevelX) or ``None``.
        recording_meta: ``NN_recordingMeta.csv`` (LevelX) or ``None``.
        version: Data set version from the folder name (``"1.1"``), if present.
    """

    dataset: str
    recording_id: str
    tracks: Path
    tracks_meta: Path | None = None
    recording_meta: Path | None = None
    version: str | None = field(default=None)

    @property
    def info(self) -> DatasetInfo:
        """The :class:`DatasetInfo` of the data set."""
        return _info(self.dataset)

    def meta(self) -> dict[str, str | float]:
        """The provider's recording metadata (first row of ``NN_recordingMeta.csv``).

        Numbers are returned as floats, everything else as strings; empty for NGSIM, whose
        files have no recording metadata.
        """
        p = self.recording_meta
        if p is None or not p.exists():
            return {}
        return {k: _num(v) for k, v in _first_row(p, p.stat().st_mtime_ns).items()}

    @property
    def location(self) -> str:
        """Site of the recording: LevelX ``locationId`` (as a string), NGSIM site folder."""
        if self.dataset == "NGSIM":
            return self.recording_id.split("/", 1)[0]
        loc = self.meta().get("locationId", "")
        return str(int(loc)) if isinstance(loc, float) and loc.is_integer() else str(loc)

    @property
    def frame_rate(self) -> float:
        """Frame rate (Hz): ``frameRate`` of the recording metadata, else the nominal rate."""
        fr = self.meta().get("frameRate")
        return float(fr) if isinstance(fr, float) else self.info.nominal_frame_rate

    def read(
        self,
        extra_columns: Sequence[str] = (),
        cache: bool = False,
        cache_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> Trajectories:
        """Read the recording with the data set's reader.

        Args:
            extra_columns: Passed to the reader (source names for LevelX, canonical names for
                NGSIM; see :func:`trajflow.io.read_levelx` and :func:`trajflow.io.read_ngsim`).
            cache: LevelX only: read through :func:`trajflow.io.load_levelx_fast`. The cache is a
                copy of the licensed data in another format; it is written to ``cache_dir`` or,
                by default, next to the CSV files, and must not be distributed. Off by default.
            cache_dir: Cache folder (with ``cache=True``).
            **kwargs: Other keyword arguments of the reader.

        Returns:
            Trajectories; ``meta["catalog"]`` names the data set, version and recording.
        """
        if self.info.family == "LevelX":
            args = (self.tracks, self.tracks_meta, self.recording_meta)
            if cache:
                tr = io.load_levelx_fast(*args, cache_dir=cache_dir,
                                         extra_columns=extra_columns, **kwargs)  # fmt: skip
            else:
                tr = io.read_levelx(*args, extra_columns=extra_columns, **kwargs)
        else:
            if cache:
                raise ValueError("cache=True is available for LevelX recordings only")
            tr = io.read_ngsim(self.tracks, extra_columns=extra_columns, **kwargs)
        tr.meta["catalog"] = {
            "dataset": self.dataset, "version": self.version, "recording": self.recording_id,
        }  # fmt: skip
        return tr

    def describe(self) -> dict[str, Any]:
        """Data set conventions plus this recording's metadata and file names."""
        d = describe(self.dataset)
        d.update(
            recording=self.recording_id, version=self.version, location=self.location,
            frame_rate=self.frame_rate, files=[p.name for p in
            (self.tracks, self.tracks_meta, self.recording_meta) if p is not None],
            recording_meta=self.meta(),
        )  # fmt: skip
        return d


def _levelx_recordings(info: DatasetInfo, folder: Path) -> list[Recording]:
    data = folder / "data" if (folder / "data").is_dir() else folder
    m = re.search(r"v(\d+(?:\.\d+)*)$", folder.name, flags=re.IGNORECASE)
    out = []
    for t in sorted(data.glob("*_tracks.csv")):
        rid = t.name[: -len("_tracks.csv")]
        tm, rm = data / f"{rid}_tracksMeta.csv", data / f"{rid}_recordingMeta.csv"
        out.append(Recording(info.name, rid, t, tm if tm.exists() else None,
                             rm if rm.exists() else None, m.group(1) if m else None))  # fmt: skip
    return out


def _ngsim_recordings(folder: Path) -> list[Recording]:
    out = []
    for t in sorted(folder.glob("**/trajectories-*.txt")):
        rel = t.relative_to(folder).parts
        site = rel[0] if len(rel) > 1 else ""
        period = t.parent.name if len(rel) > 2 else t.stem.replace("trajectories-", "")
        out.append(Recording("NGSIM", f"{site}/{period}", t))
    return out


def recordings(
    name: str, home: str | Path | None = None, folder: str | Path | None = None
) -> list[Recording]:
    """All recordings of data set ``name``, sorted by recording id.

    Args:
        name: Data set name (case-insensitive).
        home: Data home; default ``$TRAJFLOW_DATA_HOME`` (or ``$PYSSMS_DATA_HOME``).
        folder: The data set's folder, overriding the search below the data home.

    Raises:
        FileNotFoundError: The data set is not found.
    """
    info = _info(name)
    f = Path(folder) if folder is not None else dataset_folder(info.name, home)
    if f is None or not f.is_dir():
        raise FileNotFoundError(
            f"{info.name} not found below the data home (expected a folder matching "
            f"{info.folder_glob!r}); see trajflow.catalog.access_guide({info.name!r})"
        )
    recs = _ngsim_recordings(f) if info.family == "NGSIM" else _levelx_recordings(info, f)
    return sorted(recs, key=lambda r: r.recording_id)


def recording(name: str, recording_id: str | int, home: str | Path | None = None) -> Recording:
    """One recording by id (``"01"`` or ``1`` for LevelX; ``"US-101/0750am-0805am"`` for NGSIM)."""
    recs = recordings(name, home)
    want = str(recording_id)
    for r in recs:
        if r.recording_id == want or (want.isdigit() and r.recording_id.isdigit()
                                      and int(r.recording_id) == int(want)):  # fmt: skip
            return r
    raise KeyError(f"{name}: no recording {recording_id!r}; have {[r.recording_id for r in recs]}")


def iter_trajectories(
    name: str,
    home: str | Path | None = None,
    ids: Sequence[str | int] | None = None,
    **read_kwargs: Any,
) -> Iterator[tuple[Recording, Trajectories]]:
    """Yield ``(recording, trajectories)`` one recording at a time (only one in memory)."""
    recs = recordings(name, home) if ids is None else [recording(name, i, home) for i in ids]
    for r in recs:
        yield r, r.read(**read_kwargs)


def describe(name: str) -> dict[str, Any]:
    """Conventions of data set ``name`` as a plain dictionary (units, frame, reader, licence)."""
    i = _info(name)
    return {
        "dataset": i.name, "family": i.family, "reader": f"trajflow.io.{i.reader}",
        "layout": i.layout, "nominal_frame_rate_hz": i.nominal_frame_rate,
        "site_kind": i.site_kind, "units": dict(i.units), "coordinates": i.coordinates,
        "neighbour_columns": list(i.neighbour_columns), "licence": i.licence,
        "access_url": i.access_url, "tools_url": i.tools_url,
    }  # fmt: skip


def access_guide(name: str | None = None) -> str:
    """How to obtain data set ``name`` (or all of them): official page and licence summary.

    ``trajflow`` cannot check or grant access rights; the provider's licence text is binding.
    """
    names = [_info(name).name] if name is not None else list(DATASETS)
    lines = []
    for n in names:
        i = DATASETS[n]
        lines += [f"{i.name} ({i.site_kind})", f"  access:  {i.access_url}",
                  f"  licence: {i.licence}"]  # fmt: skip
        if i.tools_url:
            lines.append(f"  tools:   {i.tools_url}")
        lines.append(f"  folder:  <data home>/{i.folder_glob}")
    lines.append(f"Data home: the home= argument or ${ENV_VAR}.")
    return "\n".join(lines)
