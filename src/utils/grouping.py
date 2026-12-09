"""Speaker / session id extraction for group-disjoint cross-validation.

Kept independent of torch and of the dataset classes so that the splitting
logic can be unit-tested (see ``tests/test_grouping.py``) and reused by any
script that needs to know which session or speaker an utterance belongs to.

File-name conventions handled here:

* IEMOCAP: ``.../Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav``
  -> session ``Ses01``, speaker ``Ses01F``.
* ESD: ``.../0011/Neutral/0011_000256.wav`` -> speaker ``0011``.
"""

import os
import re
from typing import Callable, Optional, Tuple

_IEMOCAP_SESSION_RE = re.compile(r"(Ses\d{2})")
_IEMOCAP_SPEAKER_RE = re.compile(r"(Ses\d{2}[FM])")
_ESD_SPEAKER_RE = re.compile(r"(\d{4})_\d+\.wav")

#: ``group_by`` values that explicitly request a group-disjoint split.
GROUP_BY_CHOICES = ("auto", "session", "speaker")


def _basename(path: str) -> str:
    return os.path.basename(str(path).replace("\\", "/"))


def extract_iemocap_session(path: str) -> str:
    """Return the session id (``Ses01`` .. ``Ses05``) of an IEMOCAP wav path."""
    name = _basename(path)
    m = _IEMOCAP_SESSION_RE.search(name)
    if m is None:
        # Fall back to the parent directory, which is also named Ses01F_impro01.
        m = _IEMOCAP_SESSION_RE.search(str(path))
    if m is None:
        raise ValueError("Cannot extract IEMOCAP session id from path: {}".format(path))
    return m.group(1)


def extract_iemocap_speaker(path: str) -> str:
    """Return the speaker id (``Ses01F`` .. ``Ses05M``) of an IEMOCAP wav path."""
    name = _basename(path)
    m = _IEMOCAP_SPEAKER_RE.search(name)
    if m is None:
        m = _IEMOCAP_SPEAKER_RE.search(str(path))
    if m is None:
        raise ValueError("Cannot extract IEMOCAP speaker id from path: {}".format(path))
    return m.group(1)


def extract_esd_speaker(path: str) -> str:
    """Return the ESD speaker id (e.g. ``0011``) of ``0011_000256.wav``."""
    name = _basename(path)
    m = _ESD_SPEAKER_RE.search(name)
    if m is None:
        raise ValueError("Cannot extract ESD speaker id from path: {}".format(path))
    return m.group(1)


#: Backwards-compatible alias: the original helper was ESD-specific.
extract_speaker_id = extract_esd_speaker


GROUP_EXTRACTORS = {
    "iemocap_session": extract_iemocap_session,
    "iemocap_speaker": extract_iemocap_speaker,
    "esd_speaker": extract_esd_speaker,
}

#: Default grouping per dataset when ``group_by="auto"``.
_AUTO_GROUP = {
    "IEMOCAP": "session",
    "ESD": "speaker",
}

#: Which extractor implements a (dataset, grouping) pair.
_DATASET_EXTRACTOR = {
    ("IEMOCAP", "session"): "iemocap_session",
    ("IEMOCAP", "speaker"): "iemocap_speaker",
    ("ESD", "speaker"): "esd_speaker",
}


def resolve_group_extractor(
    data_name: str, group_by: Optional[str] = None
) -> Tuple[Optional[str], Optional[Callable[[str], str]]]:
    """Map ``(dataset, group_by)`` to ``(canonical_name, extractor)``.

    ``group_by`` accepts ``None`` / ``"label"`` (no grouping -- a plain
    stratified-by-label split), ``"auto"`` (session for IEMOCAP, speaker for
    ESD), or an explicit ``"session"`` / ``"speaker"``.

    Returns ``(None, None)`` when no group split is requested.
    """
    if group_by in (None, "", "label", "none", "stratified"):
        return None, None

    name = str(group_by).strip().lower()
    if name == "auto":
        name = _AUTO_GROUP.get(data_name, "speaker")
    if name not in GROUP_BY_CHOICES:
        raise ValueError(
            "Unsupported group_by={!r}; expected one of {}.".format(
                group_by, (None,) + GROUP_BY_CHOICES
            )
        )
    if name == "auto":  # pragma: no cover - guarded by the mapping above
        raise ValueError(
            "Cannot infer a grouping for data_name={!r}; pass group_by explicitly.".format(
                data_name
            )
        )

    key = _DATASET_EXTRACTOR.get((data_name, name))
    if key is None:
        raise ValueError(
            "No {!r} grouping is defined for data_name={!r} (available: {}).".format(
                name, data_name, sorted(k for d, k in _DATASET_EXTRACTOR if d == data_name)
            )
        )
    return name, GROUP_EXTRACTORS[key]


def extract_groups(paths, data_name: str, group_by: str):
    """Apply the resolved extractor to every path, returning the group ids."""
    name, extractor = resolve_group_extractor(data_name, group_by)
    if extractor is None:
        return None, []
    return name, [extractor(p) for p in paths]
