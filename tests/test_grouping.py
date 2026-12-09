"""Unit tests for ``utils/grouping.py`` (speaker / session id extraction).

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from utils import grouping  # noqa: E402

IEMOCAP = (
    r"F:\data\IEMOCAP_full_release\Session1\sentences\wav"
    r"\Ses01F_impro01\Ses01F_impro01_F000.wav"
)
ESD = r"F:\data\esd\0011\Neutral\0011_000256.wav"


class IemocapTests(unittest.TestCase):
    def test_session(self):
        self.assertEqual(grouping.extract_iemocap_session(IEMOCAP), "Ses01")

    def test_speaker(self):
        self.assertEqual(grouping.extract_iemocap_speaker(IEMOCAP), "Ses01F")

    def test_forward_slashes(self):
        path = IEMOCAP.replace("\\", "/")
        self.assertEqual(grouping.extract_iemocap_session(path), "Ses01")
        self.assertEqual(grouping.extract_iemocap_speaker(path), "Ses01F")

    def test_missing_id_raises(self):
        with self.assertRaises(ValueError):
            grouping.extract_iemocap_session("unknown.wav")


class EsdTests(unittest.TestCase):
    def test_speaker(self):
        self.assertEqual(grouping.extract_esd_speaker(ESD), "0011")

    def test_backward_compatible_alias(self):
        self.assertIs(grouping.extract_speaker_id, grouping.extract_esd_speaker)


class ResolveTests(unittest.TestCase):
    def test_none_means_no_grouping(self):
        self.assertEqual(grouping.resolve_group_extractor("IEMOCAP", None), (None, None))
        self.assertEqual(
            grouping.resolve_group_extractor("IEMOCAP", "label"), (None, None)
        )

    def test_auto_is_dataset_dependent(self):
        name, fn = grouping.resolve_group_extractor("IEMOCAP", "auto")
        self.assertEqual(name, "session")
        self.assertIs(fn, grouping.extract_iemocap_session)

        name, fn = grouping.resolve_group_extractor("ESD", "auto")
        self.assertEqual(name, "speaker")
        self.assertIs(fn, grouping.extract_esd_speaker)

    def test_explicit_choices(self):
        name, fn = grouping.resolve_group_extractor("IEMOCAP", "speaker")
        self.assertEqual(name, "speaker")
        self.assertIs(fn, grouping.extract_iemocap_speaker)

    def test_unsupported_combination_raises(self):
        with self.assertRaises(ValueError):
            grouping.resolve_group_extractor("ESD", "session")
        with self.assertRaises(ValueError):
            grouping.resolve_group_extractor("MELD", "speaker")
        with self.assertRaises(ValueError):
            grouping.resolve_group_extractor("IEMOCAP", "session-id")

    def test_extract_groups(self):
        name, groups = grouping.extract_groups([IEMOCAP, IEMOCAP], "IEMOCAP", "auto")
        self.assertEqual(name, "session")
        self.assertEqual(groups, ["Ses01", "Ses01"])


if __name__ == "__main__":
    unittest.main()
