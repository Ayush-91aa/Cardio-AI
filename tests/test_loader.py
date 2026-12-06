"""
CardioAI Test Suite: Waveform Loader Tests
==========================================
Verifies that WFDB records are loaded with standard 12-lead dimensions,
correct sampling frequency, and canonical lead naming sequence.
"""

from pathlib import Path
import numpy as np
import pytest

from cardioai.data.loader import (
    STANDARD_12_LEADS,
    reorder_leads_to_standard,
    load_wfdb_record,
)


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_reorder_leads_standard():
    """Verify lead reordering into standard clinical sequence."""
    sample_signal = np.ones((100, 12))
    # Provide leads in scrambled order with non-canonical casing
    scrambled_leads = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "AVR", "AVL", "AVF"]
    std_sig, std_leads = reorder_leads_to_standard(sample_signal, scrambled_leads)

    assert std_leads == STANDARD_12_LEADS
    assert std_sig.shape == (100, 12)


def test_reorder_leads_invalid():
    """Verify ValueError is raised if any standard lead is missing."""
    sample_signal = np.ones((100, 11))
    incomplete_leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5"]
    with pytest.raises(ValueError):
        reorder_leads_to_standard(sample_signal, incomplete_leads)


def test_load_sample_wfdb_record_if_present(repo_root):
    """Verify loading real PTB-XL record if record 00001_lr is present."""
    rec_path = repo_root / "data" / "raw" / "ptbxl" / "records100" / "00000" / "00001_lr"
    if not (rec_path.with_suffix(".hea").is_file() and rec_path.with_suffix(".dat").is_file()):
        pytest.skip("Record 00001_lr not yet downloaded.")

    sig, fs, leads = load_wfdb_record(rec_path, expected_fs=100)
    assert fs == 100
    assert sig.shape == (1000, 12)
    assert leads == STANDARD_12_LEADS
    assert not np.isnan(sig).any()
