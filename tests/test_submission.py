import numpy as np
import pandas as pd
import pytest

from casmi import _official_metric as official
from casmi.submission import FILL, make_submission, validate_submission


def test_format_and_fill():
    preds = {"m1": ["CCO", "CC"], "m2": [], "m3": [f"C{'C' * i}O" for i in range(30)]}
    sub = make_submission(preds, ["m1", "m2", "m3", "m4"])
    assert list(sub.columns) == ["molecule_id", "smiles"]
    assert sub.smiles.tolist()[:2] == ["CCO;CC", FILL]
    assert len(sub.smiles[2].split(";")) == 25
    assert sub.smiles[3] == FILL
    validate_submission(sub, ["m1", "m2", "m3", "m4"])


def test_submission_is_accepted_by_official_metric():
    preds = {"m1": ["CC", "CCO"], "m2": []}
    sub = make_submission(preds, ["m1", "m2"])
    solution = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO", "c1ccccc1"]})
    assert official.score(solution, sub, "molecule_id") == pytest.approx(0.25)


@pytest.mark.parametrize("bad", [
    pd.DataFrame({"molecule_id": ["m1", "m1"], "smiles": ["C", "C"]}),
    pd.DataFrame({"molecule_id": ["m1"], "smiles": [np.nan]}),
    pd.DataFrame({"molecule_id": ["m1"], "smiles": [" ; "]}),
    pd.DataFrame({"molecule_id": ["m1"], "smiles": [";".join(["C"] * 26)]}),
    pd.DataFrame({"molecule_id": ["m2"], "smiles": ["C"]}),
    pd.DataFrame({"id": ["m1"], "smiles": ["C"]}),
])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        validate_submission(bad, ["m1"])
