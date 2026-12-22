import numpy as np
import pandas as pd
import pytest

from experiments.nfci_rebound import difference
from experiments.nfci_vintages import align, parse


def test_vintage_uses_same_version_for_both_fridays():
    rows = parse(b"observation_date,NFCIRISK_20240307,NFCIRISK_20240314\n"
                 b"2024-02-23,-0.5,-0.5\n2024-03-01,-0.3,-0.1\n2024-03-08,,0.2\n",
                 ["2024-03-07","2024-03-14"])
    assert rows[0]["change"] == pytest.approx(.2)
    assert rows[1]["change"] == pytest.approx(.3)
    market = pd.DataFrame(dict(date=["a","b","c","d"],available_at=[
        "2024-03-08T04:59Z","2024-03-08T05:00Z","2024-03-15T03:59Z","2024-03-15T04:00Z"]))
    actual = align(market,pd.DataFrame(rows)).change
    assert np.isnan(actual.iloc[0])
    np.testing.assert_allclose(actual.iloc[1:],[.2,.2,.3])


def test_missing_week_never_acquires_an_earlier_observation():
    latest = parse(b"observation_date,NFCIRISK_20241107\n2024-10-11,-0.6\n2024-10-18,-0.2\n",
                   ["2024-11-07"])
    assert latest[0]["change"] is None
    with pytest.raises(ValueError):
        parse(b"observation_date,NFCIRISK_20241107\n2024-11-08,-0.6\n",["2024-11-07"])
    with pytest.raises(ValueError):
        parse(b"observation_date,NFCIRISK_20241114\n2024-10-25,-0.6\n",["2024-11-07"])


def test_same_wave_contrast_cancels_wave_mix_and_handles_missing_arm():
    # Both risk groups have the same within-wave outcome rate despite differing wave mixes.
    counts = np.array([[[20,15],[4,3]],[[4,1],[20,5]],[[5,0],[0,0]]])
    assert difference(counts) == 0
    counts[0,1,1] = 4
    assert difference(counts) == pytest.approx(.125)
    assert difference(counts[2:]) is None
