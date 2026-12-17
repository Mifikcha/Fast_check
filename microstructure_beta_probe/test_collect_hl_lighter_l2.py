from collect_hl_lighter_l2 import metrics, valid_book, vwap


def test_vwap_and_valid_book() -> None:
    bids, asks = [(100.0, 30.0), (99.0, 30.0)], [(101.0, 30.0), (102.0, 30.0)]
    assert valid_book(bids, asks)
    assert vwap(asks, 2_000) == 101.0
    values = metrics(bids, asks)
    assert values["buy_slip_bps_2000"] > 0
    assert values["sell_slip_bps_2000"] > 0
