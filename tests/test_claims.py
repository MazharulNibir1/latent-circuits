from unify.claims import score


def test_scoring_handles_exponents_missing_and_nan():
    T = {"X": dict(experiment="e", claim="", source="", paper_value="", reproduced="a < 1e-6 and b >= 0.9", partial="a < 0.1")}
    st = lambda **m: score(T, {"e": m})[0]["status"]
    assert st(a=1e-9, b=0.95) == "reproduced"
    assert st(a=1e-9, b=0.5) == "partial"
    assert st(a=1.0, b=1.0) == "not reproduced"
    assert st(a=1e-9) == "not testable" and st(a=float("nan"), b=1.0) == "not testable"
