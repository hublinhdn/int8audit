from int8audit.audit_config import check_comparison, check_overlap, check_rule, entropy_candidates
from int8audit.noise import NoiseResult
from int8audit.quantize import RULES


def test_entropy_candidates():
    assert entropy_candidates(128, 128) == 1
    assert entropy_candidates(2048, 128) == 961


def test_default_entropy_is_flagged():
    found = check_rule(RULES["entropy_default"])
    assert [f.code for f in found] == ["ENTROPY_SINGLE_THRESHOLD"]
    assert found[0].severity == "warning" and "entropy2048" in found[0].message


def test_entropy2048_and_minmax_are_clean():
    assert check_rule(RULES["entropy2048"]) == []
    assert check_rule(RULES["minmax"]) == []


def test_mismatched_n_and_single_draw():
    a = NoiseResult("m", "minmax", 64, [1, 2], [0.5, 0.5], {})
    b = NoiseResult("m", "percentile99.99", 256, [1], [0.6], {})
    codes = {f.code for f in check_comparison([a, b])}
    assert codes == {"MISMATCHED_N", "SINGLE_DRAW"}


def test_same_n_many_draws_is_clean():
    a = NoiseResult("m", "minmax", 256, [1, 2], [0.5, 0.5], {})
    b = NoiseResult("m", "percentile99.99", 256, [1, 2], [0.6, 0.6], {})
    assert check_comparison([a, b]) == []


def test_overlap_is_an_error():
    found = check_overlap([1, 2, 3], [3, 4])
    assert found[0].severity == "error" and found[0].code == "CALIB_EVAL_OVERLAP" and "1" in found[0].message
    assert check_overlap([1, 2], [3, 4]) == []


def test_pool_checks():
    from int8audit.audit_config import check_pool

    assert [f.code for f in check_pool(100, [150])] == ["CALIB_POOL_TOO_SMALL"]
    assert [f.code for f in check_pool(100, [80])] == ["DRAWS_OVERLAP"]
    assert check_pool(1000, [64, 256]) == []


def test_a_single_seed_is_flagged_before_anything_is_measured():
    from int8audit.audit_config import check_seeds

    assert [f.code for f in check_seeds([1])] == ["SINGLE_DRAW"]
    assert check_seeds([1, 2]) == []
