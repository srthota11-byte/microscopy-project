from microscopy_benchmark.training_records import format_losses


def test_unevaluated_validation_loss_is_missing_not_zero():
    result = format_losses([1.] * 100, [.5] * 100)
    assert result["validation_evaluated_epochs"] == [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert sum(value is None for value in result["validation"]) == 89
    assert result["validation"][99] is None
    assert result["validation"][10] == .5
    assert result["validation_raw"][99] == .5


def test_measured_zero_loss_is_retained():
    result = format_losses([0.] * 6, [0.] * 6)
    assert result["validation"][0] == 0
    assert result["validation"][5] == 0
    assert result["validation"][1] is None
