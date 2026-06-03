from creditpulse.data import generate_credit_events, train_test_split


def test_synthetic_data_is_reproducible():
    left = generate_credit_events(rows=250, seed=7)
    right = generate_credit_events(rows=250, seed=7)
    assert left.equals(right)
    assert {"target_default", "age_band", "province", "employment_status"}.issubset(left.columns)


def test_train_test_split_is_deterministic():
    frame = generate_credit_events(rows=300, seed=11)
    train_a, test_a = train_test_split(frame, seed=11)
    train_b, test_b = train_test_split(frame, seed=11)
    assert train_a.equals(train_b)
    assert test_a.equals(test_b)
    assert len(train_a) + len(test_a) == len(frame)

