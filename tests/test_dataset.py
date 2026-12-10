from policyguard.evaluation.dataset import DEFAULT_DATASET_PATH, load_golden_dataset


def test_golden_dataset_loads_and_has_reasonable_size():
    examples = load_golden_dataset(DEFAULT_DATASET_PATH)
    assert 20 <= len(examples) <= 60


def test_golden_dataset_ids_are_unique():
    examples = load_golden_dataset(DEFAULT_DATASET_PATH)
    ids = [e.id for e in examples]
    assert len(ids) == len(set(ids))


def test_golden_dataset_covers_the_ingested_corpus_broadly():
    examples = load_golden_dataset(DEFAULT_DATASET_PATH)
    answerable = [e for e in examples if e.answerable]
    doc_ids = {e.expected_doc_id for e in answerable}
    sections = {e.expected_section for e in answerable}
    assert doc_ids == {"hr-policy-dec-2025"}
    assert len(sections) >= 10


def test_golden_dataset_includes_unanswerable_negatives():
    examples = load_golden_dataset(DEFAULT_DATASET_PATH)
    unanswerable = [e for e in examples if not e.answerable]
    assert len(unanswerable) >= 4
