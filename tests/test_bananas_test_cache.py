import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "sota" / "Surrogate")
)

from naslib.optimizers.discrete.bananas.optimizer import (
    Bananas,
    _limit_cached_test_set,
)
from naslib.search_spaces import NasBench301SearchSpace


class _FakeArchitecture:
    def __init__(self, arch_hash):
        self.arch_hash = arch_hash

    def get_hash(self):
        return self.arch_hash


class _FakeModel:
    def __init__(self, arch_hash):
        self.arch = _FakeArchitecture(arch_hash)
        self.arch_hash = arch_hash


def test_cached_test_set_is_limited_with_accuracies_aligned():
    architectures = [f"arch-{index}" for index in range(1000)]
    accuracies = [float(index) for index in range(1000)]

    limited_architectures, limited_accuracies = _limit_cached_test_set(
        architectures, accuracies, test_size=10
    )

    assert limited_architectures == architectures[:10]
    assert limited_accuracies == accuracies[:10]


def test_cached_test_set_rejects_misaligned_architectures_and_accuracies():
    try:
        _limit_cached_test_set(["arch"], [90.0, 91.0], test_size=1)
    except ValueError as error:
        assert "different lengths" in str(error)
    else:
        raise AssertionError("Expected mismatched cached test data to fail")


def test_candidate_filter_keeps_holdout_fixed_and_fills_rejected_candidates():
    replacement = _FakeModel("replacement")
    optimizer = type(
        "OptimizerStub",
        (),
        {
            "test_hashes": {"holdout"},
            "k": 1,
            "_sample_new_model": lambda self: replacement,
        },
    )()

    candidates = Bananas._filter_test_candidates(
        optimizer, [_FakeModel("holdout"), _FakeModel("candidate")]
    )

    assert [candidate.arch_hash for candidate in candidates] == [
        "candidate",
        "replacement",
    ]
    assert optimizer.test_hashes == {"holdout"}


def test_candidate_filter_excludes_training_architectures_and_deduplicates():
    replacements = iter([
        _FakeModel("new-1"),
        _FakeModel("new-2"),
        _FakeModel("new-3"),
    ])
    optimizer = type(
        "OptimizerStub",
        (),
        {
            "test_hashes": {"holdout"},
            "train_data": [_FakeModel("already-trained")],
            "k": 1,
            "_sample_new_model": lambda self: next(replacements),
        },
    )()

    candidates = Bananas._filter_test_candidates(
        optimizer,
        [
            _FakeModel("already-trained"),
            _FakeModel("holdout"),
            _FakeModel("candidate"),
            _FakeModel("candidate"),
        ],
    )

    hashes = [candidate.arch_hash for candidate in candidates]
    assert hashes == ["candidate", "new-1", "new-2", "new-3"]
    assert len(hashes) == len(set(hashes))


def test_random_sampling_excludes_previously_evaluated_architectures():
    class _SamplingArchitecture(_FakeArchitecture):
        def __init__(self, sample_hashes):
            super().__init__(None)
            self.sample_hashes = sample_hashes

        def sample_random_architecture(self, **kwargs):
            self.arch_hash = next(self.sample_hashes)

    class _SearchSpace:
        instantiate_model = False

        def __init__(self, sample_hashes):
            self.sample_hashes = sample_hashes

        def clone(self):
            return _SamplingArchitecture(self.sample_hashes)

    samples = iter(["already-trained", "holdout", "new"])
    optimizer = type(
        "OptimizerStub",
        (),
        {
            "test_size": 1,
            "test_hashes": {"holdout"},
            "train_data": [_FakeModel("already-trained")],
            "search_space": _SearchSpace(samples),
            "dataset_api": {},
            "load_labeled": True,
        },
    )()

    model = Bananas._sample_new_model(optimizer)

    assert model.arch_hash == "new"


def test_uninstantiated_nb301_clone_does_not_copy_model_graph():
    search_space = NasBench301SearchSpace()
    search_space.instantiate_model = False
    search_space.compact = (((0, 0),) * 8, ((0, 0),) * 8)

    clone = search_space.clone()

    assert clone.number_of_nodes() == 0
    assert clone.instantiate_model is False
    assert clone.get_compact() == search_space.get_compact()
    assert clone is not search_space
