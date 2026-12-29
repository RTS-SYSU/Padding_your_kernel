"""Order-independent layout identity and two-layout sector constraints."""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, permutations, product
import json
from pathlib import Path
from unittest import TestCase

from padding_your_kernel import binding, diagnostics
from padding_your_kernel.expression import audit
from padding_your_kernel.instructions import project
from padding_your_kernel.pair_labels import paired_labels, validate_transitions


def example():
    cfg = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "configs/expressions/two-rows-wide.json"
        ).read_bytes()
    )
    s = audit(cfg)
    assert s["pad"] == 8
    h = dict(
        cubin="4" * 64,
        kernel="mapped",
        target="M",
        pad=8,
        grid=cfg["grid"],
        block=cfg["block"],
    )
    decl = dict(
        **h,
        source="one store per active lane",
        operands={
            "M": dict(
                rows=6,
                width=128,
                element_bytes=4,
                phases=[dict(count=1, ops=cfg["accesses"])],
            )
        },
    )
    bases = {"M": 4096}
    data = project(dict(**h, shape=[6, 128], bases=bases), decl, retain=True)
    projection = dict(
        source=decl["source"],
        hashes={"log_sha256": "5" * 64},
        issued=data["issued"],
        transitions=data["operands"]["M"]["transitions"],
        transition_source=decl["source"],
    )
    row = dict(
        projection=projection,
        bases=bases,
        counters=dict(global_read=[0, 0], global_write=[8, 8]),
        reconstruction=data,
    )
    return s, dict(orders=dict(forward=row), identity=h)


class BindingTests(TestCase):
    def test_least_spread_against_weighted_requests(self):
        # Three independent weights. The greatest possible sum of three
        # determinants here is 3*(2*3-1*1)=15. Enumerate bounded integer
        # directions, then rescale uniformly to meet the target totals.
        points = list(product((1, 2), repeat=2))
        for moves in combinations_with_replacement(points, 3):
            ref = {}
            for w in product(range(1, 16), repeat=3):
                a, b = (sum(x[j] * c for x, c in zip(moves, w)) for j in (0, 1))
                t = Fraction(a, b)
                spread = Fraction(max(w), min(w))
                ref[t] = min(spread, ref.get(t, spread))
            for u, v in product(range(1, 4), repeat=2):
                r = binding.required_spread(Counter(moves), (u, v))
                best = ref.get(Fraction(u, v))
                assert r["minimum_ratio"] == (str(best) if best else None)
                if best:
                    w = list(map(Fraction, r["weights"]))
                    assert min(w) > 0 and max(w) / min(w) == best
                    for j, m in enumerate([u, v]):
                        assert (
                            sum(x[j] * x[2] * c for x, c in zip(r["histogram"], w)) == m
                        )

    def test_boundary_directions_extra_copies_and_unbounded_integers(self):
        x = 2**90
        counts = Counter({(1, 1): x, (2, 1): x})
        same = binding.required_spread(counts, [6 * x, 4 * x])
        assert same["minimum_ratio"] == "1" and same["weights"] == ["2", "2"]
        no = binding.required_spread(counts, [3, 3])
        assert no["nonnegative_relaxation"] and no["minimum_ratio"] is None
        assert not no["additional_copies_relaxation"]
        no = binding.required_spread(counts, [0, 0])
        assert no["minimum_ratio"] is None and no["nonnegative_relaxation"]
        no = binding.required_spread(counts, [0, 1])
        assert no["minimum_ratio"] is None and not no["nonnegative_relaxation"]
        growth = binding.required_spread(counts, [3 * x + 7, 2 * x + 4])
        assert growth["extra_requests"]["lower"] == 4
        assert growth["extra_requests"]["attained_by"] == [[1, 1, 1], [2, 1, 3]]
        for bad in ({}, {(1, 0): 1}, {(1, True): 1}, {(1, 1): 0}):
            with self.assertRaises(ValueError):
                binding.required_spread(bad, [1, 1])

    def test_change_lower_bound_all_small_pairings(self):
        points = [(1, 1, 2, 1), (2, 1, 1, 1), (2, 1, 2, 1), (2, 2, 2, 1)]
        groups = [x for n in (2, 3) for x in combinations_with_replacement(points, n)]
        for a, b in product(groups, repeat=2):
            labels = paired_labels(Counter(a), [[*x, n] for x, n in Counter(b).items()])
            for level, indices in [("sectors", (0, 2)), ("joint", (0, 1, 2, 3))]:
                # Exhaust every pairing, including leftover counts on either side.
                small, large = sorted((a, b), key=len)
                k = max(
                    sum(
                        all(x[j] == y[j] for j in indices)
                        for x, y in zip(small, others)
                    )
                    for others in permutations(large)
                )
                assert labels[level]["max_unchanged"] == k
                assert labels[level]["min_edits"] == len(large) - k
                assert labels[level]["min_changed_among_paired"] == len(small) - k
            assert labels["joint"]["min_edits"] >= labels["sectors"]["min_edits"]

    def test_invalid_transition_evidence(self):
        issued = [[0, 0, 4, 0], [0, 0, 6, 2]]
        ok = [2, 1, 3, 1, 2]
        validate_transitions({"st": [ok]}, issued)
        for invalid in (
            [],
            [ok, ok],
            [[2, 1, 3, 1, 1]],
            [[4, 1, 6, 1, 1]],
            [[2, 1, 3, 1, True]],
        ):
            with self.assertRaises(ValueError):
                validate_transitions({"st": invalid}, issued)
        with self.assertRaises(ValueError):
            validate_transitions({"ld": [ok]}, issued)

    def test_identity_and_exclusion_tiers(self):
        view, report = example()

        def test():
            return binding.compare(view, report, shape=[6, 128])["orders"]["forward"]

        obs = test()
        assert obs["qualified"] and obs["ld"]["status"] == "absent"
        assert obs["st"]["paired_labels"]["joint"]["min_edits"] == 0
        row = report["orders"]["forward"]
        row["excluded"] = "cta_restored"
        assert not test()["qualified"]
        row.pop("excluded")
        row["counters"]["global_write"] = [8, 9]
        assert not test()["whole_totals_match"] and not test()["qualified"]
        row["bases"]["M"] += 32
        assert test()["st"]["labels_excluded"] == "line_phase_or_unit_unverified"
        row["bases"]["M"] += 4
        assert test()["excluded"] == "sector_phase_unverified"
        row["bases"]["M"] = 4096
        row["reconstruction"]["operands"]["M"]["element_bytes"] = 8
        assert test()["excluded"] == "element_size_mismatch"
        row.pop("reconstruction")
        row.pop("projection")
        assert test()["excluded"] == "missing_issued_projection"

    def test_3d_grid_requires_a_declaration(self):
        s, obs = example()
        obs["identity"].update(grid=[1, 1, 2], block=[32, 1, 1])
        assert (
            binding.compare(s, obs, shape=[6, 128])["excluded"]
            == "grid_folding_undeclared"
        )
        assert "excluded" not in binding.compare(
            s, obs, shape=[6, 128], fold_grid_z=True
        )
        assert (
            binding.compare(s, obs, shape=[128, 6])["excluded"]
            == "target_shape_unverified"
        )
        obs["identity"]["block"] = [32, 1, 2]
        assert (
            binding.compare(s, obs, shape=[6, 128], fold_grid_z=True)["excluded"]
            == "block_mismatch"
        )
        obs["identity"]["pad"] = 32
        assert (
            binding.compare(s, obs, shape=[6, 128])["excluded"]
            == "different_layout_decision"
        )
        with self.assertRaisesRegex(ValueError, "explicit"):
            diagnostics.diagnose(["missing"], fold_grid_z=True)

    def test_acknowledge_external_transition_premise(self):
        _, obs = example()
        row = obs["orders"]["forward"]["projection"]
        cap = dict(receipt=obs["identity"], hashes=row["hashes"])
        assert diagnostics._projection(cap, row) == ([[0, 0, 8, 0]] * 2, None)
        row.pop("transition_source")
        with self.assertRaisesRegex(ValueError, "evidence"):
            diagnostics._projection(cap, row)
