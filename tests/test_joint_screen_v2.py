"""Tests for J02 research-only two-arm D3 screening, sketches, stratification, and caps."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clipr_net import joint, policies
from clipr_net.contract import ContractError
from studies.joint import generators as gen
from studies.joint import screen


def _direct_sums(x: np.ndarray, w: np.ndarray, masks) -> dict[tuple[int, ...], int]:
    out = {}
    wf = w.astype(np.int64)
    for mask in masks:
        chi = np.ones(x.shape[0], dtype=np.int64)
        for bit in mask:
            chi *= 2 * x[:, bit].astype(np.int64) - 1
        out[tuple(mask)] = int(np.dot(wf, chi))
    return out


class JointScreenV2Tests(unittest.TestCase):
    def test_defaults_and_lightweight_package(self) -> None:
        self.assertEqual(policies.DEFAULT, "direct")
        self.assertEqual(policies.DEFAULT_STYLE, "mlp")
        self.assertEqual(joint.FIXED_PI, 0.5)
        self.assertEqual(joint.RESOURCE_LIMITS["max_ram_bytes"], 256 * 1024 * 1024)
        self.assertEqual(joint.RESOURCE_LIMITS["max_d_order3"], 64)
        self.assertEqual(joint.RESOURCE_LIMITS["max_d_order2"], 128)
        self.assertEqual(joint.RESOURCE_LIMITS["max_wall_seconds"], 120.0)

    def test_order2_histogram_exact_with_padding_and_blocks(self) -> None:
        rng = np.random.default_rng(120201)
        for d, expected_pad in ((6, 8), (10, 12), (15, 16), (17, 20)):
            n = 123
            x = rng.integers(0, 2, size=(n, d), dtype=np.uint8)
            w = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
            hist = screen.group_pair_histogram(x, w, h=4, blocks=3, chunk_size=37, return_counts=True)
            self.assertEqual(hist["layout"]["d_padded"], expected_pad)
            self.assertEqual(hist["layout"]["dummy_bits"], expected_pad - d)
            self.assertEqual(len(hist["masks"]), d + d * (d - 1) // 2)
            bounds = screen._block_bounds(n, 3)
            for b_idx, (s0, s1) in enumerate(bounds):
                direct = _direct_sums(x[s0:s1], w[s0:s1], hist["masks"])
                for idx, mask in enumerate(hist["masks"]):
                    self.assertEqual(int(hist["block_stats"][b_idx, idx]), direct[mask])
            direct_all = _direct_sums(x, w, hist["masks"])
            for idx, mask in enumerate(hist["masks"]):
                self.assertEqual(int(hist["totals"][idx]), direct_all[mask])
            # Counts sum exactly to n per group and per group-pair.
            self.assertTrue(np.all(hist["group_counts"].sum(axis=1) == n))
            self.assertTrue(np.all(hist["pair_counts"].sum(axis=1) == n))

    def test_order3_histogram_exact_and_fail_closed_caps(self) -> None:
        rng = np.random.default_rng(120202)
        x7 = rng.integers(0, 2, size=(128, 7), dtype=np.uint8)
        w7 = rng.choice(np.array([-1, 1], dtype=np.int8), size=128)
        h3 = screen.group_triple_histogram(x7, w7, h=2, chunk_size=50)
        self.assertEqual(h3["layout"]["d_padded"], 8)
        self.assertEqual(h3["count_triples"], math.comb(7, 3))
        triples = [(i, j, k) for i in range(7) for j in range(i + 1, 7) for k in range(j + 1, 7)]
        direct = _direct_sums(x7, w7, triples)
        for tr in triples:
            self.assertEqual(h3["triple_stats"][tr], direct[tr])
        # Also test h=3 (within-group triple extraction).
        h3_g3 = screen.group_triple_histogram(x7, w7, h=3, chunk_size=64)
        self.assertEqual(h3_g3["triple_stats"], direct)

        # Fail-closed caps: d>64 order-3 -> ContractError(ValueError), RAM -> MemoryError.
        x65 = np.zeros((4, 65), dtype=np.uint8)
        w4 = np.ones(4, dtype=np.int8)
        with self.assertRaises(ValueError):
            screen.group_triple_histogram(x65, w4, h=2)
        with self.assertRaises(ValueError):
            joint.enforce_streaming_caps(128, 3, estimated_bytes=1024)
        with self.assertRaises(MemoryError):
            joint.enforce_streaming_caps(16, 2, estimated_bytes=256 * 1024 * 1024 + 1)
        with self.assertRaises(ContractError):
            joint.enforce_streaming_caps(16, 2, elapsed_seconds=120.1)
        with self.assertRaises(MemoryError):
            screen.group_pair_histogram(x7, w7, h=2, max_ram_bytes=16)

    def test_two_arm_d3_screen_dtos_and_full_topk_verification(self) -> None:
        rng = np.random.default_rng(120203)
        n, d = 2048, 6
        x = rng.integers(0, 2, size=(n, d), dtype=np.uint8)
        s = 2 * x.astype(np.float64) - 1.0
        arms = rng.integers(0, 2, size=n, dtype=np.int8)
        mux = np.where(s[:, 0] > 0, s[:, 1], s[:, 2])
        p = np.where(arms == 1, np.clip(0.5 + 0.35 * mux, 0.01, 0.99), 0.5)
        rewards = (rng.random(n) < p).astype(np.int8)

        # Verify DTO round-trip matches centered_ht_pseudo_outcome exactly.
        probes = [
            joint.TwoArmProbeDTO(tick=i, context_bits=tuple(int(v) for v in x[i]), chosen_arm=int(arms[i]), propensity=0.5)
            for i in range(n)
        ]
        releases = [joint.TwoArmReleaseDTO(tick=i, reward_bit=int(rewards[i])) for i in range(n)]
        xd, ad, rd, pd = screen._validate_dtos_to_arrays(probes, releases, require_fixed_pi=True)
        w = joint.two_arm_integer_weights(ad, rd)
        for i in range(8):
            self.assertEqual(float(w[i]), joint.centered_ht_pseudo_outcome(probes[i], releases[i]))

        # Non-0.5 propensity refused under RQ-01 fixed pi=0.5.
        bad_prop = pd.copy()
        bad_prop[0] = 0.4
        with self.assertRaises(ContractError):
            screen.screen_two_arm_d3(xd, ad, rd, propensity=bad_prop)

        res = screen.screen_two_arm_d3(
            xd,
            ad,
            rd,
            propensity=pd,
            blocks=4,
            top_k=6,
            post_stratify_bits=(0, 1, 2),
            seed=99,
        )
        # U4-C8: ALL top_k frozen candidates verified (k_pred_only never prunes verification).
        self.assertEqual(len(res["verification"]), 6)
        self.assertEqual(set(res["verification"].keys()), set(res["frozen_rank_sum_masks"]))
        self.assertFalse(res["rank_sum_superiority_claimed"])
        self.assertTrue(res["hajek_overall_aux"]["auxiliary_only"])
        self.assertIn((1,), res["accepted_rank_sum"])
        self.assertIn((2,), res["accepted_rank_sum"])
        self.assertGreaterEqual(len(res["accepted_energy_control"]), 2)

        # Equal-score tie-break is learner-seeded (zero coordinate-index bias).
        ties = np.ones(20, dtype=np.float64)
        picks = {screen._topk_random_tie(ties, 1, np.random.default_rng(s))[0] for s in range(40)}
        self.assertGreater(len(picks), 5)

    def test_random_bundle_zero_marginal_xor_and_models(self) -> None:
        rng = np.random.default_rng(120204)
        x = rng.integers(0, 2, size=(1024, 12), dtype=np.uint8)
        s = 2 * x.astype(np.float64) - 1.0
        a = rng.integers(0, 2, size=1024, dtype=np.int8)
        p = np.where(a == 1, 0.5 + 0.35 * (s[:, 1] * s[:, 2]), 0.5)
        y = (rng.random(1024) < p).astype(np.int8)
        w = joint.two_arm_integer_weights(a, y)

        ba = screen.random_bundle_propose(x, w, g=6, m=24, order=2, model="A", seed=17)
        direct = _direct_sums(x, w, ba["proposed_masks"])
        for mask, val in ba["mask_stats"].items():
            self.assertEqual(val, direct[mask])
        self.assertIn((1, 2), ba["mask_stats"])
        self.assertGreaterEqual(abs(ba["mask_stats"][(1, 2)]), ba["threshold_u"])
        expected_pgk = math.comb(12 - 2, 6 - 2) / math.comb(12, 6)
        self.assertAlmostEqual(ba["p_gk"], expected_pgk)

        bb = screen.random_bundle_propose(x, w, g=6, m=4, model="B", seed=17)
        self.assertEqual(bb["total_reads"], 1024)
        self.assertGreaterEqual(bb["fwer_bound"], 0.0)
        self.assertLessEqual(bb["fwer_bound"], 0.05 + 1e-12)

        # g=32 table is 16 GiB -> fail-closed MemoryError.
        x32 = np.zeros((8, 32), dtype=np.uint8)
        w32 = np.ones(8, dtype=np.int8)
        with self.assertRaises(MemoryError):
            screen.random_bundle_propose(x32, w32, g=32, m=1)

    def test_post_stratification_empty_guard_and_aliasing_removal(self) -> None:
        # Empty stratum must fail cleanly (defined=False, never NaN/ZeroDivisionError).
        x_small = np.array([[0, 0], [0, 0], [1, 0], [1, 1]], dtype=np.uint8)
        w_small = np.array([1, -1, 1, -1], dtype=np.int8)
        ps_empty = screen.post_stratify_estimate(x_small, w_small, (0,), strata_bits=(0, 1))
        self.assertFalse(ps_empty["defined"])
        self.assertEqual(ps_empty["reason"], "empty_stratum")
        self.assertEqual(ps_empty["empty_strata_count"], 1)
        self.assertFalse(ps_empty["exact_binomial_valid_for_ps"])

        # Correlated context P(x_0 == x_1) = 0.8 induces aliasing bias on {0}; I2 PS removes it.
        rng = np.random.default_rng(120205)
        n = 4000
        x = rng.integers(0, 2, size=(n, 3), dtype=np.uint8)
        same = rng.random(n) < 0.8
        x[:, 1] = np.where(same, x[:, 0], 1 - x[:, 0])
        s = 2 * x.astype(np.float64) - 1.0
        a = rng.integers(0, 2, size=n, dtype=np.int8)
        mux = np.where(s[:, 0] > 0, s[:, 1], s[:, 2])
        p = np.where(a == 1, 0.5 + 0.35 * mux, 0.5)
        y = (rng.random(n) < p).astype(np.int8)
        w = joint.two_arm_integer_weights(a, y)
        ps = screen.post_stratify_estimate(
            x, w, (0,), strata_bits=(0, 1, 2), alpha=0.05, m_tests=7, chosen_arm=a, reward_bit=y
        )
        self.assertTrue(ps["defined"])
        self.assertGreater(abs(ps["plain"]), 0.08)
        self.assertLess(abs(ps["post_stratified"]), 0.06)
        self.assertAlmostEqual(ps["difference"], ps["post_stratified"] - ps["plain"])
        self.assertTrue(ps["hajek_ps"]["defined"])
        self.assertTrue(ps["hajek_ps"]["auxiliary_only"])

    def test_signed_sketch_count_sketch_and_dyadic(self) -> None:
        rng = np.random.default_rng(120206)
        n, d = 600, 10
        x = rng.integers(0, 2, size=(n, d), dtype=np.uint8)
        w = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)

        sfr1 = screen.signed_flag_and_resolve(x, w, g=2, r=1, seed=5)
        sfr2 = screen.signed_flag_and_resolve(x, w, g=2, r=2, seed=5)
        self.assertEqual(sfr1["arithmetic_schedule"], "(r+1)*d")
        self.assertEqual(sfr1["layout"]["d_padded"], 10)
        # Check exact (r+1)*d formula matches reported arithmetic_ops.
        g_cnt = sfr2["layout"]["n_groups"]
        n_cross = g_cnt * (g_cnt - 1) // 2
        n_within = g_cnt
        expected_ops2 = n * ((2 + 1) * d + 2 * n_cross + n_within) + n * 4 * sfr2["flagged_cross_total"]
        self.assertEqual(sfr2["arithmetic_ops"], expected_ops2)

        cs_ind = screen.signed_count_sketch(x, w, g=4, r=5, mode="independent_batches", threshold=0.3, seed=5)
        cs_sh = screen.signed_count_sketch(x, w, g=4, r=5, mode="shared_readout", threshold=0.3, seed=5)
        self.assertTrue(cs_ind["hoeffding_valid"])
        self.assertIsNone(cs_ind["warning"])
        self.assertFalse(cs_sh["hoeffding_valid"])
        self.assertIsNotNone(cs_sh["warning"])
        self.assertEqual(cs_ind["median_cost_ops"], 5 * math.comb(d, 2))
        self.assertEqual(cs_sh["median_cost_ops"], 5 * math.comb(d, 2))

        dya8 = screen.hierarchical_dyadic_refine(8, 0.2442)
        self.assertEqual(dya8["per_path_ops_per_read"], 40)
        self.assertEqual(dya8["direct_resolve_ops_per_read"], 64)
        self.assertTrue(dya8["cheaper_than_direct_ops"])
        self.assertFalse(dya8["recommended_for_j02"])

    def test_minimax_allocation_and_learned_proposer_interface(self) -> None:
        alloc = joint.allocate_minimax_budget(100, {"unary": 16, "pair": 120, "recall": 4})
        self.assertLessEqual(alloc["total_allocated"], 100)
        self.assertEqual(alloc["total_allocated"], 100)
        self.assertTrue(all(v >= 1 for v in alloc["budgets"].values()))
        # Small nonzero budget with 3 classes preserves >=1 per nonempty class.
        alloc_tiny = joint.allocate_minimax_budget(3, {"unary": 16, "pair": 1000, "recall": 1})
        self.assertEqual(alloc_tiny["budgets"], {"unary": 1, "pair": 1, "recall": 1})

        # Forbidden truth metadata must fail closed.
        for bad_key in ("true_mask", "change_point", "unread_outcome", "oracle_score"):
            with self.assertRaises(ContractError):
                joint.check_proposer_data_boundary({bad_key: 1})

        # Weighted Bonferroni: exact optimal threshold reproduces D3 d=64 (M=2080, L=4, w=0.5).
        wc = joint.weighted_bonferroni_sample_size(0.175, 2080, 4, 0.5, criterion="worst_case")
        self.assertEqual((wc["uniform_first"], wc["uniform_stable"]), (1116, 1136))
        self.assertEqual((wc["learned_first"], wc["learned_stable"]), (1175, 1195))
        self.assertFalse(wc["beats_uniform_first"])
        self.assertGreaterEqual(wc["learned_first"], wc["uniform_first"])
        by = joint.weighted_bonferroni_sample_size(0.175, 2080, 4, 0.5, rho=0.95, criterion="bayes")
        self.assertEqual((by["learned_first"], by["learned_stable"]), (691, 700))
        self.assertTrue(by["beats_uniform_first"])
        self.assertGreaterEqual(by["learned_stable"], by["learned_first"])

        rng = np.random.default_rng(120207)
        x = rng.integers(0, 2, size=(256, 6), dtype=np.uint8)
        w = rng.choice(np.array([-1, 1], dtype=np.int8), size=256)
        cmp_front = screen.compare_proposers_equal_compute(
            x, w, library_masks=((1,), (2,)), omega=0.5, rho=0.95, criterion="bayes", lambda_p=None, arith_train=5000
        )
        self.assertEqual(cmp_front["efficiency_verdict"], "frontier_only_no_lambda_p")
        cmp_lp = screen.compare_proposers_equal_compute(
            x, w, library_masks=((1,), (2,)), omega=0.5, rho=0.95, criterion="bayes", lambda_p=100.0, arith_train=5000
        )
        self.assertIn(cmp_lp["efficiency_verdict"], ("learned_lower_total_cost", "statistical_retained"))
        self.assertEqual(cmp_lp["stat_reinvested_reads"], (5000 + cmp_lp["m_full"]) // 100)
        with self.assertRaises(ContractError):
            screen.compare_proposers_equal_compute(x, w, metadata={"true_sign": -1})

    def test_j02_evidence_artifacts_and_disjoint_seeds(self) -> None:
        ev_dir = ROOT / "production" / "evidence" / "J02"
        csv_path = ev_dir / "support.csv"
        json_path = ev_dir / "scaling.json"
        self.assertTrue(csv_path.is_file())
        self.assertTrue(json_path.is_file())
        raw_csv = csv_path.read_bytes()
        self.assertNotIn(b"\r", raw_csv)
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        enum_rows = [r for r in rows if r["section"] == "exact_enum_sign_gain"]
        self.assertGreaterEqual(len(enum_rows), 7)
        self.assertTrue(all(r["exact_match"] == "1" and r["sign_match"] == "1" for r in enum_rows))
        xor_rows = [r for r in rows if r["section"] == "xor_random_bundle"]
        self.assertEqual(len(xor_rows), 1)
        self.assertGreater(int(xor_rows[0]["stat_hist"]), int(xor_rows[0]["stat_direct"]))
        nui_rows = [r for r in rows if r["section"] == "nuisance_i2_ps"]
        self.assertTrue(all(r["exact_match"] == "1" for r in nui_rows))
        cmp_rows = [r for r in rows if r["section"] == "rank_sum_vs_energy"]
        self.assertEqual(len(cmp_rows), 1)

        scaling = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual([r["d"] for r in scaling["order2_grid"]], [6, 16, 32, 64, 128])
        for row in scaling["order2_grid"]:
            self.assertTrue(row["within_256_mib_cap"])
            self.assertLess(row["tracemalloc_peak_bytes"], 256 * 1024 * 1024)
        self.assertEqual(scaling["order3_d64"]["estimated_hist_bytes"], 1302016)
        self.assertEqual(scaling["order3_d64"]["count_triples"], 41664)
        self.assertTrue(scaling["fail_closed_refusals"]["d65_order3"]["refused"])
        self.assertTrue(scaling["fail_closed_refusals"]["d128_order3"]["refused"])
        self.assertTrue(scaling["fail_closed_refusals"]["ram_over_256mib"]["refused"])
        self.assertTrue(scaling["seed_registry_check"]["ok"])
        self.assertEqual(scaling["seed_registry_check"]["n_distinct_pools"], 12)

        # Re-verify J02 seed registry against J01 protocol.json.
        j01 = json.loads((ROOT / "production" / "evidence" / "J01" / "protocol.json").read_text())
        excl_roots = set()
        excl_pools = set()
        for rng_item in j01["seed_registry"]["excluded_ranges"]:
            if "values" in rng_item:
                excl_roots.update(int(v) for v in rng_item["values"])
            else:
                excl_roots.update(range(int(rng_item["start"]), int(rng_item["end"]) + 1))
        for entry in j01["seed_registry"]["entries"]:
            excl_roots.add(int(entry["entropy"][0]))
            excl_pools.add(gen._pool_key(entry["entropy"], entry.get("spawn_key", [])))
        ver = gen.verify_seed_registration(
            scaling["seed_registry"],
            excluded_roots=excl_roots,
            excluded_pools=excl_pools,
            repo_root=ROOT,
        )
        self.assertTrue(ver["ok"], ver["failures"])


if __name__ == "__main__":
    unittest.main()
