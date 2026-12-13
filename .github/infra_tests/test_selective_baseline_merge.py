#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Test selective baseline merging functionality."""

import json
import sys
import tempfile
from pathlib import Path

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from check_benchmark_regression import RegressionChecker
from merge_baseline_selective import merge_baselines


def create_benchmark_result(benchmark_name, benchmark_file, values):
    """Create a benchmark result JSON structure."""
    return {
        "benchmark_file": benchmark_file,
        "status": "PASSED",
        "benchmarks": [
            {
                "name": benchmark_name,
                "unit": "GBps",
                "configs": [
                    {"N": "1024", "CuTile": values[0]},
                    {"N": "2048", "CuTile": values[1]},
                    {"N": "4096", "CuTile": values[2]},
                ],
            }
        ],
    }


def create_combined_results(output_dir, benchmark_data):
    """Create combined benchmark results with multiple benchmark files."""
    results = {"timestamp": "2025-01-01T00:00:00Z", "benchmarks": []}

    for bench_file, (bench_name, values) in benchmark_data.items():
        bench_result = create_benchmark_result(bench_name, bench_file, values)
        results["benchmarks"].append(bench_result)

        # Also save individual file
        individual_file = Path(output_dir) / bench_file
        with open(individual_file, "w") as f:
            json.dump(bench_result, f)

    # Save combined file
    combined_file = Path(output_dir) / "all_benchmarks.json"
    with open(combined_file, "w") as f:
        json.dump(results, f)

    return combined_file


def test_tracks_per_benchmark_regressions():
    """Test that regression checker tracks which benchmark files have regressions."""
    with (
        tempfile.TemporaryDirectory() as tmpdir_current,
        tempfile.TemporaryDirectory() as tmpdir_baseline,
    ):
        # Create baseline with 3 benchmarks
        baseline_data = {
            "bench_matmul_results.json": ("matmul-benchmark", [100.0, 200.0, 300.0]),
            "bench_rmsnorm_results.json": ("rmsnorm-benchmark", [50.0, 100.0, 150.0]),
            "bench_softmax_results.json": ("softmax-benchmark", [80.0, 160.0, 240.0]),
        }
        create_combined_results(tmpdir_baseline, baseline_data)

        # Current: matmul improved, rmsnorm neutral, softmax regressed
        current_data = {
            "bench_matmul_results.json": ("matmul-benchmark", [120.0, 240.0, 360.0]),  # +20%
            "bench_rmsnorm_results.json": ("rmsnorm-benchmark", [52.0, 102.0, 153.0]),  # +3%
            "bench_softmax_results.json": ("softmax-benchmark", [70.0, 140.0, 210.0]),  # -12%
        }
        create_combined_results(tmpdir_current, current_data)

        # Run regression check
        checker = RegressionChecker(threshold_pct=5.0, improvement_threshold_pct=5.0)
        baseline = checker.load_results(Path(tmpdir_baseline))
        current = checker.load_results(Path(tmpdir_current))
        result = checker.compare_all(current, baseline)

        # Should detect regression
        assert not result["no_regressions"]
        assert len(checker.regressions) > 0

        # Should track which files have regressions
        assert "bench_softmax_results.json" in checker.benchmark_files_with_regressions
        assert "bench_matmul_results.json" not in checker.benchmark_files_with_regressions
        assert "bench_rmsnorm_results.json" not in checker.benchmark_files_with_regressions

        print("✅ Per-benchmark regression tracking works")


def test_same_benchmark_name_in_different_files():
    baseline = {
        "benchmarks": [
            create_benchmark_result("softmax", "bench_softmax.py", [100.0, 200.0, 300.0]),
            create_benchmark_result("softmax", "experimental/bench_softmax.py", [50.0, 100.0, 150.0]),
        ]
    }
    current = {
        "benchmarks": [
            create_benchmark_result("softmax", "bench_softmax.py", [80.0, 160.0, 240.0]),
            create_benchmark_result("softmax", "experimental/bench_softmax.py", [60.0, 120.0, 180.0]),
        ]
    }

    checker = RegressionChecker()
    result = checker.compare_all(current, baseline)

    assert not result["no_regressions"]
    assert result["has_improvements"]
    assert len(checker.regressions) == len(checker.improvements) == 3
    assert checker.benchmark_files_with_regressions == {"bench_softmax.py"}


def test_report_includes_file_lists():
    """Test that regression report includes lists of files for selective updates."""
    with (
        tempfile.TemporaryDirectory() as tmpdir_current,
        tempfile.TemporaryDirectory() as tmpdir_baseline,
        tempfile.TemporaryDirectory() as tmpdir_output,
    ):
        # Create scenario: 2 benchmarks, 1 regressed, 1 improved
        baseline_data = {
            "bench_good_results.json": ("good-benchmark", [100.0, 200.0, 300.0]),
            "bench_bad_results.json": ("bad-benchmark", [100.0, 200.0, 300.0]),
        }
        create_combined_results(tmpdir_baseline, baseline_data)

        current_data = {
            "bench_good_results.json": ("good-benchmark", [120.0, 240.0, 360.0]),  # +20%
            "bench_bad_results.json": ("bad-benchmark", [85.0, 170.0, 255.0]),  # -15%
        }
        create_combined_results(tmpdir_current, current_data)

        # Run regression check and save report
        checker = RegressionChecker(threshold_pct=5.0, improvement_threshold_pct=5.0)
        baseline = checker.load_results(Path(tmpdir_baseline))
        current = checker.load_results(Path(tmpdir_current))
        checker.compare_all(current, baseline)

        output_file = Path(tmpdir_output) / "report.json"
        checker.save_report(output_file)

        # Load and verify report
        with open(output_file) as f:
            report = json.load(f)

        assert "benchmark_files" in report
        assert report["summary"]["total_benchmark_files"] == 2
        assert report["summary"]["files_with_regressions"] == 1
        assert report["summary"]["files_safe_to_update"] == 1
        assert report["summary"]["can_do_partial_update"] == True

        assert "bench_bad_results.json" in report["benchmark_files"]["files_with_regressions"]
        assert "bench_good_results.json" in report["benchmark_files"]["files_safe_to_update"]

        print("✅ Report includes file lists for selective updates")


def test_all_benchmarks_improve():
    """Test that when all benchmarks improve, all files are safe to update."""
    with (
        tempfile.TemporaryDirectory() as tmpdir_current,
        tempfile.TemporaryDirectory() as tmpdir_baseline,
        tempfile.TemporaryDirectory() as tmpdir_output,
    ):
        baseline_data = {
            "bench_a_results.json": ("bench-a", [100.0, 200.0, 300.0]),
            "bench_b_results.json": ("bench-b", [50.0, 100.0, 150.0]),
        }
        create_combined_results(tmpdir_baseline, baseline_data)

        # All improve by 10%
        current_data = {
            "bench_a_results.json": ("bench-a", [110.0, 220.0, 330.0]),
            "bench_b_results.json": ("bench-b", [55.0, 110.0, 165.0]),
        }
        create_combined_results(tmpdir_current, current_data)

        checker = RegressionChecker(threshold_pct=5.0, improvement_threshold_pct=5.0)
        baseline = checker.load_results(Path(tmpdir_baseline))
        current = checker.load_results(Path(tmpdir_current))
        result = checker.compare_all(current, baseline)

        output_file = Path(tmpdir_output) / "report.json"
        checker.save_report(output_file)

        with open(output_file) as f:
            report = json.load(f)

        assert result["no_regressions"]
        assert result["has_improvements"]
        assert report["summary"]["files_with_regressions"] == 0
        assert report["summary"]["files_safe_to_update"] == 2
        assert report["summary"]["can_do_partial_update"] == False  # No regressions, so not a "partial" update
        assert report["summary"]["should_update_baseline"] == True

        print("✅ All benchmarks improve → all files safe to update")


def test_all_benchmarks_regress():
    """Test that when all benchmarks regress, no files are safe to update."""
    with (
        tempfile.TemporaryDirectory() as tmpdir_current,
        tempfile.TemporaryDirectory() as tmpdir_baseline,
        tempfile.TemporaryDirectory() as tmpdir_output,
    ):
        baseline_data = {
            "bench_a_results.json": ("bench-a", [100.0, 200.0, 300.0]),
            "bench_b_results.json": ("bench-b", [50.0, 100.0, 150.0]),
        }
        create_combined_results(tmpdir_baseline, baseline_data)

        # All regress by 10%
        current_data = {
            "bench_a_results.json": ("bench-a", [90.0, 180.0, 270.0]),
            "bench_b_results.json": ("bench-b", [45.0, 90.0, 135.0]),
        }
        create_combined_results(tmpdir_current, current_data)

        checker = RegressionChecker(threshold_pct=5.0, improvement_threshold_pct=5.0)
        baseline = checker.load_results(Path(tmpdir_baseline))
        current = checker.load_results(Path(tmpdir_current))
        result = checker.compare_all(current, baseline)

        output_file = Path(tmpdir_output) / "report.json"
        checker.save_report(output_file)

        with open(output_file) as f:
            report = json.load(f)

        assert not result["no_regressions"]
        assert report["summary"]["files_with_regressions"] == 2
        assert report["summary"]["files_safe_to_update"] == 0
        assert report["summary"]["should_update_baseline"] == False

        print("✅ All benchmarks regress → no files safe to update")


def write_run_all_json_results(output_dir, benchmark_data):
    """Write results the way tests/benchmark/run_all_json.py does.

    "benchmark_file" is the script path relative to tests/benchmark, and each
    result is saved as that path with "/" replaced by "_" and ".py" by "_results.json".
    """
    results = {"timestamp": "2025-01-01T00:00:00Z", "benchmarks": []}

    for bench_file, (bench_name, values) in benchmark_data.items():
        bench_result = create_benchmark_result(bench_name, bench_file, values)
        results["benchmarks"].append(bench_result)

        result_name = bench_file.replace("/", "_").replace(".py", "") + "_results.json"
        with open(Path(output_dir) / result_name, "w") as f:
            json.dump(bench_result, f)

    with open(Path(output_dir) / "all_benchmarks.json", "w") as f:
        json.dump(results, f)


def test_merge_keeps_old_baseline_only_for_regressed_files():
    """Test that the merged baseline takes each run_all_json.py result file from the right run."""
    with (
        tempfile.TemporaryDirectory() as tmpdir_current,
        tempfile.TemporaryDirectory() as tmpdir_baseline,
        tempfile.TemporaryDirectory() as tmpdir_output,
    ):
        baseline_dir = Path(tmpdir_baseline)
        current_dir = Path(tmpdir_current)
        merged_dir = Path(tmpdir_output) / "merged"

        write_run_all_json_results(
            baseline_dir,
            {
                "bench_softmax.py": ("softmax-benchmark", [80.0, 160.0, 240.0]),
                "experimental/bench_mhc.py": ("mhc-benchmark", [100.0, 200.0, 300.0]),
            },
        )
        # Current: softmax regressed, mhc improved
        write_run_all_json_results(
            current_dir,
            {
                "bench_softmax.py": ("softmax-benchmark", [70.0, 140.0, 210.0]),  # -12%
                "experimental/bench_mhc.py": ("mhc-benchmark", [120.0, 240.0, 360.0]),  # +20%
            },
        )

        checker = RegressionChecker(threshold_pct=5.0, improvement_threshold_pct=5.0)
        checker.compare_all(checker.load_results(current_dir), checker.load_results(baseline_dir))
        report_file = Path(tmpdir_output) / "report.json"
        checker.save_report(report_file)

        merge_baselines(baseline_dir, current_dir, report_file, merged_dir)

        def load(path):
            with open(path) as f:
                return json.load(f)

        # The regressed benchmark keeps its old baseline, the improved one takes the new results
        softmax_file = "bench_softmax_results.json"
        mhc_file = "experimental_bench_mhc_results.json"
        assert load(merged_dir / softmax_file) == load(baseline_dir / softmax_file)
        assert load(merged_dir / mhc_file) == load(current_dir / mhc_file)

        # The combined file is rebuilt from the merged files, so the next run can compare against it
        combined = load(merged_dir / "all_benchmarks.json")
        assert combined["benchmarks"] == [load(merged_dir / softmax_file), load(merged_dir / mhc_file)]

        print("✅ Merged baseline keeps the old results only for regressed benchmark files")


if __name__ == "__main__":
    test_tracks_per_benchmark_regressions()
    test_same_benchmark_name_in_different_files()
    test_report_includes_file_lists()
    test_all_benchmarks_improve()
    test_all_benchmarks_regress()
    test_merge_keeps_old_baseline_only_for_regressed_files()
    print()
    print("=" * 70)
    print("✅ All selective baseline merge tests passed!")
    print("=" * 70)
