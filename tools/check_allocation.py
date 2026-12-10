#!/usr/bin/env python3
"""Check original synthetic allocations using exact moments and a bisection oracle."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess


def check(record):
    assert record["schema"] == 1
    counts = record["counts"]
    assert counts == [[8, 2], [1, 9], [0, 0]]
    for i, (success, failure) in enumerate(counts):
        a, b = success + 1, failure + 1
        assert (record["alpha"][i], record["beta"][i]) == (a, b)
        assert abs(record["posterior_means"][i] - float(Fraction(a, a + b))) < 1e-12
    weights, shares, floor = record["sampled_weights"], record["shares"], record["floor"]
    assert len(weights) == len(shares) == 3
    assert all(math.isfinite(x) and 0 <= x <= 1 for x in weights + shares)
    assert abs(sum(shares) - 1) < 1e-12
    assert min(shares) >= floor - 1e-12
    # Independent numerical root: sum(max(floor, scale * weight)) == 1.
    # This does not reproduce the implementation's pin-and-redistribute loop.
    lo, hi = 0.0, 1.0
    while sum(max(floor, hi * w) for w in weights) < 1:
        hi *= 2
    for _ in range(100):
        scale = (lo + hi) / 2
        if sum(max(floor, scale * w) for w in weights) > 1:
            hi = scale
        else:
            lo = scale
    expected = [max(floor, (lo + hi) / 2 * w) for w in weights]
    assert max(abs(a - b) for a, b in zip(shares, expected)) < 1e-12

    probe = record["distribution_probe"]
    a, b, n = probe["alpha"], probe["beta"], probe["draws"]
    assert (a, b, n) == (3, 2, 5000)
    mean = Fraction(a, a + b)
    second = Fraction(a * (a + 1), (a + b) * (a + b + 1))
    # At 1/2 the integer-Beta CDF is an exact binomial tail.
    degree = a + b - 1
    cdf = Fraction(sum(math.comb(degree, k) for k in range(a, degree + 1)), 2 ** degree)
    assert mean == Fraction(3, 5) and second == Fraction(2, 5) and cdf == Fraction(5, 16)
    for field, reference in [("mean", mean), ("second_moment", second), ("cdf_half", cdf)]:
        assert abs(probe[field] - float(reference)) < 0.03, field
    fallback = record["mean_fallback"]
    assert (fallback["alpha"], fallback["beta"]) == (1025, 2)
    assert fallback["sample"] == float(Fraction(1025, 1027))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("zig-out/bin/bandit-task"))
    args = parser.parse_args()
    binary = args.bin.resolve()
    tested = 0
    for seed in [0, 1, 7, 42, 2026]:
        for floor in [0.0, 0.2, 1 / 3]:
            command = [str(binary), str(seed), repr(floor)]
            first = subprocess.run(command, capture_output=True, check=True, timeout=15).stdout
            assert first == subprocess.run(command, capture_output=True, check=True, timeout=15).stdout
            record = json.loads(first)
            assert record["seed"] == seed and record["floor"] == floor
            check(record)
            tested += 1
    invalid = [["bad"], ["-1"], ["42", "-0.1"], ["42", "0.34"],
               ["42", "nan"], ["42", "inf"], ["42", "0.2", "extra"]]
    for case in invalid:
        result = subprocess.run([str(binary), *case], capture_output=True, timeout=15)
        assert result.returncode != 0 and not result.stdout, case
    alloc_bin = binary.parent / "bandit-alloc"
    alloc_cases = 0
    if alloc_bin.exists():
        # Same allocator on caller counts: the fixture must reproduce bandit-task byte-for-byte shares,
        # and arbitrary counts must satisfy the same exact-posterior and bisection checks.
        import random
        for seed in [0, 7, 42]:
            for floor in [0.0, 0.2]:
                task = json.loads(subprocess.run([str(binary), str(seed), repr(floor)], capture_output=True, check=True, timeout=15).stdout)
                mine = json.loads(subprocess.run([str(alloc_bin), str(seed), repr(floor), "8", "2", "1", "9", "0", "0"],
                                                 capture_output=True, check=True, timeout=15).stdout)
                assert mine["shares"] == task["shares"] and mine["alpha"] == task["alpha"], (seed, floor)
                alloc_cases += 1
        rng = random.Random(2026)
        for _ in range(20):
            n = rng.randint(1, 8)
            counts = [[rng.randint(0, 200), rng.randint(0, 200)] for _ in range(n)]
            floor = rng.choice([0.0, 0.05, 1 / (2 * n)])
            seed = rng.randint(0, 10**6)
            cmd = [str(alloc_bin), str(seed), repr(floor), *[str(x) for c in counts for x in c]]
            out = subprocess.run(cmd, capture_output=True, check=True, timeout=15).stdout
            assert out == subprocess.run(cmd, capture_output=True, check=True, timeout=15).stdout
            r = json.loads(out)
            for i, (s, f) in enumerate(counts):
                assert (r["alpha"][i], r["beta"][i]) == (s + 1, f + 1)
                assert abs(r["posterior_means"][i] - float(Fraction(s + 1, s + f + 2))) < 1e-12
            assert abs(sum(r["shares"]) - 1) < 1e-12 and min(r["shares"]) >= floor - 1e-12
            alloc_cases += 1
        for case in [["42", "0.2"], ["42", "0.2", "1"], ["42", "0.2", "1", "x"], ["42", "0.9", "1", "1", "1", "1"]]:
            result = subprocess.run([str(alloc_bin), *case], capture_output=True, timeout=15)
            assert result.returncode != 0 and not result.stdout, case
            alloc_cases += 1
    print(f"ALLOCATION_TASK_OK alloc_cases={alloc_cases} cases={tested} refusals={len(invalid)} posterior=exact floor=bisection repeat=identical distribution=bounded-sanity")


if __name__ == "__main__":
    main()
