#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistical metrics evaluation script.

Features:
1. Read two statistical JSON files (containing field_distribution field)
2. Calculate distribution differences (JSD, KL, Chi-square) for specified dimensions
3. If dimensions not specified, use intersection of dimensions from both files
4. Output JSON results and terminal summary
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon


def normalize_topic_prefix(text: str, length: int = 10) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", str(text))
    s = s.strip("_")
    return (s or "default")[:length]


def extract_topic_prefix(file_path: str, fallback: Optional[str] = None) -> str:

    path = Path(file_path)
    
    parts = path.parts
    for i, part in enumerate(parts):
        if part == "results" and i + 1 < len(parts):
            prefix = parts[i + 1]
            if len(prefix) <= 15 and not prefix.startswith('.'):
                return prefix
    
    for i, part in enumerate(parts):
        if part in ("baseline_results", "eval_results") and i + 1 < len(parts):
            prefix = parts[i + 1]
            if len(prefix) <= 15 and not prefix.startswith('.'):
                return prefix
    
    stem = path.stem
    match = re.match(r'^([^_\-]+)[_\-]', stem)
    if match:
        prefix = match.group(1)
        prefix = normalize_topic_prefix(prefix, 10)
        if prefix:
            return prefix
    
    if fallback:
        return normalize_topic_prefix(fallback, 10)
    
    return "default"


class StatisticsEvaluator:

    AGE_BINS = [
        ("16-24", lambda x: 16 <= x <= 24),
        ("25-34", lambda x: 25 <= x <= 34),
        ("35-44", lambda x: 35 <= x <= 44),
        ("45-54", lambda x: 45 <= x <= 54),
        ("55+", lambda x: x >= 55),
    ]
    
    INCOME_BINS = [
        ("1.0-3.0", lambda x: 1.0 <= x <= 3.0),
        ("4.0-7.0", lambda x: 4.0 <= x <= 7.0),
        ("8.0-10.0", lambda x: 8.0 <= x <= 10.0),
    ]

    @staticmethod
    def load_stats(file_path: Path) -> Dict[str, Any]:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict in {file_path}")
        
        if "statistics" in data and "field_distributions" in data["statistics"]:
            field_distributions = data["statistics"]["field_distributions"]
            total_users = data.get("analysis_info", {}).get("total_users", 0)
            return {
                "field_distribution": field_distributions,
                "total_users": total_users,
            }
        
        if "field_distribution" in data:
            return data
        
        if "field_distributions" in data:
            return {
                "field_distribution": data["field_distributions"],
                "total_users": data.get("total_users", 0),
            }
        
        raise ValueError(
            f"Missing 'field_distribution' or 'statistics.field_distributions' field in {file_path}. "
            f"Available top-level keys: {list(data.keys())}"
        )

    @staticmethod
    def get_available_fields(stats_data: Dict[str, Any]) -> List[str]:
        field_dist = stats_data.get("field_distribution", {})
        return list(field_dist.keys())

    @staticmethod
    def get_field_distribution(stats_data: Dict[str, Any], field: str) -> Dict[str, int]:
        field_dist = stats_data.get("field_distribution", {})
        dist = field_dist.get(field, {})
        return {str(k): int(v) for k, v in dist.items()}

    @staticmethod
    def convert_age_to_bins(age_dist: Dict[str, int]) -> Dict[str, int]:
        bin_dist: Dict[str, int] = {bin_name: 0 for bin_name, _ in StatisticsEvaluator.AGE_BINS}
        valid_bin_names = {bin_name for bin_name, _ in StatisticsEvaluator.AGE_BINS}
        
        for age_str, count in age_dist.items():
            if age_str.lower() in ("nan", "none", "", "null"):
                continue
            
            if age_str in valid_bin_names:
                bin_dist[age_str] += count
                continue
            
            try:
                age_val = int(age_str)
            except ValueError:
                if "-" in age_str:
                    try:
                        parts = age_str.split("-")
                        if len(parts) == 2:
                            age_val = int(parts[0])
                        else:
                            continue
                    except (ValueError, IndexError):
                        continue
                elif age_str.endswith("+"):
                    try:
                        age_val = int(age_str[:-1])
                    except ValueError:
                        continue
                else:
                    continue
            
            assigned = False
            for bin_name, condition in StatisticsEvaluator.AGE_BINS:
                if condition(age_val):
                    bin_dist[bin_name] += count
                    assigned = True
                    break
            
            if not assigned and age_val < 16:
                bin_dist["16-24"] += count
        
        return bin_dist

    @staticmethod
    def convert_income_to_bins(income_dist: Dict[str, int]) -> Dict[str, int]:
        bin_dist: Dict[str, int] = {bin_name: 0 for bin_name, _ in StatisticsEvaluator.INCOME_BINS}
        valid_bin_names = {bin_name for bin_name, _ in StatisticsEvaluator.INCOME_BINS}
        
        for income_str, count in income_dist.items():
            if income_str.lower() in ("nan", "none", "", "null"):
                continue
            
            if income_str in valid_bin_names:
                bin_dist[income_str] += count
                continue
            
            try:
                income_val = float(income_str)
            except ValueError:
                if "-" in income_str:
                    try:
                        parts = income_str.split("-")
                        if len(parts) == 2:
                            income_val = float(parts[0])
                        else:
                            continue
                    except (ValueError, IndexError):
                        continue
                else:
                    continue
            
            assigned = False
            for bin_name, condition in StatisticsEvaluator.INCOME_BINS:
                if condition(income_val):
                    bin_dist[bin_name] += count
                    assigned = True
                    break
            
            if not assigned and income_val < 1.0:
                bin_dist["1.0-3.0"] += count
            elif not assigned and income_val > 10.0:
                bin_dist["8.0-10.0"] += count
        
        return bin_dist

    @staticmethod
    def normalize_distribution(dist: Dict[str, int]) -> Dict[str, float]:
        total = sum(dist.values())
        if total == 0:
            return {}
        return {k: v / total for k, v in dist.items()}

    @staticmethod
    def calculate_jsd(dist1: Dict[str, float], dist2: Dict[str, float]) -> float:
        keys = set(dist1) | set(dist2)
        if not keys:
            return 0.0
        p = np.array([dist1.get(k, 0.0) for k in sorted(keys)])
        q = np.array([dist2.get(k, 0.0) for k in sorted(keys)])
        p = p / (p.sum() + 1e-10)
        q = q / (q.sum() + 1e-10)
        return float(jensenshannon(p, q))

    @staticmethod
    def calculate_kl_divergence(dist1: Dict[str, float], dist2: Dict[str, float]) -> float:
        keys = set(dist1) | set(dist2)
        if not keys:
            return 0.0
        total = 0.0
        epsilon = 1e-10
        for k in keys:
            p = dist1.get(k, 0.0)
            q = dist2.get(k, 0.0)

            if p > 0:
                q_safe = q if q > epsilon else epsilon
                total += p * np.log(p / q_safe)
        return float(total)

    @staticmethod
    def calculate_gini_simpson(dist: Dict[str, float]) -> float:
        if not dist:
            return 0.0
        p2_sum = sum(p * p for p in dist.values())
        return float(1.0 - p2_sum)

    @staticmethod
    def calculate_chi_square(dist1: Dict[str, int], dist2: Dict[str, int]) -> Tuple[float, float]:
        keys = set(dist1) | set(dist2)
        if not keys:
            return 0.0, 1.0
        total1 = sum(dist1.values())
        total2 = sum(dist2.values())
        if total1 == 0 or total2 == 0:
            return 0.0, 1.0
        observed: List[float] = []
        expected: List[float] = []
        for k in sorted(keys):
            obs = dist1.get(k, 0)
            exp = dist2.get(k, 0) * total1 / total2
            if exp > 0:
                observed.append(obs)
                expected.append(exp)
        if not expected:
            return 0.0, 1.0
        try:
            chi2, p_val = stats.chisquare(observed, expected)
            return float(chi2), float(p_val)
        except Exception:
            return 0.0, 1.0

    def evaluate(
        self,
        stats_a: Dict[str, Any],
        stats_b: Dict[str, Any],
        name_a: str,
        name_b: str,
        dimensions: Optional[List[str]] = None,
        convert_age_to_bins: bool = True,
        convert_income_to_bins: bool = True,
    ) -> Dict[str, Any]:
        
        fields_a = set(self.get_available_fields(stats_a))
        fields_b = set(self.get_available_fields(stats_b))
        common_fields = fields_a & fields_b
        
        if dimensions:
            eval_fields = [f for f in dimensions if f in common_fields]
            if not eval_fields:
                raise ValueError(
                    f"None of the specified dimensions {dimensions} are available in both files. "
                    f"Common fields: {sorted(common_fields)}"
                )
        else:
            eval_fields = sorted(common_fields)
            if not eval_fields:
                raise ValueError(
                    f"No common fields found between the two files. "
                    f"Fields in file A: {sorted(fields_a)}, Fields in file B: {sorted(fields_b)}"
                )
        
        results: Dict[str, Any] = {
            "dataset_info": {
                name_a: stats_a.get("total_users", 0),
                name_b: stats_b.get("total_users", 0),
            },
            "available_fields": {
                name_a: sorted(fields_a),
                name_b: sorted(fields_b),
                "common": sorted(common_fields),
            },
            "evaluated_fields": eval_fields,
            "field_comparisons": {},
            "overall_metrics": {},
        }

        diversity_errors: List[float] = []

        for field in eval_fields:
            dist_a = self.get_field_distribution(stats_a, field)
            dist_b = self.get_field_distribution(stats_b, field)
            
            if not dist_a or not dist_b:
                continue
            
            if field == "age" and convert_age_to_bins:
                dist_a = self.convert_age_to_bins(dist_a)
                dist_b = self.convert_age_to_bins(dist_b)
                if not dist_a or not dist_b:
                    continue
            
            if field == "income_level" and convert_income_to_bins:
                dist_a = self.convert_income_to_bins(dist_a)
                dist_b = self.convert_income_to_bins(dist_b)
                if not dist_a or not dist_b:
                    continue
            
            norm_a = self.normalize_distribution(dist_a)
            norm_b = self.normalize_distribution(dist_b)
            jsd = self.calculate_jsd(norm_a, norm_b)
            kl = self.calculate_kl_divergence(norm_a, norm_b)
            chi2, p_val = self.calculate_chi_square(dist_a, dist_b)

            gs_a = self.calculate_gini_simpson(norm_a)
            gs_b = self.calculate_gini_simpson(norm_b)
            diversity_error = abs(gs_a - gs_b)
            diversity_errors.append(diversity_error)

            results["field_comparisons"][field] = {
                "jsd": jsd,
                "kl_divergence": kl,
                "chi_square": chi2,
                "chi_square_p_value": p_val,
                "gini_simpson_a": gs_a,
                "gini_simpson_b": gs_b,
                "diversity_error": diversity_error,
                "distribution_a": norm_a,
                "distribution_b": norm_b,
                "unique_values_a": len(dist_a),
                "unique_values_b": len(dist_b),
            }

        jsd_values = [v["jsd"] for v in results["field_comparisons"].values()]
        kl_values = [v["kl_divergence"] for v in results["field_comparisons"].values()]
        
        results["overall_metrics"] = {
            "mean_jsd": float(np.mean(jsd_values)) if jsd_values else 0.0,
            "std_jsd": float(np.std(jsd_values)) if jsd_values else 0.0,
            "mean_kl_divergence": float(np.mean(kl_values)) if kl_values else 0.0,
            "std_kl_divergence": float(np.std(kl_values)) if kl_values else 0.0,
            "mean_diversity_error": float(np.mean(diversity_errors)) if diversity_errors else 0.0,
            "std_diversity_error": float(np.std(diversity_errors)) if diversity_errors else 0.0,
            "max_jsd_field": (
                max(results["field_comparisons"], key=lambda f: results["field_comparisons"][f]["jsd"])
                if jsd_values
                else None
            ),
            "min_jsd_field": (
                min(results["field_comparisons"], key=lambda f: results["field_comparisons"][f]["jsd"])
                if jsd_values
                else None
            ),
        }

        return results


def save_results(data: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two statistics JSON files via statistical metrics"
    )
    parser.add_argument(
        "--stats-a", required=True, help="Path to statistics JSON file A (with field_distribution)"
    )
    parser.add_argument(
        "--stats-b", required=True, help="Path to statistics JSON file B (with field_distribution)"
    )
    parser.add_argument("--name-a", default="DatasetA", help="Human-readable name for dataset A")
    parser.add_argument("--name-b", default="DatasetB", help="Human-readable name for dataset B")
    parser.add_argument(
        "--dimensions",
        nargs="+",
        help="Specific dimensions to evaluate (default: intersection of both files)",
    )
    parser.add_argument(
        "--no-age-bins",
        action="store_true",
        help="Disable automatic age-to-bins conversion (default: enabled)",
    )
    parser.add_argument(
        "--no-income-bins",
        action="store_true",
        help="Disable automatic income-to-bins conversion (default: enabled)",
    )
    parser.add_argument(
        "--output", default=None, help="Path to write JSON results (auto-determined by topic prefix if not specified)"
    )
    parser.add_argument(
        "--topic-prefix", default=None, help="Topic prefix for organizing output (auto-extracted from input paths if not specified)"
    )
    args = parser.parse_args()
    
    if args.topic_prefix:
        topic_prefix = normalize_topic_prefix(args.topic_prefix, 10)
    else:
        prefix_a = extract_topic_prefix(args.stats_a)
        prefix_b = extract_topic_prefix(args.stats_b)
        topic_prefix = prefix_a if prefix_a != "default" else prefix_b
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path(f"eval/eval_results/{topic_prefix}/stats_evaluation.json")

    evaluator = StatisticsEvaluator()
    
    print("📊 Statistical Evaluation")
    print("=" * 60)
    print(f"Loading statistics files...")
    stats_a = evaluator.load_stats(Path(args.stats_a))
    stats_b = evaluator.load_stats(Path(args.stats_b))
    
    total_a = stats_a.get("total_users", 0)
    total_b = stats_b.get("total_users", 0)
    print(f"Stats A: {args.stats_a} ({total_a} users)")
    print(f"Stats B: {args.stats_b} ({total_b} users)")
    
    fields_a = evaluator.get_available_fields(stats_a)
    fields_b = evaluator.get_available_fields(stats_b)
    common_fields = set(fields_a) & set(fields_b)
    print(f"\nAvailable fields:")
    print(f"  {args.name_a}: {sorted(fields_a)}")
    print(f"  {args.name_b}: {sorted(fields_b)}")
    print(f"  Common: {sorted(common_fields)}")
    
    convert_age = not args.no_age_bins
    convert_income = not args.no_income_bins
    if convert_age or convert_income:
        conversions = []
        if convert_age:
            conversions.append("age to bins: 16-24, 25-34, 35-44, 45-54, 55+")
        if convert_income:
            conversions.append("income_level to bins: 1.0-3.0, 4.0-7.0, 8.0-10.0")
        print(f"\nEvaluating ({', '.join(conversions)})...")
    else:
        print(f"\nEvaluating (conversions disabled)...")
    
    results = evaluator.evaluate(
        stats_a, stats_b, args.name_a, args.name_b, 
        dimensions=args.dimensions,
        convert_age_to_bins=convert_age,
        convert_income_to_bins=convert_income
    )
    
    save_results(
        {
            "evaluation_info": {
                "stats_a": args.stats_a,
                "stats_b": args.stats_b,
                "name_a": args.name_a,
                "name_b": args.name_b,
                "dimensions": args.dimensions if args.dimensions else "auto (intersection)",
                "age_converted_to_bins": convert_age,
                "income_converted_to_bins": convert_income,
                "topic_prefix": topic_prefix,
            },
            "statistics": results,
        },
        output_path,
    )

    metrics = results["overall_metrics"]
    print("\nSummary:")
    print(f"  Evaluated fields: {', '.join(results['evaluated_fields'])}")
    print(f"  Mean JSD: {metrics['mean_jsd']:.4f}")
    print(f"  Mean KL Divergence: {metrics['mean_kl_divergence']:.4f}")
    print(f"  Fields compared: {len(results['field_comparisons'])}")
    if metrics["max_jsd_field"]:
        print(f"  Max JSD field: {metrics['max_jsd_field']} ({results['field_comparisons'][metrics['max_jsd_field']]['jsd']:.4f})")
    if metrics["min_jsd_field"]:
        print(f"  Min JSD field: {metrics['min_jsd_field']} ({results['field_comparisons'][metrics['min_jsd_field']]['jsd']:.4f})")
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
