"""
Blueprint matching and user generation script.

Main workflow:
1. Read blueprint (attribute + probability)
2. Read existing user data
3. Allocate target counts based on probability, match existing users first
4. Generate users for deficit portions
5. Output matched, generated, merged and statistics JSON files
"""

from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Union


JsonObj = Dict[str, Any]
PathPair = Tuple[str, str]
PathKey = Tuple[PathPair, ...]  # tuple of (attribute, value) pairs as dict key


def _traverse_node(node: JsonObj, path: List[PathPair], prob: float, out: Dict[PathKey, float]) -> None:
    """Depth-first traversal over a node with shape:
    {
      "attribute": str,
      "distribution": [ {"value": str, "probability": float, "children"?: node}, ... ]
    }

    Appends value to path and multiplies probability along the way. Records a leaf when an item has no children.
    """
    dist = node.get("distribution", [])
    attribute = node.get("attribute")
    if attribute is None:
        # Skip nodes without attribute label (ill-formed)
        return
    for item in dist:
        value = item.get("value")
        p = item.get("probability")
        if value is None or p is None:
            # Skip ill-formed entries
            continue
        path.append((str(attribute), str(value)))
        new_prob = prob * float(p)
        children = item.get("children")
        if children and isinstance(children, dict) and children.get("distribution"):
            _traverse_node(children, path, new_prob, out)
        else:
            # Leaf reached
            out[tuple(path)] = new_prob
        path.pop()


def forest_to_path_prob_dict(data: Union[List[JsonObj], JsonObj]) -> Dict[PathKey, float]:
    """Convert a forest/tree JSON into a dict mapping (path_tuple) -> product_of_probabilities.

    - Keys are tuples of values along the path from root to leaf. Tuples are hashable, unlike lists.
    - Supports either a single tree object or a list of trees (forest).
    """
    out: Dict[PathKey, float] = {}
    if isinstance(data, list):
        for root in data:
            if isinstance(root, dict) and root.get("distribution"):
                _traverse_node(root, [], 1.0, out)
    elif isinstance(data, dict):
        if data.get("distribution"):
            _traverse_node(data, [], 1.0, out)
    return out


def to_serializable_list(mapping: Dict[PathKey, float]) -> List[JsonObj]:
    """Convert mapping to a JSON-serializable list of records:
    [{"attribute": {attr: val, ...}, "probability": float}, ...]
    """
    records: List[JsonObj] = []
    for k, v in mapping.items():
        attr_dict: Dict[str, str] = {}
        for attr, val in k:
            if ' ' in attr:
                attr = attr.replace(' ', '_')
            attr_dict[attr.lower()] = val
        records.append({"attribute": attr_dict, "probability": v})
    return records


def tree2dict(input_path: Path) -> Tuple[List[JsonObj], dict]:
    if not input_path.exists():
        raise SystemExit(f"[ERROR] Input file not found: {input_path}")
    try:
        with input_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        file_size = input_path.stat().st_size if input_path.exists() else 0
        raise SystemExit(
            f"[ERROR] Failed to parse JSON from {input_path}:\n"
            f"  Error: {e}\n"
            f"  File size: {file_size / (1024*1024):.2f} MB\n"
            f"  The blueprint file may be corrupted or incomplete. "
            f"Please regenerate it by running the blueprint generation step again."
        )
    except Exception as e:
        raise SystemExit(f"[ERROR] Failed to read JSON from {input_path}: {e}")

    mapping = forest_to_path_prob_dict(data)
    result = to_serializable_list(mapping)
    summary = data.get("summary", {})

    return result, summary


def entry_attr_map(entry: Dict[str, Any]) -> Dict[str, str]:
    """Parse attribute field from a blueprint entry into {field: value} mapping."""
    if isinstance(entry.get('attribute'), dict):
        return {str(k): str(v) for k,v in entry['attribute'].items()}
    return {}


def parse_range(label: str) -> Optional[Tuple[float,float]]:
    """Parse range expression.

    Supported formats:
      'A-B' -> (A, B)
      'A+'  -> (A, +inf)
      single value -> (v, v)
    Returns None on parse failure.
    """
    if not isinstance(label, str):
        return None
    t = label.strip()
    if not t:
        return None
    if t.endswith('+'):
        try:
            lo = float(t[:-1])
            return (lo, float('inf'))
        except Exception:
            return None
    if '-' in t:
        a,b = t.split('-',1)
        try:
            return (float(a), float(b))
        except Exception:
            return None
    try:
        v = float(t)
        return (v,v)
    except Exception:
        return None


def value_matches(user_val: Any, target: str) -> bool:
    """Check if user field value matches blueprint target, supports numeric ranges and exact strings."""
    if user_val is None:
        return False
    rng = parse_range(target)
    if rng is not None:
        try:
            fv = float(str(user_val).strip())
        except Exception:
            return False
        lo, hi = rng
        return lo <= fv <= hi
    return str(user_val).strip() == target.strip()


def user_matches(user: Dict[str,Any], attr_map: Dict[str,str]) -> bool:
    """Check if a single user matches blueprint attribute constraints (supports exact values and ranges)."""
    for k, v in attr_map.items():
        user_val = user.get(k)
        if not value_matches(user_val, v):
            return False
    return True


def first_user(users: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for u in users:
        if isinstance(u, dict):
            return u
    return None


def rebuild_user_from_template(template_user: Dict[str, Any], candidates: Dict[str, Any], users: Dict[str, Any], amap: Dict[str, str], new_id: str) -> Dict[str,Any]:
    """Build user from template and blueprint constraints.

    Rules:
    - First specified dimension: randomly select from existing users matching that dimension as base
    - Other specified dimensions: generate values according to blueprint constraints
    """
    def copy_structure(src):
        if isinstance(src, dict):
            return {k: copy_structure(v) for k,v in src.items()}
        if isinstance(src, list):
            return []
        if isinstance(src, (int,float)):
            return 0
        return '' if isinstance(src, str) else ''

    def gen_by_constraint(constraint: str) -> str:
        rng = parse_range(constraint)
        if rng is not None:
            lo, hi = rng
            if math.isinf(hi):
                hi = 103
            try:
                if ".0" in constraint:
                    val = float(random.randint(int(lo), int(hi)))
                else:
                    val = int(random.randint(int(lo), int(hi)))
            except Exception:
                if ".0" in constraint:
                    val = float(lo)
                else:
                    val = int(lo)
            return str(val)
        return str(constraint)

    for first_dim, first_val in amap.items():
        first_name = first_dim + ':' + first_val
        if candidates.get(first_name, None) is None:
            candidates[first_name] = [u for u in users if user_matches(u, {first_dim: first_val})]
        chosen = random.choice(candidates[first_name])

        user = copy_structure(template_user)
        user['id'] = new_id
        try:
            for k in chosen.keys():
                if k == 'id':
                    continue
                if k in amap and k != first_dim:
                    user[k] = gen_by_constraint(amap[k])
                else:
                    user[k] = chosen[k]
        except Exception:
            pass
        return user


def match_and_generate(
    blueprint_path: Path,
    wvs_path: Path,
    matched_out: Path,
    generated_out: Path,
    final_out: Path,
    stats_out: Path,
    final_field_stats_out: Path,
    total_target: int,
):
    """Main workflow: read data -> allocate targets -> match existing -> fill gaps -> output results and statistics."""
    blueprint, summary = tree2dict(blueprint_path)
    raw_probs = [float(e.get('probability', 0.0)) for e in blueprint]

    with wvs_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    users = data.get('users', [])

    floats: List[float] = []
    bases: List[int] = []
    fracs: List[Tuple[int,float]] = []
    for i, p in enumerate(raw_probs):
        try:
            fp =float(p) * total_target
        except Exception:
            fp = 0.0
        floats.append(fp)
        b = int(math.floor(fp))
        bases.append(b)
        fracs.append((i, fp - b))
    current_sum = sum(bases)
    diff = total_target - current_sum
    if diff > 0:
        fracs.sort(key=lambda t: t[1], reverse=True)
        for j in range(min(diff, len(fracs))):
            idx = fracs[j][0]
            bases[idx] += 1
    elif diff < 0:
        fracs.sort(key=lambda t: t[1])
        need = -diff
        ptr = 0
        while need > 0 and ptr < len(fracs):
            idx = fracs[ptr][0]
            if bases[idx] > 0:
                bases[idx] -= 1
                need -= 1
            else:
                ptr += 1
    targets = bases
    final_sum = sum(targets)
    if final_sum != total_target:
        print(f"[WARN] After adjustment sum(targets)={final_sum} != total_target={total_target}")

    matched_index: Dict[str, Dict[str,Any]] = {}
    stats: List[Dict[str,Any]] = []
    gen_candidates: Dict[str, Any] = {}
    generated: List[Dict[str,Any]] = []

    t_match_start = time.perf_counter()
    match_candidates_cache: Dict[Tuple[Tuple[str, str], ...], List[Dict[str, Any]]] = {}
    
    for idx, (entry, want) in enumerate(zip(blueprint, targets)):
        amap = entry_attr_map(entry)
        
        path_items = list(amap.items())
        
        current_candidates = users
        start_index = 0
        
        for i in range(len(path_items), 0, -1):
            key = tuple(path_items[:i])
            if key in match_candidates_cache:
                current_candidates = match_candidates_cache[key]
                start_index = i
                break
        
        for i in range(start_index, len(path_items)):
            attr, val = path_items[i]
            current_candidates = [
                u for u in current_candidates 
                if value_matches(u.get(attr), val)
            ]
            if i < len(path_items) - 1:
                new_key = tuple(path_items[:i+1])
                match_candidates_cache[new_key] = current_candidates

        candidates = current_candidates

        taken = []
        for mu in candidates:
            if len(taken) >= want:
                break
            mid = str(mu.get('id',''))
            if mid and mid not in matched_index:
                matched_index[mid] = mu
                taken.append(mu)
        matched_count = len(taken)
        deficit = max(0, want - matched_count)
        stats.append({
            'attribute': amap,
            'probability_raw': raw_probs[idx],
            'target_count': want,
            'matched_count': matched_count,
            'generated_count': 0,
            'deficit': deficit,
        })
    t_match_end = time.perf_counter()
    matching_seconds = t_match_end - t_match_start

    template_user = first_user(users)
    t_gen_start = time.perf_counter()
    if template_user:
        max_id = -1
        existing_ids = set()
        for u in users:
            uid = str(u.get('id',''))
            existing_ids.add(uid)
            if uid.isdigit():
                iv = int(uid)
                if iv > max_id: max_id = iv
        for mid in matched_index.keys():
            existing_ids.add(mid)
        next_id = max_id + 1

        for st, entry in zip(stats, blueprint):
            deficit = st['deficit']
            if deficit <= 0:
                continue
            amap = entry_attr_map(entry)
            gen_ok_total = 0
            for _ in range(deficit):
                while str(next_id) in existing_ids:
                    next_id += 1
                user_obj = rebuild_user_from_template(template_user, gen_candidates, users, amap, str(next_id))
                existing_ids.add(str(next_id))
                next_id += 1
                generated.append(user_obj)
                gen_ok_total += 1
            st['generated_count'] = gen_ok_total
            st['failed_attempts'] = 0
            st['deficit'] = 0
    t_gen_end = time.perf_counter()
    generation_seconds = t_gen_end - t_gen_start

    final_users = list(matched_index.values()) + generated

    for p in [matched_out, generated_out, final_out, stats_out, final_field_stats_out]:
        p.parent.mkdir(parents=True, exist_ok=True)
    with matched_out.open('w', encoding='utf-8') as f:
        json.dump({'users': list(matched_index.values())}, f, ensure_ascii=False, indent=2)
    with generated_out.open('w', encoding='utf-8') as f:
        json.dump({'users': generated}, f, ensure_ascii=False, indent=2)
    with final_out.open('w', encoding='utf-8') as f:
        json.dump({'users': final_users}, f, ensure_ascii=False, indent=2)
    stats_with_timing = [{
        '_timing': {
            'matching_seconds': round(matching_seconds, 3),
            'generation_seconds': round(generation_seconds, 3),
            'total_seconds': round(matching_seconds + generation_seconds, 3)
        }
    }] + stats
    with stats_out.open('w', encoding='utf-8') as f:
        json.dump(stats_with_timing, f, ensure_ascii=False, indent=2)

    distribution_time = summary.get("runtime_seconds", 0.0)
    time_cost = {
        'API_call_count': summary.get("API_call_count", 0),
        'token_usage': summary.get("token_usage", {}),
        'distribution_seconds': distribution_time,
        'matching_seconds': round(matching_seconds, 3),
        'generation_seconds': round(generation_seconds, 3),
        'total_seconds': round(distribution_time + matching_seconds + generation_seconds, 3)
    }
    field_stats = {
        'theme': summary.get("topic", "unknown"),
        'model': summary.get("model", "unknown"),
        'time_cost': time_cost,
        'total_users': len(final_users),
        'matched_users': len(list(matched_index.values())),
        'generated_users': len(generated),
        'field_distribution': {}
    }
    for user in final_users:
        for field, value in user.items():
            if field == 'id':
                continue
            field_stats['field_distribution'].setdefault(field, {})
            field_stats['field_distribution'][field][value] = field_stats['field_distribution'][field].get(value, 0) + 1
    with final_field_stats_out.open('w', encoding='utf-8') as f:
        json.dump(field_stats, f, ensure_ascii=False, indent=2)

    print(f'Results saved to: {final_out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Blueprint match & generate.')
    ap.add_argument('--blueprint', default='topic-agent/Environmen/Environmen_blueprint_tree_gpt-4.json')
    ap.add_argument('--wvs', default='database/wvs_users.json')
    ap.add_argument('--matched-out', default='topic-agent/Environmen/Environmen_matched_users_gpt-4.json')
    ap.add_argument('--generated-out', default='topic-agent/Environmen/Environmen_generated_users_gpt-4.json')
    ap.add_argument('--final-out', default='results/Environmen/Environmen_final_users_gpt-4.json')
    ap.add_argument('--stats', default='topic-agent/Environmen/Environmen_per_blueprint_stats_gpt-4.json')
    ap.add_argument('--final-field-stats', default='results/Environmen/Environmen_final_field_stats_gpt-4.json')
    ap.add_argument('--total-target', type=int, default=190)
    args = ap.parse_args()
    match_and_generate(
        Path(args.blueprint),
        Path(args.wvs),
        Path(args.matched_out),
        Path(args.generated_out),
        Path(args.final_out),
        Path(args.stats),
        Path(args.final_field_stats),
        args.total_target,
    )