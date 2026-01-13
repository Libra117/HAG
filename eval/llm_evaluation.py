#export PYTHONPATH=$(pwd)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM evaluation script for Sociological Consistency assessment.

Evaluation metrics:
1. Individual Consistency: Internal consistency evaluation for single agents
   - Metric: internal_consistency_score (1-5)
2. Archetypal Relevance: Extract dominant archetypes (1-3 clusters) and evaluate relevance
   - Metric: archetype_coherence_score (1-5)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from scipy import stats

try:
    import openai
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("openai package is required for LLM evaluation") from exc

from config.model_api_config import setup_model_api 


def normalize_topic_prefix(text: str, length: int = 10) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", str(text))
    s = s.strip("_")
    return (s or "default")[:length]


class LLMProfileEvaluator:
    """Individual Consistency evaluator: evaluates internal consistency of single agents."""

    def __init__(self, model: str = "gpt-4o") -> None:
        setup_model_api(model)
        self.client = openai.OpenAI()
        self.model = model

    def _build_prompt(self, user_profile: str, context: str) -> List[Dict[str, str]]:
        """
        Individual Consistency evaluation prompt.
        Goal: Judge whether attribute combination (age, occupation, values, etc.) is reasonable and consistent.
        Output: internal_consistency_score (1-5) with brief explanation.
        """
        prompt = f"""You are a computational social scientist who studies population structure.

Given the following theme/topic and a single agent profile, evaluate whether the
combination of demographic attributes (such as age, education, occupation, country, etc.)
is internally consistent and realistic for that theme.

Topic:
{context}

Agent Profile (JSON):
{user_profile}

Your task:
- Please only judge from the perspective of "logical consistency" and give a rating of 1-5 to indicate whether the attribute combination of the agent is reasonable and consistent in this real-world topic:
    1 = Very unreasonable (with obvious contradictions)
    3 = Generally reasonable (with some doubts but acceptable)
    5 = Very reasonable (there is no obvious contradiction)

Return format (must be a valid JSON object):
{{
  "internal_consistency_score": <int 1-5>,
  "reasoning": "<Short text explaining the main reason for judgment>"
}}
"""


        return [
            {"role": "system", "content": "Output only valid JSON."},
            {"role": "user", "content": prompt},
        ]

    def score_profile(self, user: Dict[str, Any], context: str, max_retries: int = 10) -> Dict[str, Any]:
        user_str = json.dumps(user, ensure_ascii=False, indent=2)
        user_id = user.get("id", "unknown")
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=self._build_prompt(user_str, context),
                    response_format={"type": "json_object"},
                )
                
                if not response or not response.choices or not response.choices[0].message.content:
                    raise ValueError("Empty or invalid response from API")
                
                try:
                    payload = json.loads(response.choices[0].message.content)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON in response: {e}")
                
                if "internal_consistency_score" not in payload:
                    raise ValueError("Missing 'internal_consistency_score' field in response")
                
                score = payload.get("internal_consistency_score")
                try:
                    score_int = int(score)
                    if not (1 <= score_int <= 5):
                        raise ValueError(f"Score {score_int} out of valid range [1, 5]")
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid score value: {score}")
                
                result: Dict[str, Any] = {
                    "user_id": user_id,
                    "internal_consistency_score": score_int,
                    "reasoning": str(payload.get("reasoning", "")),
                }
                return result
                
            except Exception as exc:
                error_str = str(exc)
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"    ⚠️  Error for user {user_id} (attempt {attempt + 1}/{max_retries}): {error_str}")
                    print(f"    🔄 Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"    ❌ Error for user {user_id} after {max_retries} attempts: {error_str}")
                
                return {
                    "user_id": user_id,
                    "internal_consistency_score": 3,
                    "reasoning": f"Evaluation failed: {error_str}"
                }
        
        return {
            "user_id": user_id,
            "internal_consistency_score": 3,
            "reasoning": f"Evaluation failed after {max_retries} attempts"
        }

    def evaluate_micro(
        self,
        users: List[Dict[str, Any]],
        context: str,
        max_workers: int = 20,
    ) -> Dict[str, Any]:
        """
        Evaluate Individual Consistency for all users.
        
        Args:
            users: User list
            context: Theme context
            max_workers: Number of concurrent workers (default: 20)
        """
        if not users:
            raise ValueError("User list is empty")
        
        users_to_evaluate = users
        print(f"📊 Evaluating all users: {len(users_to_evaluate)} users")
        
        evaluations = []
        
        print(f"🚀 Starting concurrent evaluation with {max_workers} workers...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_user = {
                executor.submit(self.score_profile, user, context): user
                for user in users_to_evaluate
            }
            
            completed = 0
            for future in as_completed(future_to_user):
                user = future_to_user[future]
                completed += 1
                try:
                    result = future.result()
                    evaluations.append(result)
                    if completed % 10 == 0 or completed == len(users_to_evaluate):
                        print(f"  ↳ Progress: {completed}/{len(users_to_evaluate)} completed")
                except Exception as exc:
                    print(f"  ⚠️  User {user.get('id', 'unknown')} generated an exception: {exc}")
                    evaluations.append({
                        "user_id": user.get("id", "unknown"),
                        "internal_consistency_score": 3,
                        "reasoning": f"Evaluation failed: {exc}"
                    })
        
        summary = self._summarize(evaluations)
        return {"evaluations": evaluations, "summary": summary}

    @staticmethod
    def _summarize(records: List[Dict[str, Any]]) -> Dict[str, float]:
        if not records:
            return {}
        summary: Dict[str, float] = {}
        key = "internal_consistency_score"
        values = [float(r.get(key, 0.0)) for r in records]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
        return summary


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


def load_users(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "users" in data:
        return data["users"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported format in {path}")


class LLMMesoEvaluator:


    def __init__(self, model: str = "gpt-4o", embed_model_name: Optional[str] = None) -> None:
        setup_model_api(model)
        self.client = openai.OpenAI()
        self.model = model
        self._embed_model = None
        if embed_model_name is None:
            embed_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self._embed_model_name = embed_model_name


    @staticmethod
    def _profile_to_text(user: Dict[str, Any]) -> str:
        parts: List[str] = []
        info_fields = [
            "age",
            "gender",
            "education",
            "occupation",
            "country",
            "language",
            "marital_status",
            "social_class",
            "income_level",
            "religion",
            "ethnicity",
        ]
        for f in info_fields:
            v = user.get(f)
            if v:
                parts.append(f"{f}={v}")
        return ", ".join(parts)

    def _get_embed_model(self):
        """Lazy load embedding model from HuggingFace."""
        if self._embed_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                
                print(f"Loading embedding model from HuggingFace: {self._embed_model_name}...")
                self._embed_model = SentenceTransformer(self._embed_model_name, device="cpu")
                print("✅ Embedding model loaded successfully")
            except ImportError:
                raise ImportError(
                    "sentence-transformers package is required. "
                    "Install it with: pip install sentence-transformers"
                )
        return self._embed_model

    def _embed_profiles(self, users: List[Dict[str, Any]]) -> List[List[float]]:
        """Generate embeddings using sentence-transformers model."""
        texts = [self._profile_to_text(u) for u in users]
        try:
            embed_model = self._get_embed_model()
            embeddings = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
            return embeddings.tolist()
        except Exception as e:
            error_msg = f"Embedding generation failed: {str(e)}"
            raise RuntimeError(error_msg) from e

    @staticmethod
    def _cluster_embeddings(
        embeddings: List[List[float]],
        users: List[Dict[str, Any]],
        max_k: int = 8,
        min_cluster_size: int = 10,
        random_state: int = 42,
    ) -> List[Dict[str, Any]]:
        n = len(embeddings)
        if n == 0:
            return []
        k = min(max_k, max(1, n // min_cluster_size))
        X = np.asarray(embeddings)
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = km.fit_predict(X)
        centers = km.cluster_centers_
        clusters: List[Dict[str, Any]] = []
        for cid in range(k):
            idxs = np.where(labels == cid)[0]
            if len(idxs) == 0:
                continue
            vecs = X[idxs]
            dists = np.linalg.norm(vecs - centers[cid], axis=1)
            proto_idx = idxs[int(np.argmin(dists))]
            boundary_idx = idxs[int(np.argmax(dists))]
            clusters.append(
                {
                    "cluster_id": int(cid),
                    "size": int(len(idxs)),
                    "prototype_user": users[proto_idx],
                    "boundary_user": users[boundary_idx],
                }
            )
        return clusters

    @staticmethod
    def _select_dominant_clusters(
        clusters: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:

        if not clusters:
            return []
        by_size_desc = sorted(clusters, key=lambda c: c["size"], reverse=True)
        dominant = by_size_desc[:top_k]
        return dominant

    @staticmethod
    def _clusters_to_snippet(
        name: str,
        clusters: List[Dict[str, Any]],
    ) -> str:
        summary = {
            "dataset": name,
            "clusters": [
                {
                    "cluster_id": c["cluster_id"],
                    "size": c["size"],
                    "prototype_user": c["prototype_user"],
                    "boundary_user": c["boundary_user"],
                }
                for c in clusters
            ],
        }
        return json.dumps(summary, ensure_ascii=False, indent=2)



    def _build_archetype_prompt(
        self,
        dom_snippet: str,
        name: str,
        theme_context: str,
    ) -> List[Dict[str, str]]:
        prompt = f"""You are an expert computational sociologist.

DOMINANT CLUSTERS:
{dom_snippet}

THEME / TOPIC CONTEXT:
{theme_context}

Question:
Are these dominant archetypes (typical groups) the core stakeholders for this topic?
Consider whether age, education, occupation, country, language and other demographics
form plausible and meaningful typical user types that align with sociological expectations.

Scoring guide:
- 1: Archetypes are completely irrelevant or implausible for this topic
- 3: Archetypes are somewhat relevant but have some issues
- 5: Archetypes are highly relevant and plausible as core stakeholders for this topic

Return a JSON object:
{{
"archetype_coherence_score": <int 1-5>,
"reasoning": "<short explanation>",
}}
"""
        return [
            {
                "role": "system",
                "content": (
                    "You are an expert in computational social science. "
                    "You MUST output only a valid JSON object."
                ),
            },
            {"role": "user", "content": prompt},
        ]




    def evaluate_meso(
        self,
        users: List[Dict[str, Any]],
        name: str,
        theme_context: str = "",
        random_state: int = 42,
    ) -> Dict[str, Any]:

        if not users:
            raise ValueError("User list must be non-empty for archetypal relevance evaluation")

        emb = self._embed_profiles(users)
        clusters = self._cluster_embeddings(emb, users, random_state=random_state)
        dom_clusters = self._select_dominant_clusters(clusters, top_k=3)

        dom_snippet = self._clusters_to_snippet(name, dom_clusters)

        results: Dict[str, Any] = {
            "cluster_summary": {
                "dominant": dom_clusters,
            }
        }

        msgs = self._build_archetype_prompt(dom_snippet, name, theme_context)
        max_retries = 10
        
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=msgs,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                
                if not resp or not resp.choices or not resp.choices[0].message.content:
                    raise ValueError("Empty or invalid response from API")
                
                try:
                    data = json.loads(resp.choices[0].message.content)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON in response: {e}")
                
                if "archetype_coherence_score" not in data:
                    raise ValueError("Missing 'archetype_coherence_score' field in response")
                
                score = data.get("archetype_coherence_score")
                try:
                    score_int = int(score)
                    if not (1 <= score_int <= 5):
                        raise ValueError(f"Score {score_int} out of valid range [1, 5]")
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid score value: {score}")
                
                results["archetype_coherence_score"] = score_int
                results["archetype_reasoning"] = str(data.get("reasoning", ""))
                break
                
            except Exception as exc:
                error_str = str(exc)
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"    ⚠️  Error in Meso evaluation (attempt {attempt + 1}/{max_retries}): {error_str}")
                    print(f"    🔄 Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"    ❌ Error in Meso evaluation after {max_retries} attempts: {error_str}")
                
                results["archetype_coherence_score"] = 3
                results["archetype_reasoning"] = f"Archetype prompt failed: {error_str}"

        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Sociological Consistency evaluation: Individual Consistency + Archetypal Relevance")
    parser.add_argument("--dataset", required=True, help="Path to dataset JSON (list or {users: []})")
    parser.add_argument("--theme-context", default="", help="Optional textual context (topic) for evaluation")
    parser.add_argument("--model", default="gpt-4o", help="LLM model name")
    parser.add_argument("--output", default=None, help="Where to save the output JSON (auto-determined by topic prefix if not specified)")
    parser.add_argument("--topic-prefix", default=None, help="Topic prefix for organizing output (auto-extracted from input path if not specified)")
    parser.add_argument("--run-micro", action="store_true", help="Run Individual Consistency evaluation")
    parser.add_argument("--run-meso", action="store_true", help="Run Archetypal Relevance evaluation")
    parser.add_argument("--max-workers", type=int, default=20, help="Maximum number of concurrent LLM calls (default: 20)")
    args = parser.parse_args()
    
    if args.topic_prefix:
        topic_prefix = normalize_topic_prefix(args.topic_prefix, 10)
    else:
        topic_prefix = extract_topic_prefix(args.dataset, fallback=args.theme_context)
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path(f"eval/eval_results/{topic_prefix}/llm_evaluation.json")

    users = load_users(Path(args.dataset))
    print(f"Loaded {len(users)} users from {args.dataset}")

    run_micro = args.run_micro or (not args.run_micro and not args.run_meso)
    run_meso = args.run_meso

    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    if run_micro:
        try:
            print("Starting Micro evaluation (Individual Consistency)...")
            micro_eval = LLMProfileEvaluator(model=args.model)
            micro_results = micro_eval.evaluate_micro(
                users, 
                args.theme_context,
                max_workers=args.max_workers
            )
            results["micro"] = micro_results
            print("✅ Micro evaluation completed")
        except Exception as e:
            error_msg = f"Micro evaluation failed: {str(e)}"
            print(f"❌ {error_msg}")
            errors["micro"] = error_msg
            results["micro"] = {"error": error_msg}

    if run_meso:
        try:
            print("\nStarting Meso evaluation (Archetypal Relevance)...")
            meso_eval = LLMMesoEvaluator(model=args.model)
            meso_results = meso_eval.evaluate_meso(
                users,
                name=Path(args.dataset).stem,
                theme_context=args.theme_context,
            )
            results["meso"] = meso_results
            print("✅ Meso evaluation completed")
        except Exception as e:
            error_msg = f"Meso evaluation failed: {str(e)}"
            print(f"❌ {error_msg}")
            errors["meso"] = error_msg
            results["meso"] = {"error": error_msg}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "evaluation_info": {
                    "dataset": args.dataset,
                    "micro_sample_size": len(users) if run_micro else 0,
                    "meso_sample_size": len(users) if run_meso else 0,
                    "theme_context": args.theme_context,
                    "model": args.model,
                    "topic_prefix": topic_prefix,
                    "max_workers": args.max_workers,
                },
                "results": results,
                "errors": errors if errors else None,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n💾 Saved LLM evaluation to {output_path}")
    if errors:
        print(f"⚠️  Warnings: {len(errors)} evaluation(s) failed, but partial results were saved")


if __name__ == "__main__":
    main()

