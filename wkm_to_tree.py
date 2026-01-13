# pip install openai
import openai
import json
import os
from functools import lru_cache
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from tenacity import retry, stop_after_attempt, wait_exponential

from config.model_api_config import setup_model_api

setup_model_api("gpt-4")

client = openai.OpenAI()

BASE_DIR = Path(__file__).resolve().parent
VALUE_CONSTRAINTS_PATH = BASE_DIR / "config/value_constraints.json"

def load_value_constraints(path: str | Path = VALUE_CONSTRAINTS_PATH) -> Dict[str, List[str]]:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cleaned: Dict[str, List[str]] = {}
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, list) and all(isinstance(x, str) for x in v):
                    cleaned[k] = v
            #if cleaned:
                #print(f"Loaded value constraints for dimensions: {list(cleaned.keys())}")
            return cleaned
    except Exception as e:
        print(f"Warning: failed to load value constraints from {path}: {e}")
    return {}

GLOBAL_ERROR_COUNT = 0
TOKEN_COUNTER = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

@lru_cache(maxsize=None)
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def get_llm_response_cached(prompt_messages_str: str, json_mode=True, model: str = "gpt-4"):
    """
    Cached API call wrapper with retry logic.
    Note: lru_cache requires hashable arguments, so messages list is converted to string.
    """
    prompt_messages = json.loads(prompt_messages_str)
    local_errors = 0
    global GLOBAL_ERROR_COUNT, TOKEN_COUNTER

    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=prompt_messages,
                temperature=0.0,
                response_format={"type": "json_object" if json_mode else "text"},
            )
            usage = getattr(response, 'usage', None)
            if usage:
                TOKEN_COUNTER['prompt_tokens'] += getattr(usage, 'prompt_tokens', 0)
                TOKEN_COUNTER['completion_tokens'] += getattr(usage, 'completion_tokens', 0)
                TOKEN_COUNTER['total_tokens'] += getattr(usage, 'total_tokens', 0)
            
            content = response.choices[0].message.content
            result = json.loads(content) if json_mode else content
            return result
        except Exception as e:
            local_errors += 1
            GLOBAL_ERROR_COUNT += 1
            sleep_sec = min(2 ** min(local_errors, 5), 10)
            if local_errors <= 3:
                print(f"Error (attempt {local_errors}), retrying after {sleep_sec}s: {e}")
            time.sleep(sleep_sec)
            continue


def get_prioritized_dimensions(topic: str, model: str = "gpt-4") -> list[str]:
    """
    Step 1: Use LLM to determine key agent attribute dimensions for the given topic, ranked by importance.
    """
    prompt = f"""
    You are a computational sociologist. Your task is to determine the most important user profile dimensions for a social network simulation on the topic "{topic}".

    Please identify up to 5 most critical demographic dimensions from the table below and rank them in descending order of their influence on people's opinions and behaviors related to this topic.
    The dimensions in the table are:
    1. Gender
    2. Age
    3. Education
    4. Country  
    5. Language
    6. Marital status
    7. Occupation
    8. Financial status
    9. Social class
    10. Income level
    11. Religion
    12. Ethnicity

    Please output a list in the following JSON format strictly:
    {{
        "dimensions": ["Dimension 1", "Dimension 2", "Dimension 3", "Dimension 4"]
    }}
    """

    
    messages = [{"role": "system", "content": "You are a helpful assistant designed to output JSON."},
                {"role": "user", "content": prompt}]
    
    response_json = get_llm_response_cached(json.dumps(messages), model=model)
    
    if response_json and "dimensions" in response_json:
        return response_json["dimensions"]
    else:
        print("Failed to retrieve a valid list of dimensions.")
        return []



def get_node_distribution(
    topic: str,
    dimension: str,
    context: dict,
    max_branches: int = 3,
    allowed_values: Optional[List[str]] = None,
    model: str = "gpt-4",
) -> list[dict]:
    """
    Generate probability distribution for a node in the tree.
    If context is not empty, generates conditional probability distribution.
    """
    context_str = f"In a discussion about the topic '{topic}'"

    if context:
        context_items = [f"their '{k}' is '{v}'" for k, v in context.items()]
        context_str = f"In a discussion about the topic '{topic}', consider a category of participants where {', and '.join(context_items)}"

    allowed_clause = ""
    if allowed_values:
        allowed_list_str = ", ".join([f'"{v}"' for v in allowed_values])
        allowed_clause = (
            f"\n\n**CRITICAL CONSTRAINT**: You MUST choose values ONLY from the following allowed set. "
            f"Do NOT invent, create, or use any other values. "
            f"Allowed values: [{allowed_list_str}]. "
            f"If you use any value not in this list, your response will be rejected."
        )

    prompt = f"""
    You are a computational sociologist. {context_str}, please generate a plausible probability distribution for the dimension "{dimension}".

    List the primary values for this dimension and assign a probability to each. 
    Provide the most relevant and meaningful values for this context - you can provide anywhere from 1 to {max_branches} values, depending on what makes sense for the given context.
    
    **IMPORTANT**: Choose the number of values based on what is actually meaningful and significant for this specific context. 
    - If only 1-3 categories are truly relevant, use only 1-3 values.
    - If more categories are meaningful, you can use up to {max_branches} values.
    - Do NOT artificially inflate the number of categories just to reach the maximum.
    
    Focus on the most significant categories rather than trying to fill up to the maximum number.
    The sum of all probabilities must be exactly 1.0.

    Strictly adhere to the following JSON format for your output:
    {{
        "distribution": [
            {{"value": "Value 1", "probability": 0.xx}},
            ...
        ]
    }}
    {allowed_clause}
    """

    
    messages = [{"role": "system", "content": "You are a helpful assistant designed to output JSON."},
                {"role": "user", "content": prompt}]
    
    response_json = get_llm_response_cached(json.dumps(messages), model=model)
    
    if response_json and isinstance(response_json, dict) and "distribution" in response_json:
        distribution = response_json["distribution"]

        if allowed_values is not None:
            filtered_distribution = []
            for item in distribution:
                if item.get("value") in allowed_values:
                    filtered_distribution.append(item)
            
            distribution = filtered_distribution
            if not distribution:
                distribution = [{"value": "Not Applicable", "probability": 1.0}]
        
        sum_probability = sum(item["probability"] for item in distribution)
        if not np.allclose(sum_probability, 1.0, atol=1e-6):
            for item in distribution:
                item["probability"] = item["probability"] / sum_probability
    
        if len(distribution) > max_branches:
            distribution.sort(key=lambda x: x.get("probability", 0), reverse=True)
            distribution = distribution[:max_branches]
            final_sum = sum(item["probability"] for item in distribution)
            if not np.allclose(final_sum, 1.0, atol=1e-6):
                for item in distribution:
                    item["probability"] = item["probability"] / final_sum

        return distribution
    else:
        return []

    

def build_distribution_tree(topic: str, dimensions: list[str], max_branches: int = 5, max_workers: int = 10, max_depth: int = 3, value_constraints: Optional[Dict[str, List[str]]] = None, model: str = "gpt-4"):
    """
    Step 2: Recursively build the entire blueprint tree.
    """
    api_call_count = 0
    total_nodes = 0
    
    def build_node(current_depth, context):
        if current_depth >= len(dimensions) or current_depth >= max_depth:
            return None
        
        dimension_name = dimensions[current_depth]
        
        nonlocal api_call_count, total_nodes
        api_call_count += 1
        total_nodes += 1
        
        allowed_vals = None
        if value_constraints and isinstance(value_constraints, dict):
            allowed_vals = value_constraints.get(dimension_name)
        distribution = get_node_distribution(topic, dimension_name, context, max_branches, allowed_values=allowed_vals, model=model)
        
        if not distribution:
            return None
        
        if not isinstance(distribution, list) or len(distribution) == 0:
            return None
        
        for i, branch in enumerate(distribution, 1):
            if current_depth + 1 >= 3:
                new_context = {}
            else:
                new_context = context.copy()
                new_context[dimension_name] = branch["value"]
            
            child_node_structure = build_node(current_depth + 1, new_context)
            if child_node_structure:
                branch["children"] = child_node_structure
        
        return {"attribute": dimension_name, "distribution": distribution}

    final_tree = build_node(current_depth=0, context={})
    final_tree["summary"] = {
        "topic": topic,
        "model": model,
        "API_call_count": api_call_count,
        "token_usage": TOKEN_COUNTER,
    }
    return final_tree


def generate_distribution(topic: str, output_filename: str, model: str = "gpt-4"):
    setup_model_api(model)
    global client
    client = openai.OpenAI()
    start_time = time.time()
    
    prioritized_dimensions = get_prioritized_dimensions(topic, model=model)
    
    if not prioritized_dimensions:
        print("Failed to get dimensions, exiting...")
        return

    constraints = load_value_constraints()
    
    blueprint_tree = build_distribution_tree(
        topic,
        prioritized_dimensions,
        max_branches=5,
        max_workers=10,
        max_depth=5,
        value_constraints=(constraints or None),
        model=model,
    )
        
    if not blueprint_tree:
        print("Failed to build distribution tree, exiting...")
        return
        
    end_time = time.time()
    
    if not os.path.exists(output_filename):
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    blueprint_tree["summary"]["runtime_seconds"] = round(end_time - start_time, 3)
    
    temp_filename = output_filename + ".tmp"
    try:
        with open(temp_filename, "w", encoding="utf-8") as f:
            json.dump(blueprint_tree, f, indent=2, ensure_ascii=False)
        import shutil
        shutil.move(temp_filename, output_filename)
        print(f"Blueprint saved to: {output_filename}")
    except Exception as e:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        raise SystemExit(f"[ERROR] Failed to save blueprint to {output_filename}: {e}")


if __name__ == "__main__":
    generate_distribution(
        topic="Environmental/climate/sustainable development issues (such as climate change, emissions, energy, etc.)", 
        output_filename="topic-agent/Environmen/Environmen_blueprint_tree_gpt-4.json",
        model="gpt-4",
    )