import argparse
import re
from pathlib import Path
from wkm_to_tree import generate_distribution
from tree_match_generate import match_and_generate

BASE_DIR = Path(__file__).resolve().parent
TOPIC_AGENT_DIR = BASE_DIR / 'topic-agent'
RESULTS_DIR = BASE_DIR / 'results'

def make_topic_prefix(topic: str, length: int = 10) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", str(topic))
    s = s.strip("_")
    return (s or "default")[:length]

def generate_agents(topic: str, total_target: int, model: str):
    prefix = make_topic_prefix(topic, 10)
    blueprint_path = TOPIC_AGENT_DIR / prefix / f"{prefix}_blueprint_tree_{model}.json"
    wvs_path = BASE_DIR / 'database' / 'wvs_users.json'
    matched_out_path = TOPIC_AGENT_DIR / prefix / f"{prefix}_matched_users_{model}.json"
    generated_out_path = TOPIC_AGENT_DIR / prefix / f"{prefix}_generated_users_{model}.json"
    final_out_path = RESULTS_DIR / prefix / f"{prefix}_final_users_{model}.json"
    stats_out_path = TOPIC_AGENT_DIR / prefix / f"{prefix}_per_blueprint_stats_{model}.json"
    final_field_stats_path = RESULTS_DIR / prefix / f"{prefix}_final_field_stats_{model}.json"
    
    generate_distribution(topic, str(blueprint_path), model=model)
    match_and_generate(
        blueprint_path=blueprint_path,
        wvs_path=wvs_path,
        matched_out=matched_out_path,
        generated_out=generated_out_path,
        final_out=final_out_path,
        stats_out=stats_out_path,
        final_field_stats_out=final_field_stats_path,
        total_target=total_target,
    )

if __name__ == '__main__':
    topic = "Environmental/climate/sustainable development issues (such as climate change, emissions, energy, etc.)" 
    total_target = 190

    parser = argparse.ArgumentParser(description="Generate agents for a given topic.")
    parser.add_argument("--topic", type=str, default=topic, help="Topic for agent generation")
    parser.add_argument("--total_target", type=int, default=total_target, help="Total number of agents to generate")
    parser.add_argument("--model", type=str, default="gpt-4", help="Language model to use for generation")
    args = parser.parse_args()

    generate_agents(topic=args.topic, total_target=args.total_target, model=args.model)