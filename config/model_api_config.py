#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from typing import Dict, Tuple


MODEL_API_CONFIG: Dict[str, Tuple[str, str]] = {
    "gpt-4": (
        "api_key",
        "base_url"
    ),

}


def setup_model_api(model: str) -> None:

    if model in MODEL_API_CONFIG:
        api_key, base_url = MODEL_API_CONFIG[model]
        os.environ["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_BASE_URL"] = base_url
    else:

        if "OPENAI_API_KEY" not in os.environ:
            if MODEL_API_CONFIG:
                default_key, default_url = next(iter(MODEL_API_CONFIG.values()))
                os.environ["OPENAI_API_KEY"] = default_key
                os.environ["OPENAI_BASE_URL"] = default_url
                print(f"⚠️  Model '{model}' not found in config, using default API settings")
            else:
                raise ValueError(f"Model '{model}' not found in config and no default available")



