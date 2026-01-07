#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from typing import Dict, Tuple


MODEL_API_CONFIG: Dict[str, Tuple[str, str]] = {
    # 可以添加更多model配置，例如：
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


def get_model_api_config(model: str) -> Tuple[str, str]:

    if model in MODEL_API_CONFIG:
        return MODEL_API_CONFIG[model]
    else:
        # 返回默认配置或抛出错误
        if MODEL_API_CONFIG:
            return next(iter(MODEL_API_CONFIG.values()))
        else:
            raise ValueError(f"Model '{model}' not found in config")

