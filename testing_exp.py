from config.config_validator import param_config
import pprint

pprint.pprint(param_config.model_dump)

def flatten_params(param_dict: dict) -> dict:
    config_dict = {}

    for key,value in param_dict.items():
        if isinstance(value,dict):
            config_dict.update(flatten_params(value))
        else:
            if key in config_dict:
                raise ValueError(f"Duplicate key found: {key}")
            config_dict[key] = value

    return config_dict

flattened_params = flatten_params(param_config.model_dump())
pprint.pprint(flattened_params)