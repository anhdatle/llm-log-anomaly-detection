import json


def _build_prompt(window_text: str, target_label: int, instruction: str) -> str:
    schema = {
        "counterfactual_text": "string",
        "target_label": target_label,
        "edit_summary": "string",
        "preserved_entities": ["string"],
        "changed_failure_condition": "string",
    }
    payload = {
        "task": "log_counterfactual_generation",
        "requirements": [
            "Return JSON only.",
            "No markdown.",
            "Return compact JSON.",
            "Escape embedded newlines inside counterfactual_text as \\n, not literal line breaks inside the JSON string.",
            "Preserve the same system type and operational context.",
            "Preserve entities if present, including block IDs, IPs, hostnames, service names, file paths, ports, and job identifiers.",
            "Preserve approximate total length and the same number of lines if possible.",
            "Keep the same log-window format and ordering style.",
            "Make minimal edits while changing only the operational condition required by the task.",
            "Keep edit_summary and changed_failure_condition concise.",
            "List at most 8 preserved_entities.",
        ],
        "instruction": instruction,
        "input_window_text": window_text,
        "required_output_schema": schema,
    }
    return json.dumps(payload, ensure_ascii=True)


def build_normal_to_anomaly_prompt(window_text: str) -> str:
    return _build_prompt(
        window_text=window_text,
        target_label=1,
        instruction=(
            "Modify this currently normal log window minimally so it becomes operationally anomalous. "
            "Do not merely add severity words such as ERROR, FATAL, WARNING, or CRITICAL. "
            "Instead create a semantically plausible failure condition within the same system context, "
            "such as replication breakdown, timeout, inconsistent block state, handshake failure, resource exhaustion, "
            "or recovery failure, while preserving entities and structure."
        ),
    )


def build_anomaly_to_normal_prompt(window_text: str) -> str:
    return _build_prompt(
        window_text=window_text,
        target_label=0,
        instruction=(
            "Modify this currently anomalous log window minimally so it becomes operationally normal. "
            "Preserve entities and structure, remove or resolve the underlying failure condition, "
            "and do not simply replace severity tokens like ERROR with INFO. "
            "If the input already appears operationally normal on its surface, return an empty counterfactual_text "
            "and explain that no clear surface anomaly was present."
        ),
    )


def build_paraphrase_prompt(window_text: str, label: int) -> str:
    return _build_prompt(
        window_text=window_text,
        target_label=label,
        instruction=(
            "Paraphrase this log window with minimal wording changes while preserving the exact operational state and label. "
            "Keep all entities, timestamps, block IDs, IPs, service names, and line count whenever possible. "
            "Do not change whether the window is normal or anomalous. "
            "Change wording in at least two lines; do not return the input unchanged."
        ),
    )
