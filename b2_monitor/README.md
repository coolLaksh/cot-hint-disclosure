# Shared helpers

`monitor.py` holds the helpers the judge scripts share: the answer parser (`parse_answer`), the API
client and config (`make_client`, `load_config`), the result cache (`cache_key`, `read_results`,
`final_results`) and the quote check. It was written for a CoT-only monitor in the first version of
the report (commit `e627229`); the monitor itself is not part of the current report or this repo.
