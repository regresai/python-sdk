# Regres.ai Python SDK

Python SDK for [Regres.ai](https://regres.ai) spot auditing. Samples production AI inputs/outputs and sends them for accuracy monitoring and review.

## Install

```bash
pip install regresai
```

## Usage

```python
from regresai import RegresAI

client = RegresAI(
    api_key="regres_live_xxx",
    project_id="your-project-uuid",
    sample_rate=0.10,
)

client.record(
    input={"query": "What is the weather?"},
    output={"answer": "Sunny, 72F"},
    model_version="gpt-4o",
)

# Decorator pattern
@client.audit(model_version="gpt-4o")
def process(input_data):
    return my_agent.run(input_data)
```

## Sampling Strategies

- **random** (default) — uniform probability sampling
- **confidence** — samples low-confidence outputs more frequently
- **stratified** — proportional sampling across field-based strata
- **composite** — combines confidence + stratified

## License

MIT
