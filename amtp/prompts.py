"""Prompt sets for four task domains, with built-in fallbacks if the datasets cannot be downloaded."""
import random

FALLBACK = {
    "code": [
        "Write a Python function that returns the n-th Fibonacci number using memoization.",
        "Implement binary search in Python and explain its complexity.",
        "Write a Python class for a stack with push, pop and peek methods.",
        "Write a Python function that checks whether a string is a palindrome.",
        "Write a Python function to merge two sorted lists into one sorted list.",
        "Implement quicksort in Python.",
        "Write a Python function that counts word frequencies in a text.",
        "Write a Python function that flattens a nested list.",
    ],
    "math": [
        "A shop sells pens at 3 dollars each. Sara buys 7 pens and pays with a 50 dollar bill. How much change does she get? Explain step by step.",
        "A train travels 240 km in 3 hours. At the same speed, how far does it travel in 5 hours? Show your reasoning.",
        "John has twice as many apples as Mary. Together they have 36 apples. How many does each have? Solve step by step.",
        "A rectangle has a perimeter of 30 cm and a length of 9 cm. What is its area? Explain.",
        "If 4 workers finish a job in 6 days, how long would 3 workers take? Show the steps.",
        "A price increases by 20% and then decreases by 20%. What is the net change? Explain.",
        "What is the sum of the integers from 1 to 100? Explain the method.",
        "A car uses 6 liters of fuel per 100 km. How much fuel is needed for 350 km? Explain.",
    ],
    "summarization": [
        "Summarize in three sentences: The city council approved a new plan to expand public transport. The plan adds two bus lines, extends the tram network by 12 kilometres and introduces a single ticket valid on all services. Officials say the changes will reduce traffic and emissions, while some residents worry about construction noise and costs.",
        "Summarize the following: Researchers have developed a battery that charges in ten minutes and keeps 90 percent of its capacity after a thousand cycles. The team used a new electrode material and plans to test larger cells for electric vehicles next year.",
        "Summarize: A local school started a reading programme where older students read with younger ones twice a week. After one term, teachers reported better reading scores and more interest in the library.",
        "Summarize: The football club announced the signing of a young midfielder on a five-year contract. The coach praised his vision and passing, and fans hope he will help the team return to the top league.",
    ],
    "chat": [
        "Give me five tips for improving my sleep.",
        "Explain the difference between a virus and a bacterium.",
        "What are the main causes of climate change?",
        "Write a short email asking my manager for a day off next Monday.",
        "Explain what machine learning is to a ten-year-old.",
        "Suggest a three-day itinerary for visiting Cairo.",
        "What are the advantages and disadvantages of remote work?",
        "Describe how a bill becomes a law in a parliamentary system.",
    ],
}


def _try(fn):
    try:
        return fn()
    except Exception as e:  # network or dataset-format issues
        print(f"[prompts] dataset load failed ({type(e).__name__}: {e}); using fallback")
        return None


def load_domain(domain, n, seed=0):
    from datasets import load_dataset
    rng = random.Random(seed)
    items = None
    if domain == "code":
        items = _try(lambda: ["Complete the following Python function.\n\n" + r["prompt"]
                              for r in load_dataset("openai/openai_humaneval", split="test")])
    elif domain == "math":
        items = _try(lambda: [r["question"] + "\nSolve step by step."
                              for r in load_dataset("openai/gsm8k", "main", split="test")])
    elif domain == "summarization":
        def f():
            ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
            out = []
            for r in ds:
                out.append("Summarize the following news article in a few sentences.\n\n"
                           + " ".join(r["article"].split()[:350]))
                if len(out) >= 200:
                    break
            return out
        items = _try(f)
    elif domain == "chat":
        items = _try(lambda: [r["instruction"] for r in load_dataset("tatsu-lab/alpaca", split="train")
                              if not r["input"] and len(r["instruction"]) > 40])
    if not items:
        items = FALLBACK[domain]
    items = list(items)
    rng.shuffle(items)
    return items[:n]


def long_articles(n, seed=0):
    """Long source texts for the variable-workload scenario."""
    def f():
        from datasets import load_dataset
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
        out = []
        for r in ds:
            if len(r["article"].split()) > 900:
                out.append(r["article"])
            if len(out) >= n:
                break
        return out
    items = _try(f)
    if not items:
        base = " ".join(FALLBACK["summarization"])
        items = [(base + " ") * 12 for _ in range(n)]
    return items


def encode_chat(tok, text, max_prompt_tokens=None):
    if max_prompt_tokens is not None:
        ids = tok(text, add_special_tokens=False)["input_ids"][:max_prompt_tokens]
        text = tok.decode(ids)
    msgs = [{"role": "user", "content": text}]
    if getattr(tok, "chat_template", None):
        out = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if isinstance(out, dict) or hasattr(out, "keys"):
            out = out["input_ids"]
        return list(out)
    return tok(text)["input_ids"]


SPEC_BENCH_URL = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
MT_BENCH_CATS = {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}
SPEC_BENCH_TASKS = ["mt_bench", "translation", "summarization", "qa", "math_reasoning", "rag"]


def load_specbench(n, seed=0):
    """Spec-Bench (Xia et al., 2024): six subtasks; the first turn of each question is used.
    The eight MT-Bench categories are pooled into one 'mt_bench' subtask."""
    import json
    import urllib.request
    raw = urllib.request.urlopen(SPEC_BENCH_URL, timeout=60).read().decode("utf-8")
    by = {t: [] for t in SPEC_BENCH_TASKS}
    for line in raw.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cat = "mt_bench" if r["category"] in MT_BENCH_CATS else r["category"]
        if cat in by:
            by[cat].append(r["turns"][0])
    rng = random.Random(seed)
    out = {}
    for t, items in by.items():
        if items:
            rng.shuffle(items)
            out[t] = items[:n]
    missing = [t for t in SPEC_BENCH_TASKS if t not in out]
    if missing:
        print(f"[prompts] Spec-Bench categories not found: {missing}")
    return out


def load_prompt_set(name, n, seed=0):
    if name == "specbench":
        sets = _try(lambda: load_specbench(n, seed))
        if sets:
            return sets
        print("[prompts] falling back to the default prompt set")
    return {d: load_domain(d, n, seed) for d in ["code", "math", "summarization", "chat"]}
