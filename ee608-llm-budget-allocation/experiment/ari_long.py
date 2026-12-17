"""Resumable five-arm Omni-MATH evaluation for ARI."""

import argparse
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import random
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ARMS = ("single", "self_consistency", "vote", "peer", "supervisor", "targeted", "random_target", "whole_review")
TARGET_ARMS = ("targeted", "random_target", "whole_review")
ROLES = ("algebra", "geometry", "number theory", "combinatorics")
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
SYSTEM = (
    "Solve the competition math problem independently. Return a JSON object "
    'with "answer" first (a concise final answer), "solution" (a short justification), '
    'and optionally "checks" (a list of exact arithmetic expressions to evaluate). '
    "Checks only support integer literals, parentheses and arithmetic. Treat other "
    "candidates as fallible, and do not invent tool results."
)


def arithmetic(expression):
    if not isinstance(expression, str) or len(expression) > 160:
        return "unsupported expression"
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 40:
            return "expression too complex"

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 10**20:
                return Fraction(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = visit(node.operand)
                return -value if isinstance(node.op, ast.USub) else value
            if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
                a, b = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Pow) and (b.denominator != 1 or abs(b) > 12):
                    raise ValueError("exponent out of range")
                result = OPERATORS[type(node.op)](a, int(b) if isinstance(node.op, ast.Pow) else b)
                if max(result.numerator.bit_length(), result.denominator.bit_length()) < 512:
                    return result
            raise ValueError("unsupported arithmetic")

        return str(visit(tree.body))
    except (SyntaxError, ValueError, ArithmeticError):
        return "unsupported arithmetic"


def normalize(value):
    value = str(value).strip()
    value = re.sub(r"^\\boxed\{(.*)\}$", r"\1", value)
    value = re.sub(r"\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{(\d+)\}", r"\1/\2", value)
    value = re.sub(r"\\left|\\right|\$|\s", "", value).rstrip(".")
    try:
        return str(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return value.casefold()


def decode(text):
    try:
        value = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I))
        if isinstance(value, dict):
            return value
    except ValueError:
        pass

    prefix = re.match(r'^\s*\{\s*"answer"\s*:\s*("(?:\\.|[^"\\])*")', text)
    if prefix:
        try:
            return {"answer": json.loads(prefix.group(1)), "solution": text}
        except ValueError:
            pass
    answer = re.search(r"(?im)^\s*(?:final )?answer\s*:\s*(.+)$", text)
    return {"answer": answer.group(1).strip() if answer else "", "solution": text}


def request(host, path, payload=None):
    if payload is None:
        query = Request(host.rstrip("/") + path)
    else:
        query = Request(host.rstrip("/") + path, data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(query, timeout=600) as response:
                result = json.load(response)
                if attempt and path == "/api/chat":
                    result["transport_retries"] = attempt
                return result
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError):
                detail = error.read().decode("utf-8", errors="replace")
                retryable = error.code in (429, 500, 502, 503, 504)
            else:
                detail, retryable = str(error), True
            print(f"Ollama {path}, attempt {attempt + 1}: {detail[:1500]}", flush=True)
            if not retryable or attempt == 2:
                if "repeat limit reached" in detail.lower():
                    raise RepetitionAbort(detail) from error
                raise RuntimeError(f"Ollama {path} failed: {detail}") from error
            time.sleep(2 ** attempt)


class RepetitionAbort(RuntimeError):
    """The inference backend stopped a generation for repeated tokens."""


def vote(candidates):
    keys = [normalize(candidate.get("answer", "")) for candidate in candidates]
    counts = Counter(key for key in keys if key)
    if not counts:
        return ""
    return candidates[keys.index(counts.most_common(1)[0][0])]["answer"]


class Trial:
    def __init__(self, args, arm, problem, backend, shared_prefix=None):
        self.args, self.arm, self.problem, self.backend = args, arm, problem, backend
        self.calls, self.calls_tools = [], []
        self.targets = []
        self.draft_answer = None
        self.shared_prefix = shared_prefix
        self.remaining = args.budget

    def ask(self, model, task, weight, cap, temperature=0.3):
        cap = min(cap, self.remaining // weight)
        if cap < 32:
            raise RuntimeError("output budget exhausted before completing the arm")
        started = time.monotonic()
        result = self.backend(self.args.host, "/api/chat", {
            "model": model, "format": "json", "stream": False,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": self.problem + "\n\n" + task}],
            "think": False, "keep_alive": "5m",
            "options": {"num_predict": cap, "num_ctx": self.args.context, "temperature": temperature,
                        "seed": self.args.seed + len(self.calls)}})
        used = result["eval_count"]
        self.remaining -= weight * used
        self.calls.append({"model": model, "input_tokens": result["prompt_eval_count"],
                           "output_tokens": used, "weight": weight, "seconds": time.monotonic() - started,
                           "load_seconds": result.get("load_duration", 0) / 1e9,
                           "eval_seconds": result.get("eval_duration", 0) / 1e9,
                           "transport_retries": result.get("transport_retries", 0),
                           "finish": result.get("done_reason"), "output_cap": cap})
        candidate = decode(result["message"]["content"])
        checks = candidate.pop("checks", [])
        if self.args.tools and isinstance(checks, list):
            checks = [{"expression": expr, "result": arithmetic(expr)}
                      for expr in checks[:2] if isinstance(expr, str)]
            candidate["verified_arithmetic"] = checks
            self.calls_tools.extend(checks)
        self.calls[-1]["candidate"] = candidate
        return candidate

    def targeted(self, large, small):
        if self.shared_prefix is None:
            draft = self.ask(small, 'Draft one complete solution and put its numbered assertions in a "steps" JSON array of strings.',
                             1, 3000, temperature=0)
            plan = self.ask(
                large, "Identify up to two specific assertions, edge cases, or proof gaps in this draft. "
                'Return a "targets" list of short, distinct verification requests. Return an empty list '
                "if no focused checks are warranted. Do not solve the entire problem again. Draft: "
                + json.dumps(draft, ensure_ascii=False), 7, 600, temperature=0,
            )
            self.shared_prefix = {"calls": self.calls[:], "tools": self.calls_tools[:]}
        else:
            self.calls.extend(self.shared_prefix["calls"])
            self.calls_tools.extend(self.shared_prefix["tools"])
            self.remaining -= sum(call["output_tokens"] * call["weight"] for call in self.calls)
            draft, plan = (call["candidate"] for call in self.calls)
        self.draft_answer = draft.get("answer", "")
        steps = draft.get("steps", [])
        steps = [step[:280] for step in steps if isinstance(step, str)][:12] if isinstance(steps, list) else []
        proposed = plan.get("targets")
        targets = (list(dict.fromkeys(t.strip()[:280] for t in proposed[:6]
                                      if isinstance(t, str) and t.strip()))[:2]
                   if isinstance(proposed, list) else [])
        if self.arm == "random_target" and targets:
            rng = random.Random(hashlib.sha256(self.problem.encode()).digest())
            sampled = rng.sample(steps, min(len(steps), len(targets)))
            targets = (sampled + ["Audit the draft's final inference."] * len(targets))[:len(targets)]
        if self.arm == "whole_review":
            targets = ["Review the full draft and find its most consequential error."] * len(targets)
        self.targets = targets
        reviews = [self.ask(
            small, 'Audit the assigned scope. In "verdict", use supported, refuted, or unresolved. '
            'In "evidence", quote the disputed claim and provide a counterexample or corrected derivation if needed. '
            f"Target: {target}. Draft: {json.dumps(draft, ensure_ascii=False)}", 1, 1200,
        ) for target in targets]
        if not reviews:
            return draft.get("answer", "")
        return self.ask(
            large, "Use the focused reviews to adjudicate and repair the draft. Keep the original answer "
            "if the reviews do not undermine it. "
            + json.dumps({"draft": draft, "targets": targets, "reviews": reviews}, ensure_ascii=False), 7, 2000,
        ).get("answer", "")

    def run(self):
        large, small = self.args.large, self.args.small
        budget = self.args.budget
        if self.arm in TARGET_ARMS:
            return self.targeted(large, small)
        if self.arm == "single":
            return self.ask(large, "Solve directly.", 7, budget // 7).get("answer", "")
        if self.arm == "self_consistency":
            return vote([self.ask(large, "Make an independent solution attempt.", 7, budget // 21)
                         for _ in range(3)])
        supervisor = self.arm == "supervisor"
        roles = ROLES[:3]
        if supervisor:
            plan = self.ask(large, f"Choose three specialist roles from {ROLES}. "
                            'Put a list of roles in the "roles" field.', 7, 96)
            proposed = plan.get("roles", [])
            if isinstance(proposed, list):
                roles = tuple(dict.fromkeys([role for role in proposed if role in ROLES] + list(ROLES)))[:3]
        reserve = 7 * 512 if supervisor else 0
        solve_cap = min(4000, (self.remaining - reserve) // (6 if self.arm == "peer" else 3))
        candidates = [self.ask(small, f"Use the perspective of a {role} specialist.", 1, solve_cap)
                      for role in roles]
        if self.arm == "peer":
            revised = []
            for i, candidate in enumerate(candidates):
                peer = candidates[(i + 1) % len(candidates)]
                revised.append(self.ask(small, "Review these two attempts and return a corrected candidate. "
                                        + json.dumps([candidate, peer], ensure_ascii=False), 1, solve_cap))
            return vote(revised)
        if supervisor:
            return self.ask(large, "Compare the following independent attempts and arithmetic checks. "
                            "Select or correct the strongest answer. "
                            + json.dumps(candidates, ensure_ascii=False), 7, 512).get("answer", "")
        return vote(candidates)


def read_data(path):
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            problem = row["problem"].strip()
            key = hashlib.sha256(" ".join(problem.split()).casefold().encode()).hexdigest()
            records.setdefault(key, {"id": key, "problem": problem, "answer": row["answer"],
                                     "domain": row.get("domain"), "difficulty": row.get("difficulty")})
    return [records[key] for key in sorted(records)]


def summarize(rows):
    groups = {}
    for arm in sorted({row["arm"] for row in rows}):
        group = [row for row in rows if row["arm"] == arm]
        calls = [call for row in group for call in row["calls"]]
        correct = sum(row["correct"] for row in group)
        tokens = sum(call["input_tokens"] + call["output_tokens"] for call in calls)
        groups[arm] = {
            "items": len(group), "correct": correct, "accuracy": correct / len(group),
            "tokens": tokens, "tokens_per_correct": tokens / correct if correct else None,
            "weighted_output": sum(call["weight"] * call["output_tokens"] for call in calls),
            "wall_seconds": sum(call["seconds"] for call in calls),
            "decode_seconds": sum(call["eval_seconds"] for call in calls),
            "tool_calls": sum(len(row["tools"]) for row in group),
            "empty_answers": sum(not row["prediction"] for row in group),
            "wrong_to_right": sum(row.get("draft_correct") is False and row["correct"] for row in group),
            "right_to_wrong": sum(row.get("draft_correct") is True and not row["correct"] for row in group),
            "repeat_aborts": sum(bool(row.get("inference_error")) for row in group),
            "transport_retries": sum(call.get("transport_retries", 0) for call in calls),
            "token_count_complete_items": sum(
                not row.get("inference_error") and not any(call.get("transport_retries") for call in row["calls"])
                for row in group
            ),
        }
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # *don't change values commited by Ram manually
    p.add_argument("--dataset", type=Path, default=Path("data/omni-math.jsonl"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    # *don't change values commited by Ram manually
    p.add_argument("--large", default="qwen3.5:27b")
    p.add_argument("--small", default="qwen3.5:4b")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--limit", type=int)
    # *don't change values commited by Ram manually
    p.add_argument("--budget", type=int, default=8400)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tools", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    if a.budget < 5000 or (a.limit is not None and a.limit < 1):
        p.error("budget must be at least 5000 and limit positive")
    models = {row["name"]: row["digest"] for row in request(a.host, "/api/tags")["models"]}
    required = set()
    if set(a.arms) & {"single", "self_consistency", "supervisor", *TARGET_ARMS}:
        required.add(a.large)
    if set(a.arms) & {"vote", "peer", "supervisor", *TARGET_ARMS}:
        required.add(a.small)
    if required - models.keys():
        p.error(f"runtime is missing {', '.join(sorted(required - models.keys()))}")
    records = [row for row in read_data(a.dataset)
               if (int(row["id"][:8], 16) % 5 == 0) == (a.split == "dev")][:a.limit]
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = {**{key: value for key, value in vars(a).items() if key not in ("dataset", "output")},
                "dataset_sha256": hashlib.sha256(a.dataset.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "model_digests": {name: models[name] for name in sorted(required)}, "items": len(records),
                "scoring": "normalized exact and numeric equivalence"}
    metadata = a.output / "manifest.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != manifest:
        p.error("output directory already holds a different configuration")
    metadata.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    checkpoint = a.output / "results.jsonl"
    rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()] if checkpoint.exists() else []
    seen = {(row["id"], row["arm"]) for row in rows}
    shared_prefixes = {row["id"]: row["shared_prefix"] for row in rows if "shared_prefix" in row}
    with checkpoint.open("a", encoding="utf-8") as stream:
        for arm in a.arms:
            for item in records:
                if (item["id"], arm) in seen:
                    continue
                trial = Trial(a, arm, item["problem"], request, shared_prefixes.get(item["id"]))
                inference_error = None
                try:
                    prediction = trial.run()
                except RepetitionAbort as error:
                    prediction, inference_error = "", str(error)
                row = {"id": item["id"], "domain": item["domain"], "difficulty": item["difficulty"],
                       "arm": arm, "prediction": prediction,
                       "correct": bool(prediction) and normalize(prediction) == normalize(item["answer"]),
                       "calls": trial.calls, "tools": trial.calls_tools, "targets": trial.targets}
                if inference_error:
                    row["inference_error"] = inference_error
                if trial.draft_answer is not None:
                    row["draft_correct"] = bool(trial.draft_answer) and normalize(trial.draft_answer) == normalize(item["answer"])
                    row["shared_prefix"] = trial.shared_prefix
                    shared_prefixes[item["id"]] = trial.shared_prefix
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
                stream.flush()
                if len(rows) <= 5 or len(rows) % 20 == 0:
                    print(f"{len(rows)}/{len(records) * len(a.arms)} complete ({arm})", flush=True)
    summary = summarize(rows)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
