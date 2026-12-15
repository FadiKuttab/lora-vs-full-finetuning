"""Run offline checks on the benchmark, paper and notebook with standard Python."""
import ast
import csv
import json
import re
import sys
import tempfile
from pathlib import Path

from consolidate import RANKS, main, validate

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with (ROOT / "results" / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_notebook():
    nb = json.loads((ROOT / "notebooks/experiments.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    definitions = []
    config = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        if code.startswith("%pip "):
            continue
        compile(code, cell["id"], "exec")
        for node in ast.parse(code).body:
            if isinstance(node, ast.FunctionDef):
                definitions.append(node.name)
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
                if key in ("seed", "rates", "RUN_BENCHMARK"):
                    config[key] = ast.literal_eval(node.value)
    for name in ("build", "evaluate", "step", "run_experiment"):
        assert definitions.count(name) == 1, name
    assert config["seed"] == 42 and config["RUN_BENCHMARK"] is False
    return config["rates"]


def check_tables():
    rates = check_notebook()
    rows, history = load("summary.csv"), load("epochs.csv")
    assert [r["method"] for r in rows] == list(RANKS)
    assert len(history) == 15
    paper = (ROOT / "paper/report.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for doc, root in [(paper, ROOT / "paper"), (readme, ROOT)]:
        for path in re.findall(r"\]\(([^)]+)\)", doc):
            if not path.startswith("https://"):
                assert (root / path).exists(), path
    for row in rows:
        key = row["method"]
        epochs = [e for e in history if e["method"] == key]
        assert validate(key, row, epochs) == int(row["correct"])
        assert rates[key] == float(row["learning_rate"]) and row["gpu"] == "Tesla T4"
        rank = RANKS[key]
        assert int(row["rank"] or 0) == rank and int(row["alpha"] or 0) == 2*rank
        method = {"full": "Full fine-tuning", "frozen": "Head only"}.get(key, f"LoRA, rank {rank}")
        params = f"{int(row['trainable_parameters']):,}"
        scores = f"{float(row['test_accuracy']):.2%} | {float(row['test_macro_f1']):.2%}"
        costs = f"{float(row['training_time_seconds']):.2f} | {float(row['peak_gpu_memory_MiB']):,.2f}"
        assert f"| {method} | {params} | {int(row['correct']):,} | {scores} |" in paper
        assert f"| {method} | {costs} | {float(row['trainable_weights_MiB']):.2f} |" in paper
        label = method.replace(",", "").replace("Head only", "Frozen encoder")
        assert f"| {label} | {scores} | {params} | {costs} |" in readme
    print("Verified five configurations, 15 epochs, paper tables, README links and notebook syntax.")


def check_archive(archive):
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "export"
        main(archive, out)
        for f in out.rglob("*"):
            if f.is_file():
                assert f.read_bytes() == (ROOT / "results" / f.relative_to(out)).read_bytes(), f
    print("Rebuilt tables and class charts match the original archive byte for byte.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run checks without Python optimization.")
    check_tables()
    if len(sys.argv) > 1:
        check_archive(sys.argv[1])
