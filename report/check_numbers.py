"""Checks that a rewrite of the report changed no number.
Every number in the new PDF must appear in the old PDF, or match a value in report/*.json or in the machine
cards results/machines/*.json after rounding.
It also counts em dashes in the new PDF's text.

Usage: python report/check_numbers.py <old.pdf> <new.pdf>
Needs pypdf (uv run --no-project --with pypdf python report/check_numbers.py ...).
Limits: it compares sets, so a number moved to another sentence, or swapped with another number of the old report,
is not caught; and figure, table and section numbers are numbers too, so a renumbering shows up as exceptions."""
import glob, json, os, re, sys

from pypdf import PdfReader

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def text(path):
    return "\n".join(p.extract_text() for p in PdfReader(path).pages)


def numbers(t):
    return [m.group().replace(",", "") for m in NUM.finditer(t)]


def json_values():
    vals = set()
    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            vals.add(float(x))
        elif isinstance(x, str):
            vals.update(float(n) for n in numbers(x))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k); walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for f in glob.glob(os.path.join(HERE, "*.json")) + glob.glob(os.path.join(HERE, "..", "results", "machines", "*.json")):
        walk(json.load(open(f)))
    return vals


def in_json(n, vals):
    """n as printed matches some json value at a usual scale (ms, us, %, MB, Gb/s), rounded to n's decimals"""
    d = len(n.split(".")[1]) if "." in n else 0
    x = float(n)
    for v in vals:
        for s in (1, 1e3, 1e6, 1e-3, 1e-6, 1e-9, 100, 8e-9, 1e-12):
            if round(v * s, d) == x:
                return True
    return False


def main(old, new):
    told, tnew = text(old), text(new)
    have = set(numbers(told))
    vals = json_values()
    miss = sorted({n for n in numbers(tnew) if n not in have}, key=float)
    exc = [n for n in miss if not in_json(n, vals)]
    print(f"numbers in new PDF: {len(numbers(tnew))} ({len(set(numbers(tnew)))} distinct); "
          f"not in old PDF: {len(miss)}; of those, not in report/*.json or the machine cards: {len(exc)}")
    for n in miss:
        where = [m.start() for m in re.finditer(r"(?<![\d.,])" + re.escape(n) + r"(?![\d]|[.,]\d)", tnew.replace(",", ""))]
        ctx = tnew.replace(",", "")[max(0, where[0] - 50):where[0] + 30].replace("\n", " ") if where else ""
        print(f"  {'EXCEPTION ' if n in exc else 'json      '}{n:>12}  ...{ctx}...")
    print("em dashes in new PDF:", tnew.count("—"))
    return 1 if exc else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
