"""Additional supervised generators and cross-domain diagnostics."""
import datetime

from .cases import dump, exact, family


def plain(prompt, gold, cap=512):
    return dict(kind="text", prompt=prompt, gold=gold, cap=cap)


@family("short", "anti_overthink", "train")
def direct(r, b, d):
    a, n = r.randrange(10000, 99999), r.randrange(10, 85)
    return exact(f"Give only the {'quotient rounded down' if b else 'remainder'} of {a} divided by {n}.",
                 a//n if b else a % n, 256)


@family("cpp", "cpp_rust_systems", "train")
def unsigned_byte(r, b, d):
    v = r.randrange(256)
    n = r.randrange(300, 9900)
    return exact(f"With uint8_t x={v}; x {'-=' if b else '+='} {n}; give int(x) in C++17.",
                 (v-n if b else v+n) % 256)


@family("debug", "debugging_rca", "train")
def trace_first(r, b, d):
    runs = [[r.randint(1, 200), r.randint(1, 200)] for _ in range(3+d)]
    logs = [[x, y, x+y] for x, y in runs]
    bad = r.randrange(len(logs))
    logs[bad][-1] += b
    return exact(f"Records [a,b,reported a+b] {logs}. First incorrect zero-based index or null if clean?",
                 bad if b else None)


@family("review", "critical_review", "train")
def claim(r, b, d):
    xs = r.sample(range(3, 500), 4+d)
    bound = max(xs)+1-b
    return exact(f"Review claim: every value in {xs} is strictly below {bound}. "
                 "Return object with valid (boolean) and exceptions (array of offending values).",
                 {"valid": not b, "exceptions": [max(xs)] if b else []})


@family("frontend", "frontend_ts_ui", "train")
def render(r, b, d):
    xs = r.sample(range(5, 400), 4+d)
    k = r.randint(2, 6)
    return exact(f"TypeScript: {xs}.filter((x,i)=>i%2==={b}).map(x=>x*{k}).reverse(). Result?",
                 [x*k for x in xs[b::2]][::-1])


@family("shell", "shell_devops_cli", "train")
def arguments(r, b, d):
    words = r.sample(range(100, 9999), 4+d)
    quote = '"' if b else ''
    return exact(f"In bash with default IFS: v='{' '.join(map(str, words))}'; set -- {quote}$v{quote}. "
                 "Give positional arguments as array of strings.", [" ".join(map(str, words))] if b else list(map(str, words)))


@family("data", "sql_data_analytics", "train")
def grouped(r, b, d):
    rows = [[r.choice("ABC"), r.randint(1, 200)] for _ in range(6+d)]
    op = "max" if b else "min"
    return exact(f"Table t(k,v)={dump(rows)}. SELECT k,{op}(v) FROM t GROUP BY k ORDER BY k. Array of rows?",
                 [[k, (max if b else min)(v for key, v in rows if key == k)] for k in sorted({k for k, _ in rows})])


@family("context", "long_context_needle", "train")
def handover(r, b, d):
    keys = r.sample(range(1000, 9800), 16*d)
    teams = r.sample(range(10000, 99999), len(keys))
    rows = list(zip(keys, teams))
    x, y = keys[:2]
    r.shuffle(rows)
    return exact(f"Directory [unit,team] {dump(rows)}. "
                 f"{'Swap' if b else 'Do not swap'} teams assigned to {x} and {y}. Which team owns {x} now?",
                 teams[b])


@family("planning", "agentic_planner", "train")
def intervals(r, b, d):
    tasks = [(r.randint(1, 20), r.randint(2, 9)) for _ in range(6+d)]
    end = count = 0
    for start, duration in sorted(tasks, key=lambda x: sum(x)):
        if start >= end:
            count += 1
            end = start+duration+b
    return exact(f"Jobs [fixed start,duration] {tasks}. One worker. Need at least {b} time units "
                 "between a finish and next start. Maximum number of jobs?", count, 1024)


@family("policy", "security_audit", "train")
def retention(r, b, d):
    ages = r.sample(range(1, 730), 6+2*d)
    limit = ages[0]
    return exact(f"Retention audit. Ages in days {ages}. Flag ages {'at least' if b else 'strictly above'} "
                 f"{limit}. Give zero-based indices in ascending order.",
                 [i for i, x in enumerate(ages) if x > limit or (b and x == limit)])


@family("facts", "factual_qa", "train")
def quarter(r, b, d):
    date = datetime.date(r.randint(1990, 2099), r.randint(1, 12), r.randint(1, 27))
    n = (date.month-1)//3 + b
    return exact(f"For {date} give the {'next' if b else 'current'} calendar quarter as [year,quarter].",
                 [date.year + n//4, n%4+1])


@family("teaching", "didactic_explainer", "train")
def worked(r, b, d):
    a, z = r.sample(range(20, 600), 2)
    op = "-" if b else "+"
    answer = a-z if b else a+z
    return plain(f"Show {a} {op} {z} as a worked example and its inverse operation as a check. "
                 "Return exactly two lines in the format `a + b = c` or `a - b = c`, with single spaces. "
                 "Start the check line with the result and reuse the second operand.",
                 f"{a} {op} {z} = {answer}\n{answer} {'+' if b else '-'} {z} = {a}")


@family("dialogue", "dialogue_persona", "train")
def register(r, b, d):
    code = r.randint(10000, 99999)
    return plain(f"Reply in a {'formal' if b else 'casual'} tone using only the matching template, "
                 f"without brackets: [Your verification code is/Here's your code:] {code}.",
                 f"{'Your verification code is' if b else 'Here' + chr(39) + 's your code:'} {code}.")


@family("style", "prose_creative", "train")
def verse(r, b, d):
    words = r.sample(["mist", "moon", "lake", "stars", "rain", "snow", "ash", "wind", "dawn", "sky"], 5)
    order = words[::-1] if b else words
    return plain(f"Make a two-line miniature from {words} in {'reverse' if b else 'original'} order. "
                 "Line one has two words, line two has three. Single spaces, no punctuation, lowercase.",
                 " ".join(order[:2])+"\n"+" ".join(order[2:]))


@family("budget", "anti_overthink", "transfer")
def shortcut(r, b, d):
    n = r.randint(500, 3000)
    k = r.randint(2, 30)
    # The long product cancels.
    return exact(f"Let P be the product of integers 1 through {n}. Compute (P+{k})-(P+{k+b}). "
                 "Only the integer.", -b, 256)


@family("policy", "security_audit", "transfer")
def permissions(r, b, d):
    docs = r.sample(range(110, 990), 6+d)
    allow = sorted(docs[:-1])
    deny = sorted(docs[1::2])
    inherited = sorted(docs[-3:])
    want = set(allow) | set(inherited)
    if b:
        want -= set(deny)
    return exact(f"Access review. Documents {docs}. Local grants {allow}, inherited grants {inherited}, "
                 f"local denies {deny}. {'Denies' if b else 'Grants'} win all conflicts. Default deny. "
                 "Return sorted array of effective readable document IDs.", sorted(want))


@family("explanation", "didactic_explainer", "transfer")
def fractions(r, b, d):
    from fractions import Fraction
    x, y, a, z = r.sample(range(2, 17), 4)
    t = Fraction(x, y)
    u = Fraction(a, z)
    result = t-u if b else t+u
    return exact(f"Student combines {x}/{y} {'-' if b else '+'} {a}/{z} by operating separately on "
                 "numerators and denominators. Supply a worked correction as [numerator of first term "
                 "over common denominator, numerator of second term over common denominator, "
                 "common denominator, reduced signed result numerator, positive result denominator]. "
                 "Use the product of the original denominators as common denominator.",
                 [x*z, a*y, y*z, result.numerator, result.denominator])


@family("persona", "dialogue_persona", "transfer")
def speaker(r, b, d):
    old, new, other = r.sample(range(1000, 9900), 3)
    return plain(f"Role-play exercise. Kai holds ticket {old}, Jo holds ticket {other}. "
                 f"Kai: \"My ticket was replaced with {new}.\" Jo: \"Mine stays the same.\" "
                 f"Reply from {'Jo' if b else 'Kai'}'s perspective in the exact format My ticket: NUMBER",
                 f"My ticket: {other if b else new}")
