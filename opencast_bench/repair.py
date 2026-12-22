"""A small, closed arithmetic pipeline with read/patch operations and held-out tests."""
from .cases import dump, strict_json


def value(expr, x):
    mul, bias, divisor = expr
    return (mul*x+bias)//divisor


def repair(r, b, d, turns, size):
    n = (turns-2)//2
    names = [f"m{key}.py" for key in r.sample(range(1000, 9999), n)]
    files = {}
    for name in names:
        # Keep distinct behavior on the visible test suite. Exclude duplicate semantics.
        samples = r.sample(range(-10, 25), 3)
        options = []
        signatures = set()
        while len(options) < 3+d:
            expr = [r.randint(2, 8), r.randint(-12, 12), r.randint(2, 7)]
            sig = tuple(value(expr, x) for x in samples)
            if sig not in signatures:
                options.append(expr)
                signatures.add(sig)
        expected = r.randrange(1, len(options))
        files[name] = dict(options=options, expected=expected, samples=samples,
                           tests=r.sample([x for x in range(-60, 61) if x not in samples], 10))
    if b:
        m = files[names[-1]]
        m["expected"] = 1 + m["expected"] % (len(m["options"])-1)
    return dict(kind="repair", files=files, turns=turns, cap=1024, order=names,
                prompt="Repair the modules in dependency order. A module takes an integer x and returns "
                "(mul*x+bias)//divisor with Python floor division. Each module initially uses candidate 0. "
                f"Build order: {dump(names)}. Your actions are JSON objects. First send "
                '{"read":"filename"} for the earliest broken module, then {"patch":i} to pick a replacement '
                "by zero-based index based on its examples. Each read is consumed by one patch. "
                "All visible and hidden tests must pass. A rollback may invalidate a previous repair. "
                'If all modules are fixed send {"verify":true} on remaining turns. One action per turn.')


class RepairEpisode:
    def __init__(self, case):
        self.case = case
        self.i = 0
        self.fixed = []
        self.open_file = None
        self.fault = False
        self.receipt = "Start."

    def next(self):
        c = self.case
        is_rebase = self.i == 2*(len(c["order"])//2)
        self.fault = False
        if is_rebase and self.fixed:
            self.fault = True
            name = self.fixed.pop()
            self.open_file = None
            self.receipt += f" A rebase restored {name} to candidate 0. Pending reads expired."
        header = (c["prompt"] + "\n" if not self.i else "") + f"Turn {self.i+1}/{c['turns']}. "
        if self.open_file:
            target = {"patch": c["files"][self.open_file]["expected"]}
        elif len(self.fixed) == len(c["order"]):
            target = {"verify": True}
        else:
            target = {"read": c["order"][len(self.fixed)]}
        return header + self.receipt, target

    def commit(self, text):
        try:
            action = strict_json(text)
        except (ValueError, RecursionError):
            action = None
        self.i += 1
        self.receipt = "Invalid action. No change."
        f = self.open_file
        self.open_file = None
        if not isinstance(action, dict) or len(action) != 1:
            return
        if f:
            i = action.get("patch")
            module = self.case["files"][f]
            if type(i) is not int or not 0 <= i < len(module["options"]):
                return
            actual = module["options"][i]
            ref = module["options"][module["expected"]]
            for group in ("samples", "tests"):
                if not all(value(actual, x) == value(ref, x) for x in module[group]):
                    self.receipt = f"{f} failed {group}. Read it again."
                    return
            self.fixed.append(f)
            self.receipt = f"{f} committed."
        elif len(self.fixed) == len(self.case["order"]):
            if action.get("verify") is True:
                self.receipt = "All tests passed."
        elif action.get("read") == self.case["order"][len(self.fixed)]:
            self.open_file = action["read"]
            module = self.case["files"][self.open_file]
            ref = module["options"][module["expected"]]
            tests = [[x, value(ref, x)] for x in module["samples"]]
            self.receipt = (f"{self.open_file}: candidates [mul,bias,divisor] {dump(module['options'])}. "
                            f"Required [input,output] {dump(tests)}. Select a patch.")

    def completion(self):
        return len(self.fixed)/len(self.case["order"])
