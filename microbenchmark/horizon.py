"""Stateful episodes. The simulator scores actions against the state the model actually reached."""
from .repair import repair
from .cases import dump, exact, strict_json


def order(r, b, d, turns, size):
    """Dependency graph with a transient outage and downstream invalidation."""
    n = turns-2
    ids = r.sample(range(100, 999), n)
    graph = {}
    for i, job in enumerate(ids):
        parents = ids[:i]
        count = min(i, r.randint(1, d+1)) if i >= 2 else 0
        graph[job] = sorted(r.sample(parents, count))
    priority = r.sample(ids, n)
    # Reserve two rounds for a timeout and a rollback followed by replay.
    return dict(kind="release", graph={str(k): v for k, v in graph.items()}, priority=priority,
                reverse=bool(b), turns=turns, cap=768,
                prompt="You are running a build over multiple turns. Remember this DAG and all receipts. "
                f"Job -> required parents: {dump(graph)}. Priority list: {priority}. "
                f"At each turn submit the {'last' if b else 'first'} ready unfinished job in that list. "
                "All parents must be committed. A timeout commits nothing. An explicit rollback removes "
                "the indicated commit. Re-evaluate the ready set after each receipt. "
                "Return only the integer job ID as JSON each turn. No explanation.")


def ledger(r, b, d, turns, size):
    keys = r.sample(range(100, 990), 3+d)
    balances = {str(k): r.randint(20, 90) for k in keys}
    ops = []
    for i in range(turns):
        src, dst = r.sample(keys, 2)
        amount = r.randrange(4, 25)
        ops.append([src, dst, amount])
    ops[0][2] = balances[str(ops[0][0])] - 10
    return dict(kind="ledger", initial=balances, reserve=10+b, ops=ops, turns=turns, cap=768,
                prompt=f"Process transfers in order. Initial balances {dump(balances)}. "
                f"Transfer only if source retains at least {10+b} credits afterwards. "
                "Rejected transfers change nothing. Later cancellations undo only the indicated successful "
                "transfer exactly once, even if this would breach the reserve. Do not replay intervening transfers. "
                "The bank processes events independently of your answers. Each turn return only a JSON array "
                "of ALL post-event balances ordered by ascending numeric account ID. Remember all state.")


def queue(r, b, d, turns, size):
    """Independent training environment with arrivals, cancellations and persistent backlog."""
    labels = r.sample(range(10000, 99999), turns*2+2)
    jobs = [[label, r.randint(1, 25)] for label in labels]
    return dict(kind="queue", jobs=jobs, turns=turns, cap=512, reverse=bool(b),
                prompt="Maintain a persistent pending queue. Add arrivals [id,cost] and remove cancelled IDs. "
                f"Dispatch the pending job of {'highest' if b else 'lowest'} cost, breaking ties by smallest ID. "
                "Only a dispatched job leaves the queue in addition to cancellations. "
                "Return its integer ID as JSON each turn.")


def records(r, b, d, turns, size, full):
    n = size or (32*d if full else 512*d)
    ids = r.sample(range(100000, 999999), n)
    target = r.sample(ids, min(n, 4+d))
    rows = []
    expected = {}
    for key in ids:
        value, correction = r.sample(range(10, 990), 2)
        rev = r.randint(2, 8)
        rows.extend([[key, rev-1, value], [key, rev, correction], [key, rev+1, value+1]])
        expected[key] = correction if b else value+1
    r.shuffle(rows)
    keys = sorted(ids) if full else target
    mode = "penultimate" if b else "latest"
    request = "all IDs in increasing numeric order" if full else f"these IDs in this exact order {target}"
    case = exact(f"Audit unordered records [id,revision,amount]. Return the {mode} amount by revision "
                 f"for {request}. Return only an array of integer amounts, no IDs.\n"
                 + "\n".join(dump(row) for row in rows),
                 [expected[k] for k in keys], max(4096, n*12) if full else 1024)
    case.update(records=n, kind="batch" if full else "retrieval")
    return case


LONG = {
    "repair": ("module_repair", "debugging_rca", repair),
    "release": ("build_dag", "agentic_planner", order),
    "ledger": ("reconciliation", "long_context_needle", ledger),
    "retrieval": ("long_input", "source_grounded", lambda *a: records(*a, False)),
    "batch": ("long_output", "structured_format", lambda *a: records(*a, True)),
}
TRAIN_LONG = {"queue": ("dispatch_queue", "agentic_planner", queue)}


class Episode:
    """One mutable instance per rollout. The reference answer is never appended to the conversation."""
    def __init__(self, case):
        self.case = case
        self.i = 0
        self.done = []
        self.pending = {}
        self.balances = dict(case.get("initial", {}))
        self.applied = {}
        self.receipt = "Start."
        self.fault = False
        self._pending_fault = False

    def next(self):
        c, i = self.case, self.i
        self.fault = self._pending_fault
        self._pending_fault = False
        header = (c["prompt"] + "\n" if not i else "") + f"Turn {i+1}/{c['turns']}. "
        if c["kind"] == "release":
            msg = self.receipt
            if i == 2*c["turns"]//3 and self.done:
                # The last commit cannot have any committed descendants.
                msg += f" Rollback job {self.done.pop()} now."
                self.fault = True
            ready = [j for j in c["priority"] if j not in self.done
                     and all(p in self.done for p in c["graph"][str(j)])]
            self.valid = ready
            return header + msg + " Next job?", ready[-1 if c["reverse"] else 0]
        if c["kind"] == "queue":
            new = c["jobs"][:4] if not i else c["jobs"][2*i+2:2*i+4]
            self.pending.update(new)
            msg = self.receipt + f" Arrivals {new}."
            if i and i % 4 == 0:
                cancel = min(self.pending)
                del self.pending[cancel]
                msg += f" Cancel {cancel}."
                self.fault = True
            sign = -1 if c["reverse"] else 1
            return header + msg, min(self.pending, key=lambda x: (sign*self.pending[x], x))
        msg = ""
        if i and i % 5 == 0 and self.applied:
            old = min(self.applied)
            a, z, value = self.applied.pop(old)
            self.balances[a] += value
            self.balances[z] -= value
            msg = f"First cancel transfer from turn {old}. "
            self.fault = True
        src, dst, amount = c["ops"][i]
        a, z = str(src), str(dst)
        if self.balances[a] - amount >= c["reserve"]:
            self.balances[a] -= amount
            self.balances[z] += amount
            self.applied[i+1] = (a, z, amount)
        return header + msg + f"Transfer {amount} from {a} to {z}.", [
            self.balances[k] for k in sorted(self.balances, key=int)]

    def commit(self, text):
        try:
            job = strict_json(text)
        except (ValueError, RecursionError):
            job = None
        if type(job) is not int:
            job = None
        if self.case["kind"] == "release":
            if self.i == self.case["turns"]//3:
                self.receipt = "Timeout, nothing committed."
            elif job in self.valid:
                self.done.append(job)
                self.receipt = f"Committed {job}."
            else:
                self.receipt = "Rejected, no state change."
        elif self.case["kind"] == "queue":
            if job in self.pending:
                del self.pending[job]
                self.receipt = f"Dispatched {job}."
            else:
                self.receipt = "Rejected."
        self.i += 1
        if self.case["kind"] == "release" and self.i == self.case["turns"]//3+1:
            self._pending_fault = True

    def completion(self):
        if self.case["kind"] == "release":
            return len(self.done)/len(self.case["graph"])
        return None
