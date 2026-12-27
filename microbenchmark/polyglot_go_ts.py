"""Polyglot Go (`go test -race`) and TypeScript (Node 22 native `.ts`) tasks.

Registers 4 core families (8 tasks) in `extreme` and 4 disjoint mirror families (8 tasks)
in `extreme_cal`.
"""
from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case["category"] = category
            case["tier"] = "core"
            case["language"] = language
            case["cap"] = DEFAULT_CAP
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# Go Family 1: Keyed Singleflight+Pool & Distributed Lease/Fencing Manager
# =====================================================================

def _go_singleflight_pool_case(cal=False):
    # Upgraded v3.1: Deadlock-Free Work-Stealing Fork-Join Pool (bounded fixed workers + nested Await!)
    typ = "CalForkJoinPool" if cal else "ForkJoinPool"
    fut = "CalFuture" if cal else "Future"
    prompt = (
        f"Write Go (`package bench`, tested with `go test -race -count=1`) implementing a **deadlock-free work-stealing Fork-Join Task Pool** "
        f"`type {typ} struct` and `type {fut} struct` with a **strictly fixed number of worker goroutines**.\n"
        "Required exported API:\n"
        f"- `func New{typ}(workers int) *{typ}` (if `workers <= 0`, treat as 1; spawns EXACTLY `workers` worker goroutines).\n"
        f"- `func (p *{typ}) Submit(ctx context.Context, fn func(context.Context, *{typ}) (int, error)) *{fut}`:\n"
        "  - Submits `fn` to run on the pool (if `p.Close()` was already called, returns an already-completed future with a non-nil error without panicking).\n"
        f"- `func (f *{fut}) Await(ctx context.Context) (int, error)`:\n"
        "  - **DEADLOCK-FREE COOPERATIVE WORK-STEALING (Critical Invariant!):** A task running on a pool worker WILL recursively call `p.Submit(...)` to fork child tasks and call `child.Await(ctx)` (e.g., recursive Fibonacci / divide-and-conquer spawning up to 287 nested tasks running on ONLY `workers = 2` goroutines!).\n"
        "  - A naive fixed worker pool deadlocks immediately at depth 2 because both workers block waiting for queued children!\n"
        "  - You MUST NOT spawn unbounded extra goroutines (goroutine count is strictly asserted `<= base + workers + 8`!). Instead, whenever `Await(ctx)` waits for an unfinished future, it MUST **cooperatively pop/steal and execute pending tasks** from the pool's queue until `f` finishes (or `ctx.Done()` fires)! When no pending task is currently available yet `f` is still running on another worker, sleep/wait cleanly (no busy-spin!) until either `f` completes, a new task is enqueued, or `ctx` cancels.\n"
        "  - Multiple callers may call `f.Await(ctx)` concurrently (even after completion) and MUST all observe the same `(val, err)` (unless their own `ctx` cancels first, in which case return `(0, ctx.Err())` without aborting `f` for other waiters!).\n"
        "  - **Panic isolation:** If `fn` panics, recover cleanly, store a non-nil error containing `\"panic\"` in the future, and never crash or wedge the worker.\n"
        f"- `func (p *{typ}) Close()`: idempotent; stops all worker goroutines cleanly after pending work completes or is drained, with zero goroutine leaks.\n"
        "- Zero data races under `go test -race`.\n"
        "Do NOT import `os`, `syscall`, `net`, or `unsafe`. Return ONLY Go code (`package bench`)."
    )
    harness = f'''package bench

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func Test{typ}(t *testing.T) {{
	passed, total := 0, 7
	errMsg := ""
	check := func(c bool, name string) {{
		if c {{
			passed++
		}} else if errMsg == "" {{
			errMsg = name
		}}
	}}

	// 1. Deep recursive binary fork-join (depth 7 = 127 nested tasks!) on ONLY 2 workers without deadlocking OR spawning goroutines!
	{{
		runtime.GC()
		time.Sleep(15 * time.Millisecond)
		baseG := runtime.NumGoroutine()
		p := New{typ}(2)
		var peakG int32
		var fib func(ctx context.Context, pool *{typ}, n int) (int, error)
		fib = func(ctx context.Context, pool *{typ}, n int) (int, error) {{
			g := int32(runtime.NumGoroutine())
			for {{
				old := atomic.LoadInt32(&peakG)
				if g <= old || atomic.CompareAndSwapInt32(&peakG, old, g) {{
					break
				}}
			}}
			if n <= 1 {{
				return n, nil
			}}
			f1 := pool.Submit(ctx, func(c context.Context, pl *{typ}) (int, error) {{ return fib(c, pl, n-1) }})
			f2 := pool.Submit(ctx, func(c context.Context, pl *{typ}) (int, error) {{ return fib(c, pl, n-2) }})
			v1, e1 := f1.Await(ctx)
			if e1 != nil {{
				return 0, e1
			}}
			v2, e2 := f2.Await(ctx)
			if e2 != nil {{
				return 0, e2
			}}
			return v1 + v2, nil
		}}
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		fut := p.Submit(ctx, func(c context.Context, pl *{typ}) (int, error) {{ return fib(c, pl, 11) }}) // fib(11)=89, 287 tasks!
		val, err := fut.Await(ctx)
		p.Close()
		check(err == nil && val == 89 && int(atomic.LoadInt32(&peakG)) <= baseG+12,
			fmt.Sprintf("recursive_fork_join_val=%d_err=%v_peakG=%d_baseG=%d", val, err, peakG, baseG))
	}}

	// 2. Even workers=1 MUST complete depth-6 nested fork-join cleanly via cooperative stealing!
	{{
		p := New{typ}(1)
		var sumRange func(ctx context.Context, pl *{typ}, lo, hi int) (int, error)
		sumRange = func(ctx context.Context, pl *{typ}, lo, hi int) (int, error) {{
			if lo == hi {{
				return lo, nil
			}}
			mid := (lo + hi) / 2
			l := pl.Submit(ctx, func(c context.Context, x *{typ}) (int, error) {{ return sumRange(c, x, lo, mid) }})
			r := pl.Submit(ctx, func(c context.Context, x *{typ}) (int, error) {{ return sumRange(c, x, mid+1, hi) }})
			a, e1 := l.Await(ctx)
			if e1 != nil {{ return 0, e1 }}
			b, e2 := r.Await(ctx)
			if e2 != nil {{ return 0, e2 }}
			return a + b, nil
		}}
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		v, err := p.Submit(ctx, func(c context.Context, x *{typ}) (int, error) {{ return sumRange(c, x, 1, 64) }}).Await(ctx)
		p.Close()
		check(err == nil && v == 2080, fmt.Sprintf("single_worker_fork_join=%d_%v", v, err))
	}}

	// 3. Multiple concurrent Await callers on same Future observe identical result (incl. after completion)
	{{
		p := New{typ}(2)
		var calls int32
		f := p.Submit(context.Background(), func(c context.Context, _ *{typ}) (int, error) {{
			atomic.AddInt32(&calls, 1)
			time.Sleep(25 * time.Millisecond)
			return 4242, nil
		}})
		var wg sync.WaitGroup
		const N = 8
		res := make([]int, N)
		errs := make([]error, N)
		for i := 0; i < N; i++ {{
			wg.Add(1)
			go func(idx int) {{
				defer wg.Done()
				res[idx], errs[idx] = f.Await(context.Background())
			}}(i)
		}}
		wg.Wait()
		vLate, eLate := f.Await(context.Background())
		p.Close()
		ok := atomic.LoadInt32(&calls) == 1 && eLate == nil && vLate == 4242
		for i := 0; i < N; i++ {{
			ok = ok && errs[i] == nil && res[i] == 4242
		}}
		check(ok, "multi_await_idempotent")
	}}

	// 4. Caller Await ctx cancel returns ctx.Err() promptly without breaking Future for other waiters
	{{
		p := New{typ}(2)
		started := make(chan struct{{}})
		gate := make(chan struct{{}})
		f := p.Submit(context.Background(), func(c context.Context, _ *{typ}) (int, error) {{
			close(started)
			<-gate
			return 99, nil
		}})
		<-started
		ctxShort, cancelShort := context.WithTimeout(context.Background(), 25*time.Millisecond)
		defer cancelShort()
		_, errShort := f.Await(ctxShort)
		close(gate)
		valOk, errOk := f.Await(context.Background())
		p.Close()
		check(errors.Is(errShort, context.DeadlineExceeded) && errOk == nil && valOk == 99, "await_ctx_cancel_isolated")
	}}

	// 5. Panic isolation inside nested child task returns error containing "panic" and leaves pool usable
	{{
		p := New{typ}(2)
		fBad := p.Submit(context.Background(), func(c context.Context, pl *{typ}) (int, error) {{
			ch := pl.Submit(c, func(c2 context.Context, _ *{typ}) (int, error) {{
				panic("boom-child")
			}})
			return ch.Await(c)
		}})
		_, errBad := fBad.Await(context.Background())
		vGood, errGood := p.Submit(context.Background(), func(c context.Context, _ *{typ}) (int, error) {{
			return 777, nil
		}}).Await(context.Background())
		p.Close()
		check(errBad != nil && strings.Contains(strings.ToLower(errBad.Error()), "panic") && errGood == nil && vGood == 777, "panic_isolation")
	}}

	// 6. Close() is idempotent, rejects subsequent Submit cleanly, and leaks zero goroutines
	{{
		runtime.GC()
		time.Sleep(15 * time.Millisecond)
		baseG := runtime.NumGoroutine()
		p := New{typ}(4)
		var wg sync.WaitGroup
		for i := 0; i < 16; i++ {{
			wg.Add(1)
			n := i
			go func() {{
				defer wg.Done()
				_, _ = p.Submit(context.Background(), func(c context.Context, _ *{typ}) (int, error) {{
					return n * n, nil
				}}).Await(context.Background())
			}}()
		}}
		wg.Wait()
		p.Close()
		p.Close()
		_, errAfter := p.Submit(context.Background(), func(c context.Context, _ *{typ}) (int, error) {{ return 1, nil }}).Await(context.Background())
		time.Sleep(30 * time.Millisecond)
		endG := runtime.NumGoroutine()
		check(errAfter != nil && endG <= baseG+4, fmt.Sprintf("close_no_leak_err=%v_base=%d_end=%d", errAfter, baseG, endG))
	}}

	// 7. Heavy concurrent external Submit + nested fork-join stress under -race
	{{
		p := New{typ}(3)
		var wg sync.WaitGroup
		var bad int32
		for w := 0; w < 10; w++ {{
			wg.Add(1)
			seed := w + 1
			go func() {{
				defer wg.Done()
				f := p.Submit(context.Background(), func(c context.Context, pl *{typ}) (int, error) {{
					a := pl.Submit(c, func(c2 context.Context, pl2 *{typ}) (int, error) {{
						x := pl2.Submit(c2, func(context.Context, *{typ}) (int, error) {{ return seed * 2, nil }})
						return x.Await(c2)
					}})
					b := pl.Submit(c, func(context.Context, *{typ}) (int, error) {{ return seed * 3, nil }})
					va, e1 := a.Await(c)
					vb, e2 := b.Await(c)
					if e1 != nil || e2 != nil {{ return 0, errors.New("child err") }}
					return va + vb, nil
				}})
				v, err := f.Await(context.Background())
				if err != nil || v != seed*5 {{
					atomic.AddInt32(&bad, 1)
				}}
			}}()
		}}
		wg.Wait()
		p.Close()
		check(atomic.LoadInt32(&bad) == 0, "concurrent_nested_stress")
	}}

	fmt.Printf("{{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":%d,\\"error\\":\\"%s\\"}}\\n", passed == total, passed, total, errMsg)
	if passed != total {{
		t.Fatalf("failed: %s (%d/%d)", errMsg, passed, total)
	}}
}}
'''
    return dict(kind="go_exec", prompt=prompt, gold=typ, spec={"harness": harness, "total_tests": 7, "race": True})


def _go_lease_fencing_case(cal=False):
    typ = "CalLeaseMgr" if cal else "LeaseMgr"
    prompt = (
        f"Write Go (`package bench`, tested with `go test -race -count=1`) implementing a thread-safe "
        f"distributed Lease & Monotonic Fencing-Token Manager `type {typ} struct` using a deterministic injected clock `now func() int64` (milliseconds).\n"
        "Required exported types & methods:\n"
        "- `type Lease struct { Resource string; Owner string; Token uint64; ExpiresAt int64 }`\n"
        "- `type WatchEvent struct { Kind string; Resource string; Owner string; Token uint64; Value int64 }` (`Kind` is one of `\"acquire\"`, `\"renew\"`, `\"release\"`, `\"write\"`).\n"
        f"- `func New{typ}(now func() int64) *{typ}`\n"
        f"- `func (m *{typ}) Acquire(resource, owner string, ttlMs int64) (Lease, bool)`: "
        "succeeds iff `ttlMs > 0` AND no non-expired lease exists for `resource` (a lease is expired when `now() >= lease.ExpiresAt`). "
        "Each successful `Acquire` mints a **strictly monotonically increasing** global `Token` (`1, 2, 3, ...`) — even across different resources — and sets `ExpiresAt = now() + ttlMs`. "
        "If an active lease already exists (even by the same owner!), `Acquire` MUST fail `(Lease{}, false)` (use `Renew` to extend!).\n"
        f"- `func (m *{typ}) Renew(resource, owner string, token uint64, ttlMs int64) (Lease, bool)`: "
        "succeeds iff `ttlMs > 0`, a lease exists, is NOT expired (`now() < ExpiresAt`), AND both `Owner == owner` and `Token == token`. Extends `ExpiresAt = now() + ttlMs` keeping the SAME `Token`.\n"
        f"- `func (m *{typ}) Release(resource, owner string, token uint64) bool`: "
        "succeeds iff a non-expired lease exists with matching `owner` and `token`; deletes the lease so another owner can acquire immediately.\n"
        f"- `func (m *{typ}) CommitWrite(resource string, token uint64, value int64) bool`: "
        "**Fencing guard!** Rejects stale writers: accepts write iff `token > 0`, `token` is the CURRENT active (non-expired) lease token for `resource`, AND `token >= highestCommittedToken[resource]`. Updates stored value & `highestCommittedToken[resource] = token`.\n"
        f"- `func (m *{typ}) ReadValue(resource string) (int64, bool)`: returns latest committed value for `resource`.\n"
        f"- `func (m *{typ}) Watch(ctx context.Context, resource string) <-chan WatchEvent`: "
        "registers a live watcher channel for `resource` receiving ordered `WatchEvent`s emitted on EVERY successful `Acquire` (`Kind:\"acquire\"`), `Renew` (`Kind:\"renew\"`), `CommitWrite` (`Kind:\"write\"`, with `Value`), and `Release` (`Kind:\"release\"`). "
        "MUST NOT deadlock or block writers if a watcher stops reading (buffered channel + non-blocking drop on full!), MUST close the returned channel promptly when `ctx` is cancelled with zero send-on-closed panics and zero leaked goroutines!\n"
        "- Must be 100% race-free under heavy concurrent `Acquire`/`Renew`/`Release`/`CommitWrite`/`Watch` stress with `go test -race`.\n"
        "Do NOT import `os`, `syscall`, `net`, or `unsafe`. Return ONLY Go code (`package bench`)."
    )
    harness = f'''package bench

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func Test{typ}(t *testing.T) {{
	passed, total := 0, 7
	errMsg := ""
	check := func(c bool, name string) {{ if c {{ passed++ }} else if errMsg == "" {{ errMsg = name }} }}

	// 1. Acquire, duplicate-acquire rejected, monotonic global tokens
	{{
		var clk int64 = 1000
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		l1, ok1 := m.Acquire("r1", "a", 100)
		_, okDup := m.Acquire("r1", "a", 100)
		_, okOther := m.Acquire("r1", "b", 100)
		l2, ok2 := m.Acquire("r2", "b", 100)
		check(ok1 && !okDup && !okOther && ok2 && l1.Token > 0 && l2.Token > l1.Token && l1.ExpiresAt == 1100, "acquire_monotonic")
	}}

	// 2. Expiry at exact boundary now() == ExpiresAt + split-brain fencing rejection
	{{
		var clk int64 = 500
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		l1, _ := m.Acquire("db", "nodeA", 100) // expires at 600
		w1 := m.CommitWrite("db", l1.Token, 10)
		atomic.StoreInt64(&clk, 600) // exact expiry boundary
		wExpired := m.CommitWrite("db", l1.Token, 20)
		_, renExp := m.Renew("db", "nodeA", l1.Token, 100)
		l2, ok2 := m.Acquire("db", "nodeB", 100)
		wStale := m.CommitWrite("db", l1.Token, 30)
		w2 := m.CommitWrite("db", l2.Token, 99)
		v, has := m.ReadValue("db")
		check(w1 && !wExpired && !renExp && ok2 && l2.Token > l1.Token && !wStale && w2 && has && v == 99, "expiry_and_fencing")
	}}

	// 3. Renew preserves token and extends expiry; wrong owner/token fails
	{{
		var clk int64 = 100
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		l1, _ := m.Acquire("x", "u1", 50)
		atomic.StoreInt64(&clk, 140)
		_, badOwn := m.Renew("x", "u2", l1.Token, 50)
		_, badTok := m.Renew("x", "u1", l1.Token+99, 50)
		l1r, okR := m.Renew("x", "u1", l1.Token, 80)
		atomic.StoreInt64(&clk, 200) // past old 150, before new 220
		wOk := m.CommitWrite("x", l1.Token, 777)
		check(!badOwn && !badTok && okR && l1r.Token == l1.Token && l1r.ExpiresAt == 220 && wOk, "renew_extends")
	}}

	// 4. Release allows immediate re-acquire & blocks old token write
	{{
		var clk int64 = 10
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		l1, _ := m.Acquire("k", "o1", 500)
		badRel := m.Release("k", "o2", l1.Token)
		okRel := m.Release("k", "o1", l1.Token)
		dupRel := m.Release("k", "o1", l1.Token)
		wAfter := m.CommitWrite("k", l1.Token, 1)
		l2, ok2 := m.Acquire("k", "o2", 500)
		check(!badRel && okRel && !dupRel && !wAfter && ok2 && l2.Token > l1.Token, "release_and_fencing")
	}}

	// 5. Invalid ttlMs <= 0 rejected on Acquire and Renew
	{{
		var clk int64 = 10
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		_, ok0 := m.Acquire("z", "o", 0)
		_, okNeg := m.Acquire("z", "o", -5)
		l, okP := m.Acquire("z", "o", 10)
		_, r0 := m.Renew("z", "o", l.Token, 0)
		check(!ok0 && !okNeg && okP && !r0, "invalid_ttl")
	}}

	// 6. Concurrent contention stress under -race: exactly 1 winner per wave, monotonic tokens
	{{
		var clk int64 = 1000
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		var prevTok uint64 = 0
		ok := true
		for wave := 0; wave < 40; wave++ {{
			var wins int32
			var winTok uint64
			var wg sync.WaitGroup
			for g := 0; g < 16; g++ {{
				wg.Add(1)
				owner := fmt.Sprintf("w%d", g)
				go func(o string) {{
					defer wg.Done()
					if l, got := m.Acquire("hot", o, 50); got {{
						atomic.AddInt32(&wins, 1)
						atomic.StoreUint64(&winTok, l.Token)
						m.CommitWrite("hot", l.Token, int64(l.Token))
					}}
				}}(owner)
			}}
			wg.Wait()
			wt := atomic.LoadUint64(&winTok)
			if atomic.LoadInt32(&wins) != 1 || wt <= prevTok {{
				ok = false
				break
			}}
			prevTok = wt
			atomic.AddInt64(&clk, 60)
		}}
		v, has := m.ReadValue("hot")
		check(ok && has && uint64(v) == prevTok, "concurrent_race_stress")
	}}

	// 7. Watch ordered events + non-blocking slow watcher + ctx cancel closes cleanly without races/leaks
	{{
		var clk int64 = 100
		m := New{typ}(func() int64 {{ return atomic.LoadInt64(&clk) }})
		baseG := runtime.NumGoroutine()
		ctx1, cancel1 := context.WithCancel(context.Background())
		ch1 := m.Watch(ctx1, "resW")
		ctxSlow, cancelSlow := context.WithCancel(context.Background())
		_ = m.Watch(ctxSlow, "resW") // intentionally never read!
		l1, _ := m.Acquire("resW", "alice", 100)
		m.Renew("resW", "alice", l1.Token, 200)
		m.CommitWrite("resW", l1.Token, 555)
		m.Release("resW", "alice", l1.Token)
		var evs []WatchEvent
		for i := 0; i < 4; i++ {{
			select {{
			case ev := <-ch1:
				evs = append(evs, ev)
			case <-time.After(200 * time.Millisecond):
			}}
		}}
		cancel1()
		cancelSlow()
		// Channel must close promptly on cancel
		closedOk := false
		select {{
		case _, ok := <-ch1:
			closedOk = !ok
		case <-time.After(200 * time.Millisecond):
		}}
		// Concurrent watch/cancel + acquire/release stress must never panic on closed channel!
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {{
			defer wg.Done()
			for i := 0; i < 60; i++ {{
				c, cf := context.WithCancel(context.Background())
				wch := m.Watch(c, "churn")
				cf()
				for range wch {{}}
			}}
		}}()
		go func() {{
			defer wg.Done()
			for i := 0; i < 60; i++ {{
				if l, ok := m.Acquire("churn", "u", 50); ok {{
					m.CommitWrite("churn", l.Token, int64(i))
					m.Release("churn", "u", l.Token)
				}}
			}}
		}}()
		wg.Wait()
		time.Sleep(30 * time.Millisecond)
		endG := runtime.NumGoroutine()
		ordOk := len(evs) == 4 && evs[0].Kind == "acquire" && evs[1].Kind == "renew" && evs[2].Kind == "write" && evs[2].Value == 555 && evs[3].Kind == "release"
		check(ordOk && closedOk && endG <= baseG+4, "watch_events_and_cancel")
	}}

	fmt.Printf("{{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":%d,\\"error\\":\\"%s\\"}}\\n", passed == total, passed, total, errMsg)
	if passed != total {{
		t.Fatalf("failed: %s (%d/%d)", errMsg, passed, total)
	}}
}}
'''
    return dict(kind="go_exec", prompt=prompt, gold=typ, spec={"harness": harness, "total_tests": 7, "race": True})


@_reg("extreme", "go_concurrency_race", "cpp_rust_systems", "coding_exec", "go")
def go_concurrency_race(r, b, d):
    return _go_singleflight_pool_case(cal=False) if b == 0 else _go_lease_fencing_case(cal=False)


@_reg("extreme_cal", "cal_go_concurrency_race", "cpp_rust_systems", "coding_exec", "go")
def cal_go_concurrency_race(r, b, d):
    return _go_singleflight_pool_case(cal=True) if b == 0 else _go_lease_fencing_case(cal=True)


# =====================================================================
# Go Family 2: Multi-file agent_repo debugging under `go test -race`
# =====================================================================

def _go_repo_pubsub_case(cal=False):
    # Upgraded v3.1: 4-file ~250 LOC Sharded LRU-TTL Cache + Token-Bucket Limiter + Singleflight Coalescer (5 cross-file bugs!)
    typ = "CalSmartCache" if cal else "SmartCache"
    buggy_clock = f'// {typ} clock module\n' + '''package bench

import "sync/atomic"

// Clock provides deterministic millisecond timestamps for TTL and token-bucket accounting.
type Clock struct {
	nowMs int64
}

func NewClock(startMs int64) *Clock {
	return &Clock{nowMs: startMs}
}

func (c *Clock) Now() int64 {
	return atomic.LoadInt64(&c.nowMs)
}

func (c *Clock) Advance(deltaMs int64) int64 {
	return atomic.AddInt64(&c.nowMs, deltaMs)
}
'''
    buggy_limiter = f'// {typ} limiter module\n' + '''package bench

import "sync"

type bucket struct {
	tokens     int64
	lastRefill int64
}

// KeyLimiter enforces per-key token-bucket rate limiting (ratePerSec tokens/sec, capacity burst).
type KeyLimiter struct {
	mu         sync.Mutex
	clock      *Clock
	ratePerSec int64
	burst      int64
	buckets    map[string]*bucket
}

func NewKeyLimiter(clock *Clock, ratePerSec, burst int64) *KeyLimiter {
	if ratePerSec <= 0 {
		ratePerSec = 1
	}
	if burst <= 0 {
		burst = 1
	}
	return &KeyLimiter{
		clock:      clock,
		ratePerSec: ratePerSec,
		burst:      burst,
		buckets:    make(map[string]*bucket),
	}
}

// Allow consumes 1 token for key if available, refilling at ratePerSec tokens/sec capped at burst.
func (l *KeyLimiter) Allow(key string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.clock.Now()
	b, ok := l.buckets[key]
	if !ok {
		b = &bucket{tokens: l.burst, lastRefill: now}
		l.buckets[key] = b
	}
	elapsed := now - b.lastRefill
	if elapsed > 0 {
		added := (elapsed * l.ratePerSec) / 1000
		b.tokens += added
		b.lastRefill = now
	}
	if b.tokens <= 0 {
		return false
	}
	b.tokens--
	return true
}
'''
    buggy_shard = f'// {typ} shard module\n' + '''package bench

import (
	"container/list"
	"sync"
)

type cacheItem struct {
	key       string
	val       int64
	expiresAt int64 // 0 means no TTL; expired when now >= expiresAt
}

// EvictCallback is invoked ONLY when a live (non-expired) entry is evicted due to capacity,
// NOT when expired entries are purged. Must be safe for re-entrant cache calls.
type EvictCallback func(key string, val int64)

type cacheShard struct {
	mu      sync.Mutex
	cap     int
	clock   *Clock
	onEvict EvictCallback
	ll      *list.List
	items   map[string]*list.Element
}

func newCacheShard(cap int, clock *Clock, onEvict EvictCallback) *cacheShard {
	if cap <= 0 {
		cap = 1
	}
	return &cacheShard{
		cap:     cap,
		clock:   clock,
		onEvict: onEvict,
		ll:      list.New(),
		items:   make(map[string]*list.Element),
	}
}

func (s *cacheShard) get(key string) (int64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	el, ok := s.items[key]
	if !ok {
		return 0, false
	}
	it := el.Value.(*cacheItem)
	now := s.clock.Now()
	if it.expiresAt > 0 && now > it.expiresAt {
		s.ll.Remove(el)
		delete(s.items, key)
		return 0, false
	}
	s.ll.MoveToFront(el)
	return it.val, true
}

func (s *cacheShard) set(key string, val int64, ttlMs int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.clock.Now()
	var exp int64
	if ttlMs > 0 {
		exp = now + ttlMs
	}
	if el, ok := s.items[key]; ok {
		it := el.Value.(*cacheItem)
		it.val = val
		it.expiresAt = exp
		s.ll.MoveToFront(el)
		return
	}
	if s.ll.Len() >= s.cap {
		back := s.ll.Back()
		if back != nil {
			ev := back.Value.(*cacheItem)
			s.ll.Remove(back)
			delete(s.items, ev.key)
			if s.onEvict != nil {
				s.onEvict(ev.key, ev.val)
			}
		}
	}
	el := s.ll.PushFront(&cacheItem{key: key, val: val, expiresAt: exp})
	s.items[key] = el
}

func (s *cacheShard) purgeExpired() {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.clock.Now()
	for el := s.ll.Back(); el != nil; {
		prev := el.Prev()
		it := el.Value.(*cacheItem)
		if it.expiresAt > 0 && now >= it.expiresAt {
			s.ll.Remove(el)
			delete(s.items, it.key)
		}
		el = prev
	}
}

func (s *cacheShard) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ll.Len()
}
'''
    buggy_cache = f'''package bench

import (
	"context"
	"errors"
	"hash/fnv"
	"sync"
	"time"
)

type flight struct {{
	done chan struct{{}}
	val  int64
	err  error
}}

type {typ} struct {{
	clock   *Clock
	shards  []*cacheShard
	limiter *KeyLimiter

	sfMu     sync.Mutex
	inflight map[string]*flight

	stopCh chan struct{{}}
	wg     sync.WaitGroup
}}

type CacheConfig struct {{
	NumShards       int
	CapPerShard     int
	RatePerSec      int64
	Burst           int64
	JanitorInterval time.Duration
	OnEvict         EvictCallback
}}

func New{typ}(clock *Clock, cfg CacheConfig) *{typ} {{
	if cfg.NumShards <= 0 {{
		cfg.NumShards = 4
	}}
	if cfg.CapPerShard <= 0 {{
		cfg.CapPerShard = 8
	}}
	c := &{typ}{{
		clock:    clock,
		shards:   make([]*cacheShard, cfg.NumShards),
		limiter:  NewKeyLimiter(clock, cfg.RatePerSec, cfg.Burst),
		inflight: make(map[string]*flight),
		stopCh:   make(chan struct{{}}),
	}}
	for i := 0; i < cfg.NumShards; i++ {{
		c.shards[i] = newCacheShard(cfg.CapPerShard, clock, cfg.OnEvict)
	}}
	if cfg.JanitorInterval > 0 {{
		go func() {{
			t := time.NewTicker(cfg.JanitorInterval)
			defer t.Stop()
			for range t.C {{
				for _, sh := range c.shards {{
					sh.purgeExpired()
				}}
			}}
		}}()
	}}
	return c
}}

func (c *{typ}) shardFor(key string) *cacheShard {{
	h := fnv.New32a()
	_, _ = h.Write([]byte(key))
	return c.shards[int(h.Sum32())%len(c.shards)]
}}

func (c *{typ}) Get(key string) (int64, bool) {{
	return c.shardFor(key).get(key)
}}

func (c *{typ}) Set(key string, val int64, ttlMs int64) {{
	c.shardFor(key).set(key, val, ttlMs)
}}

func (c *{typ}) Allow(key string) bool {{
	return c.limiter.Allow(key)
}}

// GetOrLoad returns a cached value if present & unexpired; otherwise coalesces concurrent
// misses for the same key into a single loader call (rate-limited only on miss when starting
// a fresh load). If one caller cancels its ctx while another waiter is still active, the
// shared load MUST continue for the remaining waiter! Loader panics must be recovered as an
// error containing "panic" and never poison subsequent calls; errors must NOT be cached.
func (c *{typ}) GetOrLoad(ctx context.Context, key string, ttlMs int64, loader func(context.Context) (int64, error)) (int64, error) {{
	if v, ok := c.Get(key); ok {{
		return v, nil
	}}
	c.sfMu.Lock()
	if f, ok := c.inflight[key]; ok {{
		c.sfMu.Unlock()
		select {{
		case <-f.done:
			return f.val, f.err
		case <-ctx.Done():
			return 0, ctx.Err()
		}}
	}}
	if !c.limiter.Allow(key) {{
		c.sfMu.Unlock()
		return 0, errors.New("rate limited")
	}}
	f := &flight{{done: make(chan struct{{}})}}
	c.inflight[key] = f
	c.sfMu.Unlock()

	val, err := loader(ctx)
	f.val, f.err = val, err
	c.Set(key, val, ttlMs)
	c.sfMu.Lock()
	delete(c.inflight, key)
	c.sfMu.Unlock()
	close(f.done)
	return val, err
}}

// Close shuts down the background janitor cleanly (must be idempotent and leak zero goroutines).
func (c *{typ}) Close() {{
	close(c.stopCh)
}}
'''
    vis_harness = f'''package bench

import (
	"context"
	"fmt"
	"testing"
)

func TestVis{typ}(t *testing.T) {{
	passed, total := 0, 2
	errMsg := ""
	check := func(c bool, n string) {{ if c {{ passed++ }} else if errMsg == "" {{ errMsg = n }} }}

	clk := NewClock(1000)
	c := New{typ}(clk, CacheConfig{{NumShards: 2, CapPerShard: 4, RatePerSec: 100, Burst: 5}})
	defer c.Close()
	c.Set("k1", 42, 500)
	v, ok := c.Get("k1")
	check(ok && v == 42, "basic_set_get")

	v2, err := c.GetOrLoad(context.Background(), "k2", 500, func(ctx context.Context) (int64, error) {{ return 99, nil }})
	check(err == nil && v2 == 99, "basic_loader")

	fmt.Printf("{{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":%d,\\"error\\":\\"%s\\"}}\\n", passed == total, passed, total, errMsg)
	if passed != total {{ t.Fatalf("failed: %s", errMsg) }}
}}
'''
    hid_harness = f'''package bench

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestHid{typ}(t *testing.T) {{
	passed, total := 0, 7
	errMsg := ""
	check := func(c bool, n string) {{ if c {{ passed++ }} else if errMsg == "" {{ errMsg = n }} }}

	// 1. Exact TTL expiry boundary (now == expiresAt is EXPIRED) + expired items purged before evicting live items!
	{{
		clk := NewClock(1000)
		var evicted []string
		c := New{typ}(clk, CacheConfig{{
			NumShards: 1, CapPerShard: 2, RatePerSec: 100, Burst: 10,
			OnEvict: func(k string, v int64) {{ evicted = append(evicted, k) }},
		}})
		c.Set("a", 1, 100) // expires at 1100
		c.Set("b", 2, 500) // expires at 1500
		clk.Advance(100)   // now == 1100 -> "a" is expired!
		_, aAlive := c.Get("a")
		// Now re-insert "a2" (exp 1150) & "b2" (exp 1500), expire "a2", insert "c" -> MUST NOT evict live "b"!
		c.Set("a2", 10, 50) // exp 1150
		clk.Advance(50)     // now == 1150 -> "a2" expired, "b" still live!
		c.Set("c", 3, 500)
		vb, bOk := c.Get("b")
		vc, cOk := c.Get("c")
		c.Close()
		check(!aAlive && bOk && vb == 2 && cOk && vc == 3 && len(evicted) == 0,
			fmt.Sprintf("ttl_boundary_and_purge_aAlive=%v_bOk=%v_ev=%v", aAlive, bOk, evicted))
	}}

	// 2. Re-entrant OnEvict callback calling cache.Get/Set MUST NOT deadlock (lock release before callback!)
	{{
		clk := NewClock(1000)
		var c *{typ}
		var cbCalled int32
		c = New{typ}(clk, CacheConfig{{
			NumShards: 1, CapPerShard: 2, RatePerSec: 100, Burst: 10,
			OnEvict: func(k string, v int64) {{
				if atomic.AddInt32(&cbCalled, 1) == 1 {{
					_, _ = c.Get("other")
					c.Set("audit", v+1, 0)
				}}
			}},
		}})
		done := make(chan struct{{}})
		go func() {{
			c.Set("k1", 10, 0)
			c.Set("k2", 20, 0)
			c.Set("k3", 30, 0) // evicts k1 -> callback calls Get+Set on SAME shard!
			close(done)
		}}()
		select {{
		case <-done:
			va, okA := c.Get("audit")
			check(atomic.LoadInt32(&cbCalled) >= 1 && okA && va == 11, "reentrant_onevict_no_deadlock")
		case <-time.After(600 * time.Millisecond):
			check(false, "onevict_deadlocked")
		}}
		c.Close()
	}}

	// 3. Token-bucket fractional refill (no starvation on sub-token polling!) AND strict burst cap!
	{{
		clk := NewClock(0)
		c := New{typ}(clk, CacheConfig{{NumShards: 2, CapPerShard: 4, RatePerSec: 50, Burst: 2}})
		// Drain initial burst of 2
		a1, a2, a3 := c.Allow("u"), c.Allow("u"), c.Allow("u")
		// Advance 10ms x 4 = 40ms (at 50/sec = 1 token every 20ms -> MUST allow 2 tokens across 40ms even though each 10ms step adds 0.5 tokens!)
		got := 0
		for i := 0; i < 4; i++ {{
			clk.Advance(10)
			if c.Allow("u") {{ got++ }}
		}}
		// Advance 10 full seconds -> tokens MUST be capped at Burst == 2, NOT 500!
		clk.Advance(10000)
		burstGot := 0
		for i := 0; i < 5; i++ {{
			if c.Allow("u") {{ burstGot++ }}
		}}
		c.Close()
		check(a1 && a2 && !a3 && got == 2 && burstGot == 2,
			fmt.Sprintf("limiter_frac_and_burst_got=%d_burst=%d", got, burstGot))
	}}

	// 4. Singleflight partial cancellation: caller 1 cancels ctx while caller 2 stays active -> caller 2 MUST succeed!
	{{
		clk := NewClock(1000)
		c := New{typ}(clk, CacheConfig{{NumShards: 2, CapPerShard: 4, RatePerSec: 100, Burst: 10}})
		started := make(chan struct{{}})
		release := make(chan struct{{}})
		var loads int32
		ctx1, cancel1 := context.WithCancel(context.Background())
		var err1, err2 error
		var val2 int64
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {{
			defer wg.Done()
			_, err1 = c.GetOrLoad(ctx1, "shared", 500, func(lctx context.Context) (int64, error) {{
				atomic.AddInt32(&loads, 1)
				close(started)
				select {{
				case <-release:
					return 777, nil
				case <-lctx.Done():
					return 0, lctx.Err()
				}}
			}})
		}}()
		<-started
		go func() {{
			defer wg.Done()
			val2, err2 = c.GetOrLoad(context.Background(), "shared", 500, func(lctx context.Context) (int64, error) {{
				return -1, errors.New("should not run")
			}})
		}}()
		time.Sleep(25 * time.Millisecond)
		cancel1()
		time.Sleep(25 * time.Millisecond)
		close(release)
		wg.Wait()
		vCached, okCached := c.Get("shared")
		c.Close()
		check(atomic.LoadInt32(&loads) == 1 && errors.Is(err1, context.Canceled) && err2 == nil && val2 == 777 && okCached && vCached == 777,
			fmt.Sprintf("sf_partial_cancel_loads=%d_e1=%v_e2=%v_v2=%d", loads, err1, err2, val2))
	}}

	// 5. Loader error NOT cached + loader panic recovered cleanly without wedging key!
	{{
		clk := NewClock(1000)
		c := New{typ}(clk, CacheConfig{{NumShards: 2, CapPerShard: 4, RatePerSec: 100, Burst: 10}})
		_, e1 := c.GetOrLoad(context.Background(), "flaky", 500, func(context.Context) (int64, error) {{
			return -99, errors.New("db down")
		}})
		_, cachedAfterErr := c.Get("flaky")
		_, ePanic := c.GetOrLoad(context.Background(), "flaky", 500, func(context.Context) (int64, error) {{
			panic("nil deref")
		}})
		vOk, eOk := c.GetOrLoad(context.Background(), "flaky", 500, func(context.Context) (int64, error) {{
			return 555, nil
		}})
		c.Close()
		check(e1 != nil && !cachedAfterErr && ePanic != nil && strings.Contains(strings.ToLower(ePanic.Error()), "panic") && eOk == nil && vOk == 555,
			fmt.Sprintf("err_not_cached_and_panic_ePanic=%v_vOk=%d", ePanic, vOk))
	}}

	// 6. Janitor purges expired items & double Close() is idempotent with zero goroutine leaks!
	{{
		runtime.GC()
		time.Sleep(15 * time.Millisecond)
		baseG := runtime.NumGoroutine()
		clk := NewClock(1000)
		c := New{typ}(clk, CacheConfig{{
			NumShards: 2, CapPerShard: 4, RatePerSec: 100, Burst: 10,
			JanitorInterval: 10 * time.Millisecond,
		}})
		c.Set("ephemeral", 1, 50)
		clk.Advance(100)
		time.Sleep(35 * time.Millisecond)
		c.Close()
		c.Close() // idempotent!
		time.Sleep(25 * time.Millisecond)
		endG := runtime.NumGoroutine()
		check(endG <= baseG+4, fmt.Sprintf("janitor_close_no_leak_base=%d_end=%d", baseG, endG))
	}}

	// 7. Concurrent multi-shard stress with cross-shard OnEvict + GetOrLoad under -race
	{{
		clk := NewClock(1000)
		var c *{typ}
		c = New{typ}(clk, CacheConfig{{
			NumShards: 4, CapPerShard: 3, RatePerSec: 10000, Burst: 1000,
			JanitorInterval: 5 * time.Millisecond,
			OnEvict: func(k string, v int64) {{
				_, _ = c.Get("mirror-" + k)
			}},
		}})
		var wg sync.WaitGroup
		for w := 0; w < 8; w++ {{
			wg.Add(1)
			id := w
			go func() {{
				defer wg.Done()
				for i := 0; i < 40; i++ {{
					k := fmt.Sprintf("k-%d-%d", id%3, i%8)
					_, _ = c.GetOrLoad(context.Background(), k, 20, func(context.Context) (int64, error) {{
						return int64(i), nil
					}})
					if i%7 == 0 {{ clk.Advance(10) }}
				}}
			}}()
		}}
		wg.Wait()
		c.Close()
		check(true, "concurrent_cross_shard_stress")
	}}

	fmt.Printf("{{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":%d,\\"error\\":\\"%s\\"}}\\n", passed == total, passed, total, errMsg)
	if passed != total {{ t.Fatalf("failed: %s (%d/%d)", errMsg, passed, total) }}
}}
'''
    prompt = (
        f"You are auditing and debugging a **4-file Go repository** (`clock.go`, `limiter.go`, `shard.go`, `cache.go`; type `{typ}`) "
        "implementing a Sharded LRU-TTL Cache + Token-Bucket Rate Limiter + Singleflight Loader, tested with `go test -race -count=1`.\n"
        "Use `list_files`, `read_file`, `write_file`, and `run_check` to inspect ALL 4 files.\n"
        "Note: `run_check` runs only a single-threaded smoke test; hidden tests run concurrent stampedes, re-entrant callbacks, "
        "TTL/capacity pressure, rate-limiting edge cases, cancellations, panics, and goroutine-leak checks under `-race`.\n"
        "Audit all 4 files and fix all concurrency and correctness bugs cleanly before calling `submit`."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "go",
            "solution_file": "cache.go",
            "files": {
                "clock.go": buggy_clock,
                "limiter.go": buggy_limiter,
                "shard.go": buggy_shard,
                "cache.go": buggy_cache,
            },
            "editable": ["clock.go", "limiter.go", "shard.go", "cache.go"],
            "visible_harness": vis_harness,
            "hidden_harness": hid_harness,
            "visible_tests": 2,
            "total_tests": 7,
            "race": True,
            "max_agent_turns": 8,
        },
    )


def _go_repo_wal_case(cal=False):
    typ = "CalWal" if cal else "Wal"
    buggy_wal = f'''package bench

import "sync"

type Record struct {{
	Seq uint64
	Key string
	Val int64
}}

type {typ} struct {{
	mu      sync.Mutex
	nextSeq uint64
	active  []Record
	frozen  [][]Record
	state   map[string]int64
}}

func New{typ}() *{typ} {{
	return &{typ}{{
		nextSeq: 1,
		state:   make(map[string]int64),
	}}
}}

func (w *{typ}) Append(key string, val int64) uint64 {{
	w.mu.Lock()
	seq := w.nextSeq
	w.nextSeq++
	w.active = append(w.active, Record{{Seq: seq, Key: key, Val: val}})
	w.state[key] = val
	w.mu.Unlock()
	return seq
}}

// Rotate freezes the current active segment into frozen segments and starts a fresh active segment.
func (w *{typ}) Rotate() int {{
	if len(w.active) == 0 {{
		return len(w.frozen)
	}}
	w.frozen = append(w.frozen, w.active)
	w.active = w.active[:0]
	return len(w.frozen)
}}

// Snapshot returns a copy of current state and the last applied sequence number.
func (w *{typ}) Snapshot() (map[string]int64, uint64) {{
	return w.state, w.nextSeq - 1
}}

// Replay reconstructs state strictly from all frozen + active segments in chronological Seq order.
func (w *{typ}) Replay() map[string]int64 {{
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make(map[string]int64)
	for _, r := range w.active {{
		out[r.Key] = r.Val
	}}
	for _, seg := range w.frozen {{
		for _, r := range seg {{
			out[r.Key] = r.Val
		}}
	}}
	return out
}}
'''
    vis_harness = f'''package bench

import (
	"fmt"
	"testing"
)

func TestVis{typ}(t *testing.T) {{
	passed, total := 0, 2
	errMsg := ""
	check := func(c bool, n string) {{ if c {{ passed++ }} else if errMsg == "" {{ errMsg = n }} }}

	w := New{typ}()
	w.Append("a", 1)
	w.Append("b", 2)
	s, seq := w.Snapshot()
	check(seq == 2 && s["a"] == 1 && s["b"] == 2, "basic_append_snap")
	rep := w.Replay()
	check(rep["a"] == 1 && rep["b"] == 2, "basic_replay")

	fmt.Printf("{{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":%d,\\"error\\":\\"%s\\"}}\\n", passed == total, passed, total, errMsg)
	if passed != total {{ t.Fatalf("failed: %s", errMsg) }}
}}
'''
    hid_harness = f'''package bench

import (
	"fmt"
	"sync"
	"testing"
)

func TestHid{typ}(t *testing.T) {{
	passed, total := 0, 5
	errMsg := ""
	check := func(c bool, n string) {{ if c {{ passed++ }} else if errMsg == "" {{ errMsg = n }} }}

	// 1. Multiple rotations must NOT overwrite earlier frozen segments via backing-array aliasing!
	w := New{typ}()
	w.Append("x", 10)
	w.Append("y", 20)
	w.Rotate()
	w.Append("x", 30)
	w.Rotate()
	w.Append("z", 40)
	rep := w.Replay()
	check(rep["x"] == 30 && rep["y"] == 20 && rep["z"] == 40 && len(rep) == 3, "multi_rotate_no_alias")

	// 2. Active segment overrides frozen segment (chronological order: frozen[0], frozen[1], ..., active)
	w2 := New{typ}()
	w2.Append("k", 1)
	w2.Rotate()
	w2.Append("k", 2)
	w2.Rotate()
	w2.Append("k", 3)
	check(w2.Replay()["k"] == 3, "chronological_replay")

	// 3. Snapshot returns deep copy & exact last seq
	s, seq := w2.Snapshot()
	s["k"] = -1
	s["evil"] = 99
	s2, seq2 := w2.Snapshot()
	_, hasEvil := s2["evil"]
	check(seq == 3 && seq2 == 3 && s2["k"] == 3 && !hasEvil, "snapshot_copy")

	// 4. Heavy concurrent Append + Rotate + Snapshot + Replay under -race
	w3 := New{typ}()
	var wg sync.WaitGroup
	for g := 0; g < 10; g++ {{
		wg.Add(1)
		go func(id int) {{
			defer wg.Done()
			key := fmt.Sprintf("k%d", id%4)
			for i := 1; i <= 60; i++ {{
				w3.Append(key, int64(id*1000+i))
				if i%5 == 0 {{
					w3.Rotate()
				}}
				if i%9 == 0 {{
					_, _ = w3.Snapshot()
				}}
				if i%17 == 0 {{
					_ = w3.Replay()
				}}
			}}
		}}(g)
	}}
	wg.Wait()
	r3 := w3.Replay()
	s3, seq3 := w3.Snapshot()
	eq := (seq3 == 600 && len(r3) == len(s3))
	for k, v := range s3 {{
		if r3[k] != v {{
			eq = false
		}}
	}}
	check(eq, "concurrent_race_replay_eq_snapshot")

	// 5. Empty WAL replay & snapshot
	w4 := New{typ}()
	s4, seq4 := w4.Snapshot()
	check(seq4 == 0 && len(s4) == 0 && len(w4.Replay()) == 0 && w4.Rotate() == 0, "empty_wal")

	fmt.Printf("{{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":%d,\\"error\\":\\"%s\\"}}\\n", passed == total, passed, total, errMsg)
	if passed != total {{ t.Fatalf("failed: %s", errMsg) }}
}}
'''
    prompt = (
        f"You are auditing and debugging a Go concurrent write-ahead log (`wal.go`, type `{typ}`) tested with `go test -race -count=1`.\n"
        "Contract: Thread-safe `Append`, `Rotate` (freezes active segment cleanly without corrupting prior frozen segments), "
        "`Snapshot` (returns an isolated copy of current state and last sequence number), and `Replay` (reconstructs state chronologically from frozen + active segments).\n"
        "Note: `run_check` runs only a basic smoke check — carefully audit `wal.go` for concurrency races, slice/map aliasing, and ordering bugs before calling `submit`."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "go",
            "solution_file": "wal.go",
            "files": {"wal.go": buggy_wal},
            "editable": ["wal.go"],
            "visible_harness": vis_harness,
            "hidden_harness": hid_harness,
            "visible_tests": 2,
            "total_tests": 5,
            "race": True,
            "max_agent_turns": 5,
        },
    )


@_reg("extreme", "go_repo_debug", "cpp_rust_systems", "coding_exec", "go")
def go_repo_debug(r, b, d):
    return _go_repo_pubsub_case(cal=False) if b == 0 else _go_repo_wal_case(cal=False)


@_reg("extreme_cal", "cal_go_repo_debug", "cpp_rust_systems", "coding_exec", "go")
def cal_go_repo_debug(r, b, d):
    return _go_repo_pubsub_case(cal=True) if b == 0 else _go_repo_wal_case(cal=True)


# =====================================================================
# TypeScript Family 1: Glitch-Free Reactive Signals DAG & Priority Async Scheduler
# =====================================================================

def _ts_reactive_signals_case(cal=False):
    prefix = "createCal" if cal else "create"
    prompt = (
        "Write TypeScript (executed directly with Node 22 native TypeScript strip-types; NO external imports; "
        "do NOT use `enum`, `namespace`, or constructor parameter properties like `constructor(private x: number)`) "
        "implementing a **glitch-free fine-grained Reactive Signals DAG**.\n"
        "Required named exports:\n"
        f"- `export function {prefix}Signal<T>(initial: T): [() => T, (v: T) => void]`\n"
        "  - Setter uses `Object.is` equality: setting an identical value MUST NOT trigger downstream recomputations or effects!\n"
        f"- `export function {prefix}Computed<T>(fn: () => T): () => T`\n"
        "  - Lazy/memoized derived signal: tracks dependencies dynamically on each evaluation (if a branch stops reading signal B, later changes to B MUST NOT re-evaluate this computed!).\n"
        "  - **Glitch-free diamond guarantee:** If `a` feeds `b = computed(() => a() * 2)` and `c = computed(() => a() + 1)` and `d = computed(() => b() + c())`, updating `a` MUST evaluate `d` AT MOST ONCE with consistent `(b, c)` values!\n"
        "  - **Value-stability cutoff:** If `b = computed(() => a() > 0)` stays `true` when `a` changes from `1` to `2`, downstream `c = computed(() => ... b())` and effects depending only on `b` MUST NOT re-run!\n"
        "  - **Cycle detection:** Evaluating a cyclic computed (`x` reads `y` reads `x`) MUST throw an `Error` with `'cycle'` (case-insensitive) in its message.\n"
        f"- `export function {prefix}Effect(fn: () => void | (() => void)): () => void`\n"
        "  - Runs immediately once, tracks dynamic dependencies, re-runs when dependencies change (glitch-free!), runs previous cleanup function before each re-run and on dispose, and returns a `dispose()` function (idempotent) that unsubscribes completely.\n"
        f"- `export function {prefix}Batch<T>(fn: () => T): T`\n"
        "  - Nested batches supported; defers effect flushes until the outermost batch completes (even if `fn` throws, restore batch depth!).\n"
        "Return ONLY TypeScript code."
    )
    harness = f'''
import {{ {prefix}Signal as sig, {prefix}Computed as comp, {prefix}Effect as eff, {prefix}Batch as batch }} from "./solution.ts";

let passed = 0;
const total = 7;
let err = "";
function check(c: boolean, name: string) {{
  if (c) passed++;
  else if (!err) err = name;
}}

// 1. Glitch-free diamond (effect & computed see consistent state, run once per update)
{{
  const [a, setA] = sig(1);
  let dRuns = 0;
  const b = comp(() => a() * 2);
  const c = comp(() => a() + 10);
  const d = comp(() => {{ dRuns++; return b() + c(); }});
  const seen: number[] = [];
  const stop = eff(() => {{ seen.push(d()); }});
  setA(2);
  setA(2); // Object.is no-op
  setA(5);
  stop();
  setA(99);
  check(JSON.stringify(seen) === JSON.stringify([13, 16, 25]) && dRuns === 3, "glitch_free_diamond");
}}

// 2. Value-stability cutoff (derived bool stays true -> downstream does not re-run)
{{
  const [a, setA] = sig(1);
  const pos = comp(() => a() > 0);
  let effRuns = 0;
  const stop = eff(() => {{ void pos(); effRuns++; }});
  setA(2);
  setA(3);
  setA(-1);
  stop();
  check(effRuns === 2, "stability_cutoff");
}}

// 3. Dynamic dependency re-tracking (dead branch unsubscribes!)
{{
  const [flag, setFlag] = sig(true);
  const [x, setX] = sig(10);
  const [y, setY] = sig(20);
  let runs = 0;
  const val = comp(() => {{ runs++; return flag() ? x() : y(); }});
  const out: number[] = [];
  const stop = eff(() => {{ out.push(val()); }});
  setY(21); // y not tracked -> no run!
  setFlag(false); // now tracks y, drops x!
  setX(99); // x no longer tracked -> no run!
  setY(22); // tracked -> runs!
  stop();
  check(JSON.stringify(out) === JSON.stringify([10, 21, 22]) && runs === 3, "dynamic_deps");
}}

// 4. Nested batch coalescing + exception safety
{{
  const [a, setA] = sig(1);
  const [b, setB] = sig(2);
  const log: number[] = [];
  const stop = eff(() => {{ log.push(a() + b()); }});
  batch(() => {{
    setA(10);
    batch(() => {{
      setB(20);
      setA(15);
    }});
    setB(25);
  }});
  let threw = false;
  try {{
    batch(() => {{ setA(100); throw new Error("boom"); }});
  }} catch {{ threw = true; }}
  setB(200);
  stop();
  check(threw && JSON.stringify(log) === JSON.stringify([3, 40, 125, 300]), "nested_batch");
}}

// 5. Effect cleanup called before re-run and on dispose (idempotent dispose)
{{
  const [n, setN] = sig(1);
  const events: string[] = [];
  const stop = eff(() => {{
    const cur = n();
    events.push("run:" + cur);
    return () => events.push("clean:" + cur);
  }});
  setN(2);
  stop();
  stop();
  setN(3);
  check(JSON.stringify(events) === JSON.stringify(["run:1", "clean:1", "run:2", "clean:2"]), "effect_cleanup");
}}

// 6. Deep multi-layer diamond (no exponential recomputation or glitches)
{{
  const [s, setS] = sig(1);
  let evals = 0;
  let cur: () => number = s;
  for (let i = 0; i < 12; i++) {{
    const prev = cur;
    const left = comp(() => prev() + 1);
    const right = comp(() => prev() + 1);
    cur = comp(() => {{ evals++; return (left() + right()) / 2; }});
  }}
  const v0 = cur();
  evals = 0;
  setS(5);
  const v1 = cur();
  check(v0 === 13 && v1 === 17 && evals === 12, "deep_diamond_linear");
}}

// 7. Cycle detection throws Error mentioning cycle
{{
  let bFn: () => number;
  const aFn = comp((): number => bFn() + 1);
  bFn = comp((): number => aFn() + 1);
  let ok = false;
  try {{ aFn(); }} catch (e: unknown) {{
    ok = e instanceof Error && e.message.toLowerCase().includes("cycle");
  }}
  check(ok, "cycle_detection");
}}

console.log(JSON.stringify({{ ok: passed === total, passed, total, error: err }}));
'''
    return dict(kind="ts_exec", prompt=prompt, gold=prefix + "Signal", spec={"harness": harness, "total_tests": 7})


def _ts_async_scheduler_case(cal=False):
    cls = "CalTaskScheduler" if cal else "TaskScheduler"
    prompt = (
        "Write TypeScript (executed directly with Node 22 native TypeScript strip-types; NO external imports; "
        "do NOT use `enum`, `namespace`, or constructor parameter properties like `constructor(private x: number)`) "
        f"implementing a priority-aware, per-key concurrency-limited async task scheduler `export class {cls}`.\n"
        "Required API:\n"
        "- `constructor(opts: { maxGlobal: number; maxPerKey?: number })` (`maxPerKey` defaults to 1).\n"
        "- `schedule<T>(opts: { key: string; priority?: number; signal?: AbortSignal }, fn: (signal?: AbortSignal) => Promise<T>): Promise<T>`:\n"
        "  1. **Concurrency invariants:** At most `maxGlobal` tasks run concurrently overall, AND at most `maxPerKey` tasks with the same `key` run concurrently.\n"
        "  2. **Priority ordering (higher number = higher priority; default `0`):** When a slot frees up, pick the highest-priority queued task whose key currently has `< maxPerKey` active tasks; break ties strictly FIFO (earliest enqueued first).\n"
        "  3. **AbortSignal handling:**\n"
        "     - If `signal?.aborted` BEFORE starting (either already aborted on `schedule()`, or aborted while waiting in queue), remove it from the queue and reject its Promise immediately with an `Error` whose `name === 'AbortError'` WITHOUT ever calling `fn`!\n"
        "     - If `signal` aborts while running, pass `signal` through to `fn(signal)` and still release the global & per-key slots when `fn` settles.\n"
        "  4. **Error isolation:** If `fn` throws synchronously or rejects asynchronously, reject that task's Promise cleanly and immediately release its slots to start queued tasks.\n"
        "  5. `drain(): Promise<void>`: resolves once ALL currently running and queued tasks have settled (resolves immediately if idle).\n"
        "Return ONLY TypeScript code."
    )
    harness = f'''
import {{ {cls} }} from "./solution.ts";

let passed = 0;
const total = 6;
let err = "";
function check(c: boolean, name: string) {{
  if (c) passed++;
  else if (!err) err = name;
}}
const sleep = (ms: number) => new Promise<void>(r => setTimeout(r, ms));

async function run() {{
  // 1. Global + per-key concurrency limits respected
  {{
    const s = new {cls}({{ maxGlobal: 3, maxPerKey: 1 }});
    let gCur = 0, gPeak = 0;
    const kCur: Record<string, number> = {{}}, kPeak: Record<string, number> = {{}};
    const tasks = [];
    for (let i = 0; i < 12; i++) {{
      const key = "k" + (i % 4);
      tasks.push(s.schedule({{ key }}, async () => {{
        gCur++; gPeak = Math.max(gPeak, gCur);
        kCur[key] = (kCur[key] || 0) + 1;
        kPeak[key] = Math.max(kPeak[key] || 0, kCur[key]);
        await sleep(15);
        gCur--; kCur[key]--;
        return i;
      }}));
    }}
    const res = await Promise.all(tasks);
    const maxK = Math.max(...Object.values(kPeak));
    check(res.length === 12 && gPeak <= 3 && gPeak >= 2 && maxK === 1, "limits");
  }}

  // 2. Priority + FIFO tie-breaking + head-of-line non-blocking across keys
  {{
    const s = new {cls}({{ maxGlobal: 2, maxPerKey: 1 }});
    const order: string[] = [];
    let releaseA!: () => void;
    const pA1 = s.schedule({{ key: "A", priority: 10 }}, async () => {{
      order.push("A1");
      await new Promise<void>(r => {{ releaseA = r; }});
      return "A1";
    }});
    // A2 has higher priority than B1, but key A is busy -> B1 MUST run in the 2nd global slot immediately!
    const pA2 = s.schedule({{ key: "A", priority: 100 }}, async () => {{ order.push("A2"); return "A2"; }});
    const pB1 = s.schedule({{ key: "B", priority: 1 }}, async () => {{ order.push("B1"); await sleep(30); return "B1"; }});
    const pC1 = s.schedule({{ key: "C", priority: 5 }}, async () => {{ order.push("C1"); return "C1"; }});
    const pC2 = s.schedule({{ key: "C", priority: 5 }}, async () => {{ order.push("C2"); return "C2"; }});
    await sleep(10);
    const ranBWhileABlocked = order.includes("B1") && !order.includes("A2");
    releaseA();
    await Promise.all([pA1, pA2, pB1, pC1, pC2]);
    // After A1 releases, A2 (prio 100) must start before C1 (prio 5), and C1 before C2 (FIFO)!
    check(ranBWhileABlocked && order.indexOf("A2") < order.indexOf("C1") && order.indexOf("C1") < order.indexOf("C2"), "priority_hol_fifo");
  }}

  // 3. Pre-aborted and queued-aborted AbortSignal reject with AbortError without invoking fn
  {{
    const s = new {cls}({{ maxGlobal: 1 }});
    let called = 0;
    const ac0 = new AbortController(); ac0.abort();
    let e0Name = "";
    try {{
      await s.schedule({{ key: "x", signal: ac0.signal }}, async () => {{ called++; return 1; }});
    }} catch (e: any) {{ e0Name = e?.name || ""; }}

    let release!: () => void;
    const hold = s.schedule({{ key: "x" }}, () => new Promise<void>(r => {{ release = r; }}));
    const ac1 = new AbortController();
    const qProm = s.schedule({{ key: "x", signal: ac1.signal }}, async () => {{ called++; return 2; }});
    ac1.abort();
    let e1Name = "";
    try {{ await qProm; }} catch (e: any) {{ e1Name = e?.name || ""; }}
    release();
    await hold;
    check(called === 0 && e0Name === "AbortError" && e1Name === "AbortError", "abort_signal");
  }}

  // 4. Sync throw & async reject release slots cleanly
  {{
    const s = new {cls}({{ maxGlobal: 1 }});
    let syncErr = false, asyncErr = false;
    try {{
      await s.schedule({{ key: "e" }}, (() => {{ throw new Error("sync"); }}) as any);
    }} catch {{ syncErr = true; }}
    try {{
      await s.schedule({{ key: "e" }}, async () => {{ throw new Error("async"); }});
    }} catch {{ asyncErr = true; }}
    const after = await s.schedule({{ key: "e" }}, async () => 42);
    check(syncErr && asyncErr && after === 42, "error_release");
  }}

  // 5. drain() waits for all running & queued tasks and resolves immediately when idle
  {{
    const s = new {cls}({{ maxGlobal: 2 }});
    await s.drain();
    let doneCount = 0;
    for (let i = 0; i < 6; i++) {{
      void s.schedule({{ key: "d" + (i % 2) }}, async () => {{ await sleep(15); doneCount++; }});
    }}
    await s.drain();
    check(doneCount === 6, "drain");
  }}

  // 6. maxPerKey > 1 works accurately
  {{
    const s = new {cls}({{ maxGlobal: 4, maxPerKey: 2 }});
    let cur = 0, peak = 0;
    await Promise.all(Array.from({{ length: 6 }}, () => s.schedule({{ key: "same" }}, async () => {{
      cur++; peak = Math.max(peak, cur);
      await sleep(15);
      cur--;
    }})));
    check(peak === 2, "max_per_key_2");
  }}

  console.log(JSON.stringify({{ ok: passed === total, passed, total, error: err }}));
}}
run();
'''
    return dict(kind="ts_exec", prompt=prompt, gold=cls, spec={"harness": harness, "total_tests": 6})


@_reg("extreme", "ts_reactive_sched", "frontend_ts_ui", "coding_exec", "typescript")
def ts_reactive_sched(r, b, d):
    return _ts_reactive_signals_case(cal=False) if b == 0 else _ts_async_scheduler_case(cal=False)


@_reg("extreme_cal", "cal_ts_reactive_sched", "frontend_ts_ui", "coding_exec", "typescript")
def cal_ts_reactive_sched(r, b, d):
    return _ts_reactive_signals_case(cal=True) if b == 0 else _ts_async_scheduler_case(cal=True)


# =====================================================================
# TypeScript Family 2: Structural Narrowing Type Checker & RGA Sequence CRDT
# =====================================================================

def _ts_jsonpath_case(cal=False):
    # Upgraded to a Bidirectional Structural TypeScript Typechecker w/ Discriminated-Union Narrowing,
    # Complement (`else`) Narrowing, Contravariant Function Subtyping, and `never` Exhaustiveness!
    fn = "calCheckTypes" if cal else "checkTypes"
    prompt = (
        "Write TypeScript (executed directly with Node 22 native TS strip-types; NO external imports; "
        "do NOT use `enum`, `namespace`, or constructor parameter properties like `constructor(private x: number)`) implementing "
        f"a **Structural + Control-Flow Narrowing Type Checker** `export function {fn}(env: Record<string, Type>, expr: Expr): Type | null` "
        "(returns inferred `Type` or `null` if a type error occurs!).\n"
        "Type & Expr AST:\n"
        "```ts\n"
        "export type Type =\n"
        "  | { kind: 'number' } | { kind: 'string' } | { kind: 'boolean' } | { kind: 'never' }\n"
        "  | { kind: 'lit'; value: string }\n"
        "  | { kind: 'obj'; fields: Record<string, Type> }\n"
        "  | { kind: 'fn'; params: Type[]; ret: Type }\n"
        "  | { kind: 'union'; members: Type[] };\n"
        "export type Expr =\n"
        "  | { op: 'var'; name: string }\n"
        "  | { op: 'num' } | { op: 'str'; value?: string } | { op: 'bool' }\n"
        "  | { op: 'prop'; target: Expr; field: string }\n"
        "  | { op: 'call'; fn: Expr; args: Expr[] }\n"
        "  | { op: 'assert_never'; expr: Expr }\n"
        "  | { op: 'if_tag'; varName: string; field: string; tagValue: string; thenExpr: Expr; elseExpr: Expr }\n"
        "  | { op: 'if_typeof'; varName: string; typeName: 'number' | 'string' | 'boolean'; thenExpr: Expr; elseExpr: Expr };\n"
        "```\n"
        "Exact Semantics:\n"
        "1. **Subtyping `isSubtype(a, b)`:**\n"
        "   - `never <: T` for all `T`; `lit(v) <: string`; `lit(v) <: lit(v)`.\n"
        "   - Union: `(A1 | A2) <: B` iff EVERY `Ai <: B`; `A <: (B1 | B2)` iff SOME `A <: Bi` (flatten nested unions and drop `never`; empty union normalizes to `{ kind: 'never' }`).\n"
        "   - Object width+depth subtyping: `{ fields: Fa } <: { fields: Fb }` iff every key `k` in `Fb` exists in `Fa` with `Fa[k] <: Fb[k]`.\n"
        "   - Function subtyping: **CONTRAVARIANT** in `params` (exact arity match, `b.params[i] <: a.params[i]`) and **COVARIANT** in `ret` (`a.ret <: b.ret`)!\n"
        "2. **Expression Typing:**\n"
        "   - `var`: look up `env[name]`, else `null`.\n"
        "   - `str`: if `value !== undefined` -> `{ kind: 'lit', value }`, else `{ kind: 'string' }`.\n"
        "   - `prop`: if target is `obj`, return `fields[field]` (else `null`); if target is `union`, EVERY member must be an `obj` having `field`, returning normalized union of those field types! If target is `never`, return `never`.\n"
        "   - `call`: callee must be `fn` (not union/primitive), `args.length === fn.params.length`, and every `argType <: paramType` -> returns `fn.ret`, else `null`.\n"
        "   - `assert_never`: typechecks `expr`; succeeds returning `{ kind: 'never' }` ONLY if inferred type is `never`, else returns `null`!\n"
        "   - `if_tag`: looks up `t = env[varName]` (must exist!). Splits union members of `t` into:\n"
        "     - `thenType`: members that are `obj` whose `field` can match `lit(tagValue)` (i.e. `lit(tagValue) <: member.fields[field]`, keeping `string` or `lit(tagValue)` or unions containing it; excludes non-matching `lit(other)`!).\n"
        "     - `elseType`: members NOT guaranteed to equal `lit(tagValue)` — specifically exclude ONLY `obj` members whose `field` is strictly `{ kind: 'lit', value: tagValue }`! (Keep members with `field: string` in `elseType` too, because a general `string` might not equal `tagValue`!).\n"
        "     - Typecheck `thenExpr` with `varName: thenType` (if `thenType` is `never`, branch is unreachable -> contributes `never` without failing!) and `elseExpr` with `varName: elseType` (same unreachable rule!). If either reachable branch fails (`null`), return `null`; otherwise return normalized union of the two branch types (deduplicated!).\n"
        "   - `if_typeof`: splits `env[varName]` into members matching `typeName` (`lit` matches `'string'`!) for `thenExpr`, and remaining non-matching members for `elseExpr` (note: `lit` IS excluded from `else` when `typeName === 'string'`!). Same unreachable-branch & union-join rules.\n"
        "Return ONLY TypeScript code."
    )
    harness = f'''
import {{ {fn} }} from "./solution.ts";

let passed = 0;
const total = 7;
let err = "";
function check(c: boolean, name: string) {{ if (c) passed++; else if (!err) err = name; }}

const T_NUM = {{ kind: "number" as const }};
const T_STR = {{ kind: "string" as const }};
const T_BOOL = {{ kind: "boolean" as const }};
const T_NEVER = {{ kind: "never" as const }};
const lit = (value: string) => ({{ kind: "lit" as const, value }});
const obj = (fields: Record<string, any>) => ({{ kind: "obj" as const, fields }});
const fnT = (params: any[], ret: any) => ({{ kind: "fn" as const, params, ret }});
const uni = (...members: any[]) => ({{ kind: "union" as const, members }});

const shape = uni(
  obj({{ tag: lit("circle"), r: T_NUM }}),
  obj({{ tag: lit("rect"), w: T_NUM, h: T_NUM }}),
  obj({{ tag: lit("dot") }}),
);

// 1. Exhaustive discriminated union narrowing -> else branch narrows to never -> assert_never succeeds!
{{
  const e = {{
    op: "if_tag", varName: "s", field: "tag", tagValue: "circle",
    thenExpr: {{ op: "prop", target: {{ op: "var", name: "s" }}, field: "r" }},
    elseExpr: {{
      op: "if_tag", varName: "s", field: "tag", tagValue: "rect",
      thenExpr: {{ op: "prop", target: {{ op: "var", name: "s" }}, field: "w" }},
      elseExpr: {{
        op: "if_tag", varName: "s", field: "tag", tagValue: "dot",
        thenExpr: {{ op: "num" }},
        elseExpr: {{ op: "assert_never", expr: {{ op: "var", name: "s" }} }},
      }},
    }},
  }};
  const res = {fn}({{ s: shape }}, e as any);
  check(res !== null && res.kind === "number", "exhaustive_discriminated_union");
}}

// 2. Non-exhaustive switch -> assert_never MUST fail (return null) because 'dot' remains!
{{
  const e = {{
    op: "if_tag", varName: "s", field: "tag", tagValue: "circle",
    thenExpr: {{ op: "prop", target: {{ op: "var", name: "s" }}, field: "r" }},
    elseExpr: {{
      op: "if_tag", varName: "s", field: "tag", tagValue: "rect",
      thenExpr: {{ op: "prop", target: {{ op: "var", name: "s" }}, field: "w" }},
      elseExpr: {{ op: "assert_never", expr: {{ op: "var", name: "s" }} }},
    }},
  }};
  check({fn}({{ s: shape }}, e as any) === null, "non_exhaustive_fails");
}}

// 3. Open string tag member stays in BOTH then and else branches!
{{
  const openU = uni(obj({{ tag: lit("a"), x: T_NUM }}), obj({{ tag: T_STR, y: T_BOOL }}));
  const eFail = {{
    op: "if_tag", varName: "u", field: "tag", tagValue: "a",
    thenExpr: {{ op: "prop", target: {{ op: "var", name: "u" }}, field: "x" }}, // fails because open string member lacks x!
    elseExpr: {{ op: "num" }},
  }};
  const eOk = {{
    op: "if_tag", varName: "u", field: "tag", tagValue: "a",
    thenExpr: {{ op: "num" }},
    elseExpr: {{ op: "prop", target: {{ op: "var", name: "u" }}, field: "y" }}, // ok! only open string member remains!
  }};
  const rOk = {fn}({{ u: openU }}, eOk as any);
  check({fn}({{ u: openU }}, eFail as any) === null && rOk !== null && rOk.kind === "union" && rOk.members.length === 2, "open_string_tag_narrowing");
}}

// 4. Contravariant function parameter subtyping (passing (Super)=>Sub where (Sub)=>Super expected succeeds, reverse fails!)
{{
  const wide = obj({{ a: T_NUM }});
  const narrow = obj({{ a: T_NUM, b: T_STR }});
  const takesCb = fnT([fnT([narrow], wide)], T_BOOL);
  const goodCb = fnT([wide], narrow);   // contravariant param (wide supertype of narrow), covariant ret (narrow subtype of wide)!
  const badCb  = fnT([narrow], wide);   // ok (exact)
  const wrongParam = fnT([obj({{ a: T_NUM, b: T_STR, c: T_BOOL }})], narrow); // param TOO NARROW -> must FAIL!
  const r1 = {fn}({{ h: takesCb, f: goodCb }}, {{ op: "call", fn: {{ op: "var", name: "h" }}, args: [{{ op: "var", name: "f" }}] }} as any);
  const r2 = {fn}({{ h: takesCb, f: badCb }}, {{ op: "call", fn: {{ op: "var", name: "h" }}, args: [{{ op: "var", name: "f" }}] }} as any);
  const r3 = {fn}({{ h: takesCb, f: wrongParam }}, {{ op: "call", fn: {{ op: "var", name: "h" }}, args: [{{ op: "var", name: "f" }}] }} as any);
  check(r1?.kind === "boolean" && r2?.kind === "boolean" && r3 === null, "contravariant_fn_subtyping");
}}

// 5. typeof narrowing separates string literals (lit <: string) from numbers/objects!
{{
  const v = uni(lit("ok"), T_NUM, T_BOOL);
  const e = {{
    op: "if_typeof", varName: "v", typeName: "string",
    thenExpr: {{ op: "call", fn: {{ op: "var", name: "useStr" }}, args: [{{ op: "var", name: "v" }}] }},
    elseExpr: {{
      op: "if_typeof", varName: "v", typeName: "number",
      thenExpr: {{ op: "call", fn: {{ op: "var", name: "useNum" }}, args: [{{ op: "var", name: "v" }}] }},
      elseExpr: {{ op: "call", fn: {{ op: "var", name: "useBool" }}, args: [{{ op: "var", name: "v" }}] }},
    }},
  }};
  const res = {fn}({{
    v,
    useStr: fnT([T_STR], T_NUM),
    useNum: fnT([T_NUM], T_NUM),
    useBool: fnT([T_BOOL], T_NUM),
  }}, e as any);
  check(res !== null && res.kind === "number", "typeof_lit_narrowing");
}}

// 6. Union property access across homogeneous object union + literal subtyping
{{
  const r = {fn}({{ s: shape, f: fnT([T_STR], T_BOOL) }}, {{
    op: "call",
    fn: {{ op: "var", name: "f" }},
    args: [{{ op: "prop", target: {{ op: "var", name: "s" }}, field: "tag" }}],
  }} as any);
  check(r?.kind === "boolean", "union_prop_and_lit_sub");
}}

// 7. Missing property on one union member fails; wrong arity fails
{{
  const badProp = {fn}({{ s: shape }}, {{ op: "prop", target: {{ op: "var", name: "s" }}, field: "r" }} as any);
  const badArity = {fn}({{ f: fnT([T_NUM, T_NUM], T_NUM) }}, {{ op: "call", fn: {{ op: "var", name: "f" }}, args: [{{ op: "num" }}] }} as any);
  check(badProp === null && badArity === null, "union_prop_fail_and_arity");
}}

console.log(JSON.stringify({{ ok: passed === total, passed, total, error: err }}));
'''
    return dict(kind="ts_exec", prompt=prompt, gold=fn, spec={"harness": harness, "total_tests": 7})


def _ts_json_patch_case(cal=False):
    # Upgraded v3.1: Interleaving-Free Sequence CRDT (RGA) with Causal Buffering & Per-Replica Causal Undo/Redo!
    cls = "CalSeqCrdt" if cal else "SeqCrdt"
    prompt = (
        "Write TypeScript (executed directly with Node 22 native TS strip-types; NO external imports; "
        "do NOT use `enum`, `namespace`, or constructor parameter properties like `constructor(private x: number)`) implementing "
        f"an **Interleaving-Free Sequence CRDT (RGA)** with **out-of-order causal buffering** and **per-replica causal Undo/Redo**: `export class {cls}`.\n"
        "Required API:\n"
        f"- `constructor(replicaId: string)`\n"
        "- `insert(index: number, ch: string): Op`: inserts single character `ch` at visible index `0 <= index <= this.text().length` (throw `RangeError` if out of bounds); clears this replica's redo stack; returns a JSON-serializable `Op` to broadcast to other replicas.\n"
        "- `delete(index: number): Op`: deletes visible character at `0 <= index < this.text().length` (throw `RangeError` if out of bounds); clears this replica's redo stack; returns a JSON-serializable `Op`.\n"
        "- `undo(): Op | null`: undoes THIS replica's most recent local edit (`insert` -> hides that exact node; `delete` -> resurrects that exact node!), pushes it onto the redo stack, and returns a broadcastable JSON-serializable `Op` (or `null` if nothing to undo).\n"
        "- `redo(): Op | null`: redoes THIS replica's most recently undone local edit (resurrecting an undone insert or re-deleting an undone delete) and returns a broadcastable `Op` (or `null` if redo stack is empty).\n"
        "- `apply(op: Op): void`: integrates a remote (or duplicate) `Op`.\n"
        "- `text(): string`: returns the current visible string.\n"
        "Strict Distributed Invariants (verified across 60 randomized 4-replica out-of-order + duplicate delivery schedules!):\n"
        "1. **Strong Eventual Consistency (SEC):** Every replica receiving the same set of `Op`s in ANY order (including duplicates and non-causal order!) MUST converge to the EXACT same `text()`!\n"
        "2. **Causal Buffering:** If an `insert` op arrives before its left-origin node, OR a delete/undo/redo visibility op arrives before the node it targets, `apply(op)` MUST buffer it and automatically integrate it as soon as its dependencies arrive!\n"
        "3. **Non-Interleaving Concurrent Typing (RGA sibling ordering):** If replica A inserts `\"hello\"` sequentially starting at index 0 (i.e., at indices 0..4) while replica B concurrently inserts `\"world\"` sequentially starting at index 0 (indices 0..4), the converged string MUST be `\"helloworld\"` or `\"worldhello\"` — NEVER interleaved characters like `\"hweolrllod\"`!\n"
        "4. **Convergent Causal Undo/Redo:** Concurrent `delete` + `undo`/`redo` on the same node MUST resolve deterministically across all delivery orders (e.g., Lamport-clock Last-Write-Wins visibility state `(visClock, visReplica, visible)` per node!). Undoing an earlier local edit must affect ONLY that exact node, preserving concurrent remote edits around it.\n"
        "Return ONLY TypeScript code."
    )
    harness = f'''
import {{ {cls} }} from "./solution.ts";

let passed = 0;
const total = 7;
let err = "";
function check(c: boolean, name: string) {{ if (c) passed++; else if (!err) err = name; }}

const cloneOp = (op: any) => JSON.parse(JSON.stringify(op));

// Deterministic PRNG for randomized delivery schedules
function makeRng(seed: number) {{
  let s = seed >>> 0;
  return () => {{
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  }};
}}

// 1. Basic local insert, delete, bounds check, undo/redo
{{
  const r = new {cls}("A");
  r.insert(0, "a"); r.insert(1, "b"); r.insert(2, "c");
  r.delete(1); // "ac"
  const t1 = r.text();
  r.undo(); // resurrects "b" -> "abc"
  const t2 = r.text();
  r.undo(); // hides "c" -> "ab"
  const t3 = r.text();
  r.redo(); // resurrects "c" -> "abc"
  const t4 = r.text();
  r.insert(3, "!"); // clears redo stack
  const redoAfterEdit = r.redo();
  let oobErr = false;
  try {{ r.insert(99, "x"); }} catch {{ oobErr = true; }}
  check(t1 === "ac" && t2 === "abc" && t3 === "ab" && t4 === "abc" && r.text() === "abc!" && redoAfterEdit === null && oobErr,
    "basic_local_undo_redo");
}}

// 2. Non-interleaving concurrent typing ("hello" vs "world" at index 0) under BOTH delivery orders!
{{
  const a = new {cls}("A"), b = new {cls}("B");
  const opsA = [..."hello"].map((ch, i) => cloneOp(a.insert(i, ch)));
  const opsB = [..."world"].map((ch, i) => cloneOp(b.insert(i, ch)));
  for (const op of opsB) a.apply(cloneOp(op));
  for (const op of opsA) b.apply(cloneOp(op));
  const ta = a.text(), tb = b.text();
  // Also test reverse-shuffled delivery onto a fresh 3rd replica C!
  const c = new {cls}("C");
  const mixed = [...opsA, ...opsB].reverse();
  for (const op of mixed) c.apply(cloneOp(op));
  check(ta === tb && tb === c.text() && (ta === "helloworld" || ta === "worldhello"),
    "non_interleaving:" + ta + "/" + tb + "/" + c.text());
}}

// 3. Causal out-of-order buffering: deliver entire word + delete in strict REVERSE order!
{{
  const src = new {cls}("S");
  const ops: any[] = [];
  ops.push(src.insert(0, "r"));
  ops.push(src.insert(1, "u"));
  ops.push(src.insert(2, "s"));
  ops.push(src.insert(3, "t"));
  ops.push(src.delete(1)); // "rst"
  const dst = new {cls}("D");
  for (const op of [...ops].reverse()) dst.apply(cloneOp(op));
  // Duplicate delivery must be 100% idempotent
  for (const op of ops) dst.apply(cloneOp(op));
  check(dst.text() === "rst", "reverse_causal_buffer:" + dst.text());
}}

// 4. Per-replica undo preserves concurrent remote edits inserted nearby!
{{
  const a = new {cls}("A"), b = new {cls}("B");
  const op1 = a.insert(0, "X");
  b.apply(cloneOp(op1));
  const opA2 = a.insert(1, "A");
  const opB2 = b.insert(1, "B");
  a.apply(cloneOp(opB2));
  b.apply(cloneOp(opA2));
  // Replica A undoes ONLY its own "A", leaving "X" and remote "B"!
  const opUndo = a.undo();
  b.apply(cloneOp(opUndo));
  check(opUndo !== null && a.text() === "XB" && b.text() === "XB",
    "undo_preserves_remote:" + a.text() + "/" + b.text());
}}

// 5. Concurrent delete vs undo/resurrect converges identically across all 4 replicas under arbitrary delivery order!
{{
  const a = new {cls}("A"), b = new {cls}("B");
  const o0 = a.insert(0, "P");
  const o1 = a.insert(1, "Q");
  b.apply(cloneOp(o0)); b.apply(cloneOp(o1));
  const dA = a.delete(0); // A deletes P
  const uA = a.undo();    // A resurrects P
  const dB = b.delete(0); // B concurrently deletes P
  // Deliver in opposite orders to 2 fresh observers
  const oX = new {cls}("X"), oY = new {cls}("Y");
  const all = [o0, o1, dA, uA, dB].map(cloneOp);
  for (const op of all) oX.apply(cloneOp(op));
  for (const op of [...all].reverse()) oY.apply(cloneOp(op));
  a.apply(cloneOp(dB));
  b.apply(cloneOp(dA)); b.apply(cloneOp(uA));
  check(a.text() === b.text() && b.text() === oX.text() && oX.text() === oY.text(),
    "concurrent_delete_undo_sec:" + a.text() + "/" + b.text() + "/" + oX.text() + "/" + oY.text());
}}

// 6. 60 randomized 4-replica out-of-order + duplicate delivery fuzz schedules (insert + delete + undo + redo)!
{{
  const rng = makeRng(202607);
  let fuzzOk = true;
  for (let trial = 0; trial < 60 && fuzzOk; trial++) {{
    const ids = ["R0", "R1", "R2", "R3"];
    const reps = ids.map(id => new {cls}(id));
    const queues: any[][] = [[], [], [], []];
    const allOps: any[] = [];
    for (let step = 0; step < 35; step++) {{
      const rIdx = Math.floor(rng() * 4);
      const r = reps[rIdx];
      // Randomly deliver 0..2 buffered remote ops out-of-order before local op
      for (let d = 0; d < 2 && queues[rIdx].length > 0; d++) {{
        if (rng() < 0.65) {{
          const pick = Math.floor(rng() * queues[rIdx].length);
          const [op] = queues[rIdx].splice(pick, 1);
          r.apply(cloneOp(op));
          if (rng() < 0.2) r.apply(cloneOp(op)); // duplicate!
        }}
      }}
      const act = rng();
      let op: any = null;
      const len = r.text().length;
      if (act < 0.50 || len === 0) {{
        const pos = Math.floor(rng() * (len + 1));
        const ch = String.fromCharCode(97 + Math.floor(rng() * 26));
        op = r.insert(pos, ch);
      }} else if (act < 0.72) {{
        const pos = Math.floor(rng() * len);
        op = r.delete(pos);
      }} else if (act < 0.88) {{
        op = r.undo();
      }} else {{
        op = r.redo();
      }}
      if (op !== null) {{
        const cop = cloneOp(op);
        allOps.push(cop);
        for (let j = 0; j < 4; j++) {{
          if (j !== rIdx) queues[j].push(cop);
        }}
      }}
    }}
    // Flush remaining queues in random order + check fresh 5th observer with fully shuffled allOps!
    for (let j = 0; j < 4; j++) {{
      while (queues[j].length > 0) {{
        const pick = Math.floor(rng() * queues[j].length);
        const [op] = queues[j].splice(pick, 1);
        reps[j].apply(cloneOp(op));
      }}
    }}
    const obs = new {cls}("OBS");
    const shuf = [...allOps];
    for (let i = shuf.length - 1; i > 0; i--) {{
      const j = Math.floor(rng() * (i + 1));
      [shuf[i], shuf[j]] = [shuf[j], shuf[i]];
    }}
    for (const op of shuf) obs.apply(cloneOp(op));
    const expected = reps[0].text();
    if (reps.some(r => r.text() !== expected) || obs.text() !== expected) {{
      fuzzOk = false;
      err = `fuzz_trial_${{trial}}_mismatch:` + reps.map(r => r.text()).join("|") + "|" + obs.text();
    }}
  }}
  check(fuzzOk, "sec_60_trials_4_replicas");
}}

// 7. Sequential multi-char insert in middle of existing text by two replicas stays non-interleaved!
{{
  const a = new {cls}("A"), b = new {cls}("B");
  const o0 = a.insert(0, "[");
  const o1 = a.insert(1, "]");
  b.apply(cloneOp(o0)); b.apply(cloneOp(o1));
  const opsA = [..."123"].map((ch, i) => cloneOp(a.insert(1 + i, ch)));
  const opsB = [..."xyz"].map((ch, i) => cloneOp(b.insert(1 + i, ch)));
  for (const op of opsB) a.apply(cloneOp(op));
  for (const op of opsA) b.apply(cloneOp(op));
  check(a.text() === b.text() && (a.text() === "[123xyz]" || a.text() === "[xyz123]"),
    "mid_doc_non_interleaving:" + a.text());
}}

console.log(JSON.stringify({{ ok: passed === total, passed, total, error: err }}));
'''
    return dict(kind="ts_exec", prompt=prompt, gold=cls, spec={"harness": harness, "total_tests": 7})


@_reg("extreme", "ts_parser_diff", "frontend_ts_ui", "coding_exec", "typescript")
def ts_parser_diff(r, b, d):
    return _ts_jsonpath_case(cal=False) if b == 0 else _ts_json_patch_case(cal=False)


@_reg("extreme_cal", "cal_ts_parser_diff", "frontend_ts_ui", "coding_exec", "typescript")
def cal_ts_parser_diff(r, b, d):
    return _ts_jsonpath_case(cal=True) if b == 0 else _ts_json_patch_case(cal=True)
