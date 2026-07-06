"""Loop-guard v1 (Layer 0).

A cheap, 100%-benchmark-agnostic heuristic — the accepted v1 (we do NOT rabbit-hole on perfect
detection). Two complementary checks:

  1. EXACT-REPEAT: the same (tool, args) called more than `max_exact` times -> a hard loop.
  2. TARGET-TOUCH: the same TARGET (a file/path/program), touched more than `max_target` times
     regardless of WHICH tool/method — catches "re-reading a file 10 different ways".

When either fires we don't run the call; the harness substitutes a reflect-nudge instead.
"""
import json


class LoopGuard:
    def __init__(self, max_exact: int = 2, max_target: int = 8):
        self.max_exact = max_exact
        self.max_target = max_target
        self.exact: dict = {}
        self.target: dict = {}

    @staticmethod
    def target_of(name, args) -> str:
        """The most identity-bearing arg = the 'target' the action is about."""
        if isinstance(args, dict):
            for k in ("path", "file", "filename", "initial_program", "evaluator"):
                if args.get(k):
                    return f"{k}={args[k]}"
            if args.get("command"):
                return f"command={args['command']}"
        return json.dumps(args, sort_keys=True, default=str)

    def check(self, name, args):
        """Return a reason string if this call should be BLOCKED (nudge instead), else None."""
        if name in ("finish", "poll_cua_job"):
            return None          # polling a detached job is legitimately repeated — never block it
        ek = (name, json.dumps(args, sort_keys=True, default=str))
        self.exact[ek] = self.exact.get(ek, 0) + 1
        if self.exact[ek] > self.max_exact:
            return f"exact repeat: {name} called {self.exact[ek]}x with identical args"
        tk = self.target_of(name, args)
        self.target[tk] = self.target.get(tk, 0) + 1
        if self.target[tk] > self.max_target:
            return f"target touched {self.target[tk]}x regardless of method: {tk}"
        return None
