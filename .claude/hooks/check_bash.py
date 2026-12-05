"""PreToolUse hook for Bash: enforces two rules that used to be CLAUDE.md prose.
- Project Python runs (draft_analysis modules, pytest) must be wrapped in `timeout`: some fits take 8+ minutes.
- No `pkill -f` / `pgrep -f`: the pattern also matches the waiting command itself (a 13-minute hang happened).
Exit 2 blocks the call and shows stderr to Claude."""
import json
import re
import sys

cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
if re.search(r"\bp(kill|grep)\b[^|;&]*\s-\w*f", cmd):
    sys.exit(print("blocked: pkill -f / pgrep -f also match the waiting command; use a pid file or systemctl", file=sys.stderr) or 2)
if re.search(r"python[\d.]*\s.*\b(draft_analysis|pytest)\b", cmd) and not re.search(r"\btimeout\s+\d", cmd):
    sys.exit(print("blocked: wrap project Python runs in `timeout <seconds>` (keep each under ~10 minutes)", file=sys.stderr) or 2)
