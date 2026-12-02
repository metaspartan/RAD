use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskKind {
    HumanEval {
        entry_point: String,
        tests: String,
    },
    TerminalBench {
        setup_files: HashMap<String, String>,
        verify_script: String,
    },
    SweBench {
        repo_files: HashMap<String, String>,
        target_file: String,
        test_cmd: String,
    },
    Math {
        expected: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalTask {
    pub id: String,
    pub suite: String,
    pub prompt: String,
    pub spec: TaskKind,
}

pub fn load_tasks_jsonl(path: &Path) -> Result<Vec<EvalTask>> {
    let f = std::fs::File::open(path)?;
    let r = std::io::BufReader::new(f);
    let mut out = Vec::new();
    for line in r.lines() {
        let l = line?;
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        out.push(serde_json::from_str::<EvalTask>(t)?);
    }
    if out.is_empty() {
        return Err(anyhow!("no eval tasks found in {}", path.display()));
    }
    Ok(out)
}

pub fn builtin_humaneval() -> Vec<EvalTask> {
    vec![
        EvalTask {
            id: "HumanEval/0".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def has_close_elements(numbers: list[float], threshold: float) -> bool:` that returns True if any two elements in numbers are closer to each other than threshold, else False.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "has_close_elements".into(),
                tests: "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\nassert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False\nassert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True\nassert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.8) == False\nassert has_close_elements([1.1, 2.2, 3.1, 4.1, 5.1], 1.0) == True\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/3".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def below_zero(operations: list[int]) -> bool:` that starts with balance 0, applies each deposit/withdrawal in operations, and returns True if balance ever falls below 0, else False.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "below_zero".into(),
                tests: "assert below_zero([]) == False\nassert below_zero([1, 2, -3, 1, 2, -3]) == False\nassert below_zero([1, 2, -4, 5, 6]) == True\nassert below_zero([1, -1, 2, -2, 5, -5, 4, -5]) == True\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/5".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def intersperse(numbers: list[int], delimeter: int) -> list[int]:` that inserts delimeter between every two consecutive elements of numbers.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "intersperse".into(),
                tests: "assert intersperse([], 7) == []\nassert intersperse([5, 6, 3, 2], 8) == [5, 8, 6, 8, 3, 8, 2]\nassert intersperse([2, 2, 2], 2) == [2, 2, 2, 2, 2]\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/10".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def is_palindrome(text: str) -> bool:` returning True if text is a palindrome (exact match with its reverse) and False otherwise.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "is_palindrome".into(),
                tests: "assert is_palindrome('') == True\nassert is_palindrome('aba') == True\nassert is_palindrome('aaaaa') == True\nassert is_palindrome('zbcd') == False\nassert is_palindrome('xywyx') == True\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/20".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` that merges all overlapping [start, end] intervals and returns them sorted by start.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "merge_intervals".into(),
                tests: "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/30".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def validate_brackets(s: str) -> bool:` returning True if brackets (), [], {} in string s are properly balanced and nested, else False.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "validate_brackets".into(),
                tests: "assert validate_brackets('()[]{}') == True\nassert validate_brackets('([{}])') == True\nassert validate_brackets('(]') == False\nassert validate_brackets('([)]') == False\nassert validate_brackets('') == True\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/40".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def longest_common_prefix(strs: list[str]) -> str:` returning the longest common prefix string amongst an array of strings, or empty string if none.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "longest_common_prefix".into(),
                tests: "assert longest_common_prefix(['flower','flow','flight']) == 'fl'\nassert longest_common_prefix(['dog','racecar','car']) == ''\nassert longest_common_prefix([]) == ''\nassert longest_common_prefix(['abc','abc']) == 'abc'\n".into(),
            },
        },
        EvalTask {
            id: "HumanEval/50".into(),
            suite: "humaneval".into(),
            prompt: "Write ONLY valid Python code defining `def fib(n: int) -> int:` returning the n-th Fibonacci number iteratively with fib(0)=0, fib(1)=1, handling n up to 50 quickly.".into(),
            spec: TaskKind::HumanEval {
                entry_point: "fib".into(),
                tests: "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(30) == 832040\n".into(),
            },
        },
    ]
}

pub fn builtin_terminal_bench() -> Vec<EvalTask> {
    let mut f1 = HashMap::new();
    f1.insert("access.log".into(), "10.0.0.1 GET /a\n10.0.0.2 GET /b\n10.0.0.1 GET /c\n10.0.0.3 GET /d\n10.0.0.1 GET /e\n10.0.0.2 GET /f\n".into());

    let mut f2 = HashMap::new();
    f2.insert("sales.csv".into(), "region,amount\nnorth,100\nsouth,250\nnorth,150\nwest,50\nsouth,100\n".into());

    let mut f3 = HashMap::new();
    f3.insert("src/a.txt".into(), "hello world\n".into());
    f3.insert("src/b.log".into(), "error: disk full\n".into());
    f3.insert("src/c.log".into(), "info: ok\n".into());

    let mut f4 = HashMap::new();
    f4.insert("data.json".into(), "{\"items\":[{\"name\":\"alpha\",\"score\":12},{\"name\":\"beta\",\"score\":45},{\"name\":\"gamma\",\"score\":30}]}\n".into());

    vec![
        EvalTask {
            id: "TB4/top-ip".into(),
            suite: "terminal-bench".into(),
            prompt: "Write ONLY a bash script (in a ```bash block) that reads `access.log` in the current directory and writes the single most frequent IP address (column 1) to `top_ip.txt` with no extra spaces or counts.".into(),
            spec: TaskKind::TerminalBench {
                setup_files: f1,
                verify_script: "test \"$(tr -d ' \\r\\n' < top_ip.txt)\" = \"10.0.0.1\"".into(),
            },
        },
        EvalTask {
            id: "TB4/csv-sum".into(),
            suite: "terminal-bench".into(),
            prompt: "Write ONLY a bash script (in a ```bash block) that reads `sales.csv` (header `region,amount`) in the current directory and writes the total numeric sum of the `amount` column (e.g. `650`) to `total.txt`.".into(),
            spec: TaskKind::TerminalBench {
                setup_files: f2,
                verify_script: "test \"$(tr -d ' \\r\\n' < total.txt)\" = \"650\"".into(),
            },
        },
        EvalTask {
            id: "TB4/find-logs".into(),
            suite: "terminal-bench".into(),
            prompt: "Write ONLY a bash script (in a ```bash block) that finds all `.log` files under `src/` and writes the count of `.log` files (just an integer) to `count.txt`.".into(),
            spec: TaskKind::TerminalBench {
                setup_files: f3,
                verify_script: "test \"$(tr -d ' \\r\\n' < count.txt)\" = \"2\"".into(),
            },
        },
        EvalTask {
            id: "TB4/json-max".into(),
            suite: "terminal-bench".into(),
            prompt: "Write ONLY a bash script (in a ```bash block, python3 is available) that reads `data.json` and writes the `name` of the item with the highest `score` to `winner.txt`.".into(),
            spec: TaskKind::TerminalBench {
                setup_files: f4,
                verify_script: "test \"$(tr -d ' \\r\\n' < winner.txt)\" = \"beta\"".into(),
            },
        },
    ]
}

pub fn builtin_swe_bench() -> Vec<EvalTask> {
    let mut r1 = HashMap::new();
    r1.insert(
        "cache.py".into(),
        "class LruCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n        self.order = []\n    def get(self, k):\n        if k not in self.data:\n            return None\n        return self.data[k]\n    def put(self, k, v):\n        if k in self.data:\n            self.data[k] = v\n            return\n        if len(self.order) >= self.cap:\n            old = self.order.pop(0)\n            del self.data[old]\n        self.data[k] = v\n        self.order.append(k)\n".into(),
    );
    r1.insert(
        "test_cache.py".into(),
        "from cache import LruCache\nc = LruCache(2)\nc.put('a', 1)\nc.put('b', 2)\nassert c.get('a') == 1\nc.put('c', 3)\nassert c.get('a') == 1, 'a was recently accessed and must not be evicted'\nassert c.get('b') is None, 'b should have been evicted'\nassert c.get('c') == 3\nc.put('a', 10)\nc.put('d', 4)\nassert c.get('a') == 10\nassert c.get('c') is None\nprint('PASS')\n".into(),
    );

    let mut r2 = HashMap::new();
    r2.insert(
        "rate_limiter.py".into(),
        "class TokenBucket:\n    def __init__(self, rate, capacity):\n        self.rate = rate\n        self.capacity = capacity\n        self.tokens = capacity\n        self.last = 0.0\n    def allow(self, now, cost=1.0):\n        elapsed = now - self.last\n        self.tokens = self.tokens + elapsed * self.rate\n        self.last = now\n        if self.tokens >= cost:\n            self.tokens -= cost\n            return True\n        return False\n".into(),
    );
    r2.insert(
        "test_rl.py".into(),
        "from rate_limiter import TokenBucket\ntb = TokenBucket(rate=1.0, capacity=2.0)\nassert tb.allow(100.0, 2.0) == True\nassert tb.allow(100.0, 1.0) == False, 'tokens must be clamped to capacity'\nassert tb.allow(101.0, 1.0) == True\nassert tb.allow(101.0, 1.0) == False\nprint('PASS')\n".into(),
    );

    let mut r3 = HashMap::new();
    r3.insert(
        "parser.py".into(),
        "def parse_kv(text):\n    out = {}\n    for line in text.splitlines():\n        line = line.strip()\n        if not line or line.startswith('#'):\n            continue\n        k, v = line.split('=')\n        out[k.strip()] = v.strip()\n    return out\n".into(),
    );
    r3.insert(
        "test_parser.py".into(),
        "from parser import parse_kv\nres = parse_kv('url=https://a.com?x=1&y=2\\n# comment\\nkey = val=ue\\n')\nassert res['url'] == 'https://a.com?x=1&y=2'\nassert res['key'] == 'val=ue'\nprint('PASS')\n".into(),
    );

    vec![
        EvalTask {
            id: "SWE-Lite/lru-eviction".into(),
            suite: "swe-bench".into(),
            prompt: "Bug in `cache.py`: `LruCache.get(k)` and `LruCache.put(k, v)` fail to mark existing keys as most-recently-used, causing active keys to be evicted early. Here is `cache.py`:\n```python\nclass LruCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n        self.order = []\n    def get(self, k):\n        if k not in self.data:\n            return None\n        return self.data[k]\n    def put(self, k, v):\n        if k in self.data:\n            self.data[k] = v\n            return\n        if len(self.order) >= self.cap:\n            old = self.order.pop(0)\n            del self.data[old]\n        self.data[k] = v\n        self.order.append(k)\n```\nOutput ONLY the complete fixed `cache.py` inside a ```python block.".into(),
            spec: TaskKind::SweBench {
                repo_files: r1,
                target_file: "cache.py".into(),
                test_cmd: "python3 test_cache.py".into(),
            },
        },
        EvalTask {
            id: "SWE-Lite/token-bucket-clamp".into(),
            suite: "swe-bench".into(),
            prompt: "Bug in `rate_limiter.py`: `TokenBucket.allow` fails to cap refilled tokens at `self.capacity` (and ignores negative elapsed time). Here is `rate_limiter.py`:\n```python\nclass TokenBucket:\n    def __init__(self, rate, capacity):\n        self.rate = rate\n        self.capacity = capacity\n        self.tokens = capacity\n        self.last = 0.0\n    def allow(self, now, cost=1.0):\n        elapsed = now - self.last\n        self.tokens = self.tokens + elapsed * self.rate\n        self.last = now\n        if self.tokens >= cost:\n            self.tokens -= cost\n            return True\n        return False\n```\nOutput ONLY the complete fixed `rate_limiter.py` inside a ```python block.".into(),
            spec: TaskKind::SweBench {
                repo_files: r2,
                target_file: "rate_limiter.py".into(),
                test_cmd: "python3 test_rl.py".into(),
            },
        },
        EvalTask {
            id: "SWE-Lite/kv-split-once".into(),
            suite: "swe-bench".into(),
            prompt: "Bug in `parser.py`: `line.split('=')` crashes with ValueError when values contain `=` (like URLs). Here is `parser.py`:\n```python\ndef parse_kv(text):\n    out = {}\n    for line in text.splitlines():\n        line = line.strip()\n        if not line or line.startswith('#'):\n            continue\n        k, v = line.split('=')\n        out[k.strip()] = v.strip()\n    return out\n```\nOutput ONLY the complete fixed `parser.py` inside a ```python block.".into(),
            spec: TaskKind::SweBench {
                repo_files: r3,
                target_file: "parser.py".into(),
                test_cmd: "python3 test_parser.py".into(),
            },
        },
    ]
}

pub fn builtin_gsm8k() -> Vec<EvalTask> {
    vec![
        EvalTask {
            id: "GSM8K/1".into(),
            suite: "gsm8k".into(),
            prompt: "A train travels 180 miles in 3 hours, then increases its speed by 15 mph and travels for 2 more hours. What is the total distance in miles? End your answer with `FINAL: <number>`.".into(),
            spec: TaskKind::Math { expected: "330".into() },
        },
        EvalTask {
            id: "GSM8K/2".into(),
            suite: "gsm8k".into(),
            prompt: "A store buys 40 shirts at $12 each. It sells 25 shirts at $20 each and the remaining 15 shirts at $15 each. What is the net profit in dollars? End your answer with `FINAL: <number>`.".into(),
            spec: TaskKind::Math { expected: "245".into() },
        },
        EvalTask {
            id: "GSM8K/3".into(),
            suite: "gsm8k".into(),
            prompt: "A server processes 240 tokens per second per GPU across 4 GPUs for 15 seconds. How many total tokens are processed? End your answer with `FINAL: <number>`.".into(),
            spec: TaskKind::Math { expected: "14400".into() },
        },
        EvalTask {
            id: "GSM8K/4".into(),
            suite: "gsm8k".into(),
            prompt: "Maria has 3 times as many apples as Tom. Together they have 48 apples. How many apples does Maria have? End your answer with `FINAL: <number>`.".into(),
            spec: TaskKind::Math { expected: "36".into() },
        },
    ]
}

pub fn tasks_for_suites(suites: &[String]) -> Vec<EvalTask> {
    let mut out = Vec::new();
    for s in suites {
        match s.to_ascii_lowercase().as_str() {
            "humaneval" | "he" => out.extend(builtin_humaneval()),
            "terminal-bench" | "terminal_bench" | "tb" | "tb3" | "tb4" => out.extend(builtin_terminal_bench()),
            "swe-bench" | "swe_bench" | "swe" | "swe-lite" => out.extend(builtin_swe_bench()),
            "gsm8k" | "math" => out.extend(builtin_gsm8k()),
            "all" => {
                out.extend(builtin_humaneval());
                out.extend(builtin_terminal_bench());
                out.extend(builtin_swe_bench());
                out.extend(builtin_gsm8k());
            }
            _ => {}
        }
    }
    out
}
