use anyhow::{anyhow, Result};
use rad_core::Tokenizer;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainExample {
    #[serde(default)]
    pub messages: Vec<TrainMessage>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub completion: Option<String>,
    #[serde(default)]
    pub teacher: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TokenizedExample {
    pub tokens: Vec<i32>,
    pub assistant_start: usize,
}

pub fn builtin_distill_prompts() -> Vec<String> {
    vec![
        "Write a Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` that returns True if any two numbers are closer than threshold.".into(),
        "Write a Python function `separate_paren_groups(paren_string: str) -> list[str]` that separates balanced parenthesis groups ignoring spaces.".into(),
        "Write a Python function `truncate_number(number: float) -> float` returning the decimal part of a positive float.".into(),
        "Write a Python function `below_zero(operations: list[int]) -> bool` returning True if running balance ever drops below zero.".into(),
        "Write a Python function `mean_absolute_deviation(numbers: list[float]) -> float` computing MAD around the mean.".into(),
        "Write a Python function `intersperse(numbers: list[int], delimiter: int) -> list[int]` inserting delimiter between every pair.".into(),
        "Write a Python function `is_palindrome(s: str) -> bool` checking alphanumeric palindrome case-insensitively.".into(),
        "Write a Python function `longest_common_prefix(strs: list[str]) -> str` returning the longest common prefix.".into(),
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging overlapping intervals.".into(),
        "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the k most frequent integers.".into(),
        "Write a bash one-liner to find all `.log` files larger than 10MB modified in the last 7 days and print their sizes sorted descending.".into(),
        "Write a bash command to count unique IPv4 addresses in column 1 of `access.log` and display the top 5 with counts.".into(),
        "Write a git command sequence to interactively squash the last 3 commits on the current branch into a single clean commit without losing staged changes.".into(),
        "Write a concise Python script using only stdlib to parse a CSV file `sales.csv` with columns `region,amount` and print total amount per region sorted descending.".into(),
        "Write a Rust function `pub fn binary_search_first(arr: &[i32], target: i32) -> Option<usize>` returning the first index of target in a sorted slice.".into(),
        "Write a Python function `validate_brackets(s: str) -> bool` verifying balanced (), [], {} brackets.".into(),
        "Explain step by step how to solve: A train travels 180 miles in 3 hours, then increases speed by 15 mph for 2 more hours. What is the total distance?".into(),
        "Explain step by step how to solve: A store buys 40 shirts at $12 each, sells 25 at $20 each and the rest at $15 each. What is the net profit?".into(),
        "Write a concise SQL query to return the top 3 departments by average salary from tables `employees(id, dept_id, salary)` and `departments(id, name)`.".into(),
        "Given a Python function `def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)`, rewrite it in O(n) time and O(1) space.".into(),
    ]
}

pub fn load_jsonl(path: &Path) -> Result<Vec<TrainExample>> {
    let f = std::fs::File::open(path)?;
    let reader = std::io::BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines() {
        let l = line?;
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        let ex: TrainExample = serde_json::from_str(t)?;
        out.push(ex);
    }
    if out.is_empty() {
        return Err(anyhow!("dataset {} contains no examples", path.display()));
    }
    Ok(out)
}

pub fn save_jsonl(path: &Path, examples: &[TrainExample]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut f = std::fs::File::create(path)?;
    for ex in examples {
        writeln!(f, "{}", serde_json::to_string(ex)?)?;
    }
    Ok(())
}

pub fn format_inkling_sft(ex: &TrainExample) -> (String, String) {
    let mut prefix = String::from("<|startoftext|>");
    let mut assistant = String::new();
    if !ex.messages.is_empty() {
        let last_asst = ex.messages.iter().rposition(|m| m.role == "assistant");
        for (i, m) in ex.messages.iter().enumerate() {
            if Some(i) == last_asst {
                prefix.push_str("<|start|>assistant<|channel|>final<|message|>");
                assistant.push_str(m.content.trim());
                assistant.push_str("<|return|>");
            } else {
                prefix.push_str("<|start|>");
                prefix.push_str(&m.role);
                prefix.push_str("<|message|>");
                prefix.push_str(m.content.trim());
                prefix.push_str("<|end|>");
            }
        }
    } else if let (Some(ref p), Some(ref c)) = (&ex.prompt, &ex.completion) {
        prefix.push_str("<|start|>user<|message|>");
        prefix.push_str(p.trim());
        prefix.push_str("<|end|><|start|>assistant<|channel|>final<|message|>");
        assistant.push_str(c.trim());
        assistant.push_str("<|return|>");
    }
    (prefix, assistant)
}

pub fn tokenize_examples(
    examples: &[TrainExample],
    tokenizer: &Tokenizer,
    max_seq_len: usize,
) -> Result<Vec<TokenizedExample>> {
    let mut out = Vec::with_capacity(examples.len());
    for ex in examples {
        let (prefix, assistant) = format_inkling_sft(ex);
        if assistant.is_empty() {
            continue;
        }
        let p_enc = tokenizer.encode(prefix, false).map_err(|e| anyhow!("{e}"))?;
        let a_enc = tokenizer.encode(assistant, false).map_err(|e| anyhow!("{e}"))?;
        let mut tokens: Vec<i32> = p_enc.get_ids().iter().map(|&x| x as i32).collect();
        let assistant_start = tokens.len();
        tokens.extend(a_enc.get_ids().iter().map(|&x| x as i32));
        if tokens.len() > max_seq_len {
            tokens.truncate(max_seq_len);
        }
        if tokens.len() > assistant_start + 1 {
            out.push(TokenizedExample {
                tokens,
                assistant_start,
            });
        }
    }
    if out.is_empty() {
        return Err(anyhow!("no valid tokenized training examples"));
    }
    Ok(out)
}
