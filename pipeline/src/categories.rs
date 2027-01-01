//! Loading and validation of `english/categories.json`.
//!
//! That file is the contract: the category list, the per-category intents,
//! and the numeric rules. The pipeline reads its limits from the file
//! instead of hardcoding them (the synth1 `campaign.json` pattern), so
//! retuning a threshold is a data edit, not a rebuild.

use crate::json::Value;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Rules {
    pub assistant_words_min: i64,
    pub assistant_words_max: i64,
    pub user_words_max: i64,
    pub max_chars_per_turn: i64,
    pub max_turns: i64,
    pub dedup_at_append: bool,
    pub shingle_size: usize,
    pub dedup_scope: String,
    pub near_dup_similarity: f64,
    pub opener_share_ceiling: f64,
    pub zero_overlap_ceiling: f64,
    pub skeleton_similarity: f64,
    pub block_skeleton_similarity: f64,
    pub batch_max_so_share: f64,
    pub batch_max_article_opener_share: f64,
    pub batch_max_single_sentence_share: f64,
    pub batch_min_long_reply_share: f64,
    pub batch_long_reply_words: i64,
    pub batch_min_test_share: f64,
    pub batch_max_fragment_user_share: f64,
    pub batch_max_main_only_share: f64,
    pub ffi_allowed_categories: Vec<String>,
    pub ffi_requires_tests: bool,
    pub min_rows_for_frame_check: i64,
    pub ban_is_frame_default: bool,
    pub system_enabled: bool,
    pub system_allowed_categories: Vec<String>,
    pub max_system_chars: i64,
    pub thinking_enabled: bool,
    pub thinking_max_words: i64,
    pub id_prefix: String,
    pub fence_required: bool,
    pub allow_blocks_banned: bool,
    pub std_only: bool,
    pub code_enabled: bool,
    pub code_check_enabled: bool,
    pub max_code_chars: i64,
    pub code_lang: String,
    pub code_edition: String,
    pub code_check_values: Vec<String>,
    pub code_forbidden_crates: Vec<String>,
}

impl Default for Rules {
    fn default() -> Self {
        Rules {
            assistant_words_min: 8,
            assistant_words_max: 30,
            user_words_max: 40,
            max_chars_per_turn: 600,
            max_turns: 10,
            dedup_at_append: true,
            shingle_size: 3,
            dedup_scope: "corpus".to_string(),
            near_dup_similarity: 0.39,
            opener_share_ceiling: 0.12,
            zero_overlap_ceiling: 0.15,
            skeleton_similarity: 0.60,
            block_skeleton_similarity: 0.80,
            batch_max_so_share: 0.25,
            batch_max_article_opener_share: 0.25,
            batch_max_single_sentence_share: 0.65,
            batch_min_long_reply_share: 0.0,
            batch_long_reply_words: 45,
            batch_min_test_share: 0.0,
            batch_max_fragment_user_share: 0.10,
            batch_max_main_only_share: 1.0,
            ffi_allowed_categories: Vec::new(),
            ffi_requires_tests: false,
            min_rows_for_frame_check: 10,
            ban_is_frame_default: false,
            system_enabled: false,
            system_allowed_categories: Vec::new(),
            max_system_chars: 4000,
            thinking_enabled: false,
            thinking_max_words: 30,
            id_prefix: "en".to_string(),
            fence_required: false,
            allow_blocks_banned: false,
            std_only: false,
            code_enabled: false,
            code_check_enabled: false,
            max_code_chars: 2000,
            code_lang: "rust".to_string(),
            code_edition: "2021".to_string(),
            code_check_values: vec!["pass".to_string(), "reject".to_string()],
            code_forbidden_crates: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Category {
    pub name: String,
    pub file: String,
    pub group: String,
    pub weight: f64,
    pub target_rows: i64,
    pub cap_rows: i64,
    pub intents: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Categories {
    pub rules: Rules,
    pub categories: Vec<Category>,
}

impl Categories {
    pub fn find(&self, name: &str) -> Option<&Category> {
        self.categories.iter().find(|c| c.name == name)
    }
}

pub fn is_slug(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    s.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

pub fn is_token(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && s.chars().next().is_some_and(|c| c.is_ascii_lowercase())
}

fn err(errors: &mut Vec<String>, msg: String) {
    errors.push(msg);
}

fn check_keys(errors: &mut Vec<String>, where_: &str, obj: &[(String, Value)], allowed: &[&str]) {
    for (k, _) in obj {
        if !allowed.contains(&k.as_str()) {
            err(errors, format!("{where_}: unknown key {k:?}"));
        }
    }
}

fn req_str<'a>(
    errors: &mut Vec<String>,
    where_: &str,
    obj: &'a [(String, Value)],
    key: &str,
) -> Option<&'a str> {
    match obj.iter().find(|(k, _)| k == key).map(|(_, v)| v) {
        Some(Value::Str(s)) => Some(s),
        Some(_) => {
            err(errors, format!("{where_}: {key} must be a string"));
            None
        }
        None => {
            err(errors, format!("{where_}: missing {key}"));
            None
        }
    }
}

pub fn load_file(path: &Path) -> Result<(Categories, Value), String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let v = crate::json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let cats = parse(&v).map_err(|es| es.join("\n"))?;
    Ok((cats, v))
}

pub fn parse(root: &Value) -> Result<Categories, Vec<String>> {
    let mut errors: Vec<String> = Vec::new();
    let obj = match root.as_obj() {
        Some(o) => o,
        None => return Err(vec!["categories.json: root must be an object".to_string()]),
    };
    check_keys(
        &mut errors,
        "categories.json",
        obj,
        &[
            "version",
            "domain",
            "voice",
            "id_prefix",
            "row_schema",
            "default_target_rows",
            "notes",
            "rules",
            "groups",
            "categories",
        ],
    );

    let version = match root.get("version").and_then(Value::as_i64) {
        Some(v) => v,
        _ => {
            err(
                &mut errors,
                "categories.json: version must be an integer".into(),
            );
            0
        }
    };
    if version != 1 {
        err(
            &mut errors,
            format!("categories.json: unsupported version {version} (want 1)"),
        );
    }

    // Dataset id prefix ("en" for english, "rs" for rust); default en.
    let mut id_prefix = "en".to_string();
    if let Some(p) = root.get("id_prefix") {
        match p.as_str() {
            Some(s) if is_token(s) => id_prefix = s.to_string(),
            _ => err(
                &mut errors,
                "categories.json: id_prefix must be a token".into(),
            ),
        }
    }

    // The base schema, optionally extended with thinking and/or code
    // fields. Extensions stay off until row_schema (or rules) enables
    // them for this dataset.
    let expected_schema = ["id", "category", "intent", "difficulty", "turns"];
    let mut system_enabled_schema = false;
    let mut thinking_enabled_schema = false;
    let mut code_enabled_schema = false;
    let mut code_check_enabled_schema = false;
    match root.get("row_schema").and_then(Value::as_arr) {
        Some(items) => {
            let got: Vec<Option<&str>> = items.iter().map(Value::as_str).collect();
            let want: Vec<Option<&str>> = expected_schema.iter().map(|s| Some(*s)).collect();
            let extras_ok = got.len() >= want.len()
                && got[..want.len()] == want[..]
                && got[want.len()..].iter().all(|e| {
                    matches!(
                        *e,
                        Some("system") | Some("thinking") | Some("code") | Some("code_check")
                    )
                })
                && {
                    // No duplicate extension keys.
                    let mut seen: Vec<Option<&str>> = Vec::new();
                    got[want.len()..].iter().all(|e| {
                        if seen.contains(e) {
                            false
                        } else {
                            seen.push(*e);
                            true
                        }
                    })
                };
            if extras_ok {
                system_enabled_schema = got.contains(&Some("system"));
                thinking_enabled_schema = got.contains(&Some("thinking"));
                code_enabled_schema = got.contains(&Some("code"));
                code_check_enabled_schema = got.contains(&Some("code_check"));
            } else {
                err(
                    &mut errors,
                    format!(
                        "categories.json: row_schema is {got:?}, pipeline expects {expected_schema:?} plus any of system/thinking/code/code_check"
                    ),
                );
            }
        }
        _ => err(
            &mut errors,
            "categories.json: row_schema must be an array".into(),
        ),
    }

    let default_target_rows = match root.get("default_target_rows") {
        None => 0,
        Some(v) => match v.as_i64() {
            Some(x) => x,
            None => {
                err(
                    &mut errors,
                    "categories.json: default_target_rows must be a whole number".into(),
                );
                0
            }
        },
    };

    // Rules, with per-field defaults.
    let mut rules = Rules {
        system_enabled: system_enabled_schema,
        ..Rules::default()
    };
    if let Some(robj) = root.get("rules").and_then(Value::as_obj) {
        check_keys(
            &mut errors,
            "rules",
            robj,
            &[
                "assistant_words_min",
                "assistant_words_max",
                "user_words_max",
                "max_chars_per_turn",
                "max_turns",
                "dedup_at_append",
                "shingle_size",
                "dedup_scope",
                "near_dup_similarity",
                "opener_share_ceiling",
                "zero_overlap_ceiling",
                "skeleton_similarity",
                "block_skeleton_similarity",
                "batch_max_so_share",
                "batch_max_article_opener_share",
                "batch_max_single_sentence_share",
                "batch_min_long_reply_share",
                "batch_long_reply_words",
                "batch_min_test_share",
                "batch_max_fragment_user_share",
                "batch_max_main_only_share",
                "ffi_allowed_categories",
                "ffi_requires_tests",
                "system_allowed_categories",
                "min_rows_for_frame_check",
                "ban_is_frame_default",
                "max_system_chars",
                "thinking_max_words",
                "fence_required",
                "allow_blocks_banned",
                "std_only",
                "max_code_chars",
                "code_field",
                "code_check_field",
                "code_check_values",
                "code_lang",
                "code_edition",
                "code_forbidden_crates",
            ],
        );
        fn rule_i64(root: &Value, k: &str, cur: i64, errors: &mut Vec<String>) -> i64 {
            match root.get("rules").and_then(|r| r.get(k)) {
                None => cur,
                Some(v) => match v.as_i64() {
                    Some(x) => x,
                    None => {
                        errors.push(format!("rules.{k}: must be a whole number"));
                        cur
                    }
                },
            }
        }
        fn rule_f64(root: &Value, k: &str, cur: f64, errors: &mut Vec<String>) -> f64 {
            match root.get("rules").and_then(|r| r.get(k)) {
                None => cur,
                Some(v) => match v.as_f64() {
                    Some(x) => x,
                    None => {
                        errors.push(format!("rules.{k}: must be a number"));
                        cur
                    }
                },
            }
        }
        rules.assistant_words_min = rule_i64(
            root,
            "assistant_words_min",
            rules.assistant_words_min,
            &mut errors,
        );
        rules.assistant_words_max = rule_i64(
            root,
            "assistant_words_max",
            rules.assistant_words_max,
            &mut errors,
        );
        rules.user_words_max = rule_i64(root, "user_words_max", rules.user_words_max, &mut errors);
        rules.max_chars_per_turn = rule_i64(
            root,
            "max_chars_per_turn",
            rules.max_chars_per_turn,
            &mut errors,
        );
        rules.max_turns = rule_i64(root, "max_turns", rules.max_turns, &mut errors);
        rules.near_dup_similarity = rule_f64(
            root,
            "near_dup_similarity",
            rules.near_dup_similarity,
            &mut errors,
        );
        rules.opener_share_ceiling = rule_f64(
            root,
            "opener_share_ceiling",
            rules.opener_share_ceiling,
            &mut errors,
        );
        rules.zero_overlap_ceiling = rule_f64(
            root,
            "zero_overlap_ceiling",
            rules.zero_overlap_ceiling,
            &mut errors,
        );
        rules.skeleton_similarity = rule_f64(
            root,
            "skeleton_similarity",
            rules.skeleton_similarity,
            &mut errors,
        );
        rules.block_skeleton_similarity = rule_f64(
            root,
            "block_skeleton_similarity",
            rules.block_skeleton_similarity,
            &mut errors,
        );
        rules.batch_max_so_share = rule_f64(
            root,
            "batch_max_so_share",
            rules.batch_max_so_share,
            &mut errors,
        );
        rules.batch_max_article_opener_share = rule_f64(
            root,
            "batch_max_article_opener_share",
            rules.batch_max_article_opener_share,
            &mut errors,
        );
        rules.batch_max_single_sentence_share = rule_f64(
            root,
            "batch_max_single_sentence_share",
            rules.batch_max_single_sentence_share,
            &mut errors,
        );
        rules.batch_min_long_reply_share = rule_f64(
            root,
            "batch_min_long_reply_share",
            rules.batch_min_long_reply_share,
            &mut errors,
        );
        rules.batch_long_reply_words = rule_i64(
            root,
            "batch_long_reply_words",
            rules.batch_long_reply_words,
            &mut errors,
        );
        rules.batch_min_test_share = rule_f64(
            root,
            "batch_min_test_share",
            rules.batch_min_test_share,
            &mut errors,
        );
        rules.batch_max_fragment_user_share = rule_f64(
            root,
            "batch_max_fragment_user_share",
            rules.batch_max_fragment_user_share,
            &mut errors,
        );
        rules.batch_max_main_only_share = rule_f64(
            root,
            "batch_max_main_only_share",
            rules.batch_max_main_only_share,
            &mut errors,
        );
        rules.min_rows_for_frame_check = rule_i64(
            root,
            "min_rows_for_frame_check",
            rules.min_rows_for_frame_check,
            &mut errors,
        );
        rules.max_system_chars = rule_i64(
            root,
            "max_system_chars",
            rules.max_system_chars,
            &mut errors,
        );
        rules.thinking_enabled = thinking_enabled_schema;
        rules.thinking_max_words = rule_i64(
            root,
            "thinking_max_words",
            rules.thinking_max_words,
            &mut errors,
        );
        let mut code_field_flag = false;
        let mut code_check_field_flag = false;
        for key in [
            "fence_required",
            "allow_blocks_banned",
            "std_only",
            "code_field",
            "code_check_field",
            "ffi_requires_tests",
        ] {
            if let Some(v) = root.get("rules").and_then(|r| r.get(key)) {
                match v {
                    Value::Bool(x) => match key {
                        "fence_required" => rules.fence_required = *x,
                        "allow_blocks_banned" => rules.allow_blocks_banned = *x,
                        "code_field" => code_field_flag = *x,
                        "code_check_field" => code_check_field_flag = *x,
                        "ffi_requires_tests" => rules.ffi_requires_tests = *x,
                        _ => rules.std_only = *x,
                    },
                    _ => err(&mut errors, format!("rules: {key} must be a boolean")),
                }
            }
        }
        rules.code_enabled = code_enabled_schema || code_field_flag;
        rules.code_check_enabled = code_check_enabled_schema || code_check_field_flag;
        rules.max_code_chars = rule_i64(root, "max_code_chars", rules.max_code_chars, &mut errors);
        if let Some(s) = root
            .get("rules")
            .and_then(|r| r.get("code_lang"))
            .and_then(Value::as_str)
        {
            rules.code_lang = s.to_string();
        }
        if rules.code_lang != "rust" {
            err(
                &mut errors,
                format!(
                    "rules: code_lang {:?} unsupported (only \"rust\")",
                    rules.code_lang
                ),
            );
        }
        match root.get("rules").and_then(|r| r.get("code_edition")) {
            Some(Value::Num(n)) => rules.code_edition = n.clone(),
            Some(Value::Str(s)) => rules.code_edition = s.clone(),
            Some(_) => err(
                &mut errors,
                "rules: code_edition must be a number or string".into(),
            ),
            None => {}
        }
        if let Some(vals) = root
            .get("rules")
            .and_then(|r| r.get("code_check_values"))
            .and_then(Value::as_arr)
        {
            let mut parsed: Vec<String> = Vec::new();
            for v in vals {
                match v.as_str() {
                    Some(s) if is_token(s) => parsed.push(s.to_string()),
                    _ => err(
                        &mut errors,
                        "rules: code_check_values must be tokens".into(),
                    ),
                }
            }
            if !parsed.is_empty() {
                rules.code_check_values = parsed;
            }
        }
        if let Some(crates) = root
            .get("rules")
            .and_then(|r| r.get("code_forbidden_crates"))
            .and_then(Value::as_arr)
        {
            for v in crates {
                match v.as_str() {
                    Some(s) if is_token(s) => rules.code_forbidden_crates.push(s.to_string()),
                    _ => err(
                        &mut errors,
                        "rules: code_forbidden_crates must be tokens".into(),
                    ),
                }
            }
        }
        // Categories allowed to carry a system prompt. An empty list
        // leaves the field usable in every category that enables it.
        if let Some(names) = root
            .get("rules")
            .and_then(|r| r.get("system_allowed_categories"))
            .and_then(Value::as_arr)
        {
            for v in names {
                match v.as_str() {
                    Some(s)
                        if is_token(s)
                            && !rules.system_allowed_categories.iter().any(|c| c == s) =>
                    {
                        rules.system_allowed_categories.push(s.to_string())
                    }
                    _ => err(
                        &mut errors,
                        "rules: system_allowed_categories must be unique tokens".into(),
                    ),
                }
            }
        }
        // Categories allowed to show FFI or unsafe in a Rust block. An
        // empty list keeps the FFI law off (the English lane).
        if let Some(names) = root
            .get("rules")
            .and_then(|r| r.get("ffi_allowed_categories"))
            .and_then(Value::as_arr)
        {
            for v in names {
                match v.as_str() {
                    Some(s)
                        if is_token(s) && !rules.ffi_allowed_categories.iter().any(|c| c == s) =>
                    {
                        rules.ffi_allowed_categories.push(s.to_string())
                    }
                    _ => err(
                        &mut errors,
                        "rules: ffi_allowed_categories must be unique tokens".into(),
                    ),
                }
            }
        }
        if let Some(b) = root
            .get("rules")
            .and_then(|r| r.get("ban_is_frame_default"))
        {
            match b {
                Value::Bool(x) => rules.ban_is_frame_default = *x,
                _ => err(
                    &mut errors,
                    "rules: ban_is_frame_default must be a boolean".into(),
                ),
            }
        }
        if let Some(b) = root.get("rules").and_then(|r| r.get("dedup_at_append")) {
            match b {
                Value::Bool(x) => rules.dedup_at_append = *x,
                _ => err(
                    &mut errors,
                    "rules: dedup_at_append must be a boolean".into(),
                ),
            }
        }
        let shingle_size = rule_i64(root, "shingle_size", 3, &mut errors);
        if shingle_size >= 1 {
            rules.shingle_size = shingle_size as usize;
        } else {
            err(&mut errors, "rules: shingle_size must be at least 1".into());
        }
        if let Some(s) = root
            .get("rules")
            .and_then(|r| r.get("dedup_scope"))
            .and_then(Value::as_str)
        {
            rules.dedup_scope = s.to_string();
        }
        if rules.dedup_scope != "corpus" {
            err(
                &mut errors,
                format!(
                    "rules: dedup_scope {:?} unsupported (only \"corpus\" is implemented)",
                    rules.dedup_scope
                ),
            );
        }
    } else {
        err(&mut errors, "categories.json: missing rules object".into());
    }
    rules.id_prefix = id_prefix;
    if rules.assistant_words_min < 0 || rules.assistant_words_max < rules.assistant_words_min {
        err(&mut errors, "rules: assistant word band is inverted".into());
    }
    if rules.max_turns < 2 {
        err(&mut errors, "rules: max_turns must be at least 2".into());
    }
    for (label, v) in [
        ("near_dup_similarity", rules.near_dup_similarity),
        ("opener_share_ceiling", rules.opener_share_ceiling),
        ("zero_overlap_ceiling", rules.zero_overlap_ceiling),
        ("skeleton_similarity", rules.skeleton_similarity),
        ("block_skeleton_similarity", rules.block_skeleton_similarity),
        ("batch_max_so_share", rules.batch_max_so_share),
        (
            "batch_max_article_opener_share",
            rules.batch_max_article_opener_share,
        ),
        (
            "batch_max_single_sentence_share",
            rules.batch_max_single_sentence_share,
        ),
        (
            "batch_min_long_reply_share",
            rules.batch_min_long_reply_share,
        ),
        ("batch_min_test_share", rules.batch_min_test_share),
        (
            "batch_max_fragment_user_share",
            rules.batch_max_fragment_user_share,
        ),
        ("batch_max_main_only_share", rules.batch_max_main_only_share),
    ] {
        if !(0.0..=1.0).contains(&v) {
            err(&mut errors, format!("rules: {label} must be in 0..1"));
        }
    }
    if rules.batch_long_reply_words < 1 {
        err(
            &mut errors,
            "rules: batch_long_reply_words must be at least 1".into(),
        );
    }

    // Groups.
    let mut group_names: Vec<String> = Vec::new();
    match root.get("groups").and_then(Value::as_arr) {
        Some(groups) => {
            for g in groups {
                let gobj = match g.as_obj() {
                    Some(o) => o,
                    None => {
                        err(&mut errors, "groups[]: must be an object".into());
                        continue;
                    }
                };
                check_keys(
                    &mut errors,
                    "groups[]",
                    gobj,
                    &["name", "weight", "description"],
                );
                if let Some(name) = req_str(&mut errors, "groups[]", gobj, "name") {
                    if group_names.iter().any(|n| n == name) {
                        err(&mut errors, format!("groups[]: duplicate group {name:?}"));
                    }
                    group_names.push(name.to_string());
                }
            }
        }
        _ => err(
            &mut errors,
            "categories.json: groups must be an array".into(),
        ),
    }
    if group_names.is_empty() {
        err(&mut errors, "categories.json: no groups".into());
    }

    // Categories.
    let mut categories: Vec<Category> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    let mut seen_files: BTreeSet<String> = BTreeSet::new();
    match root.get("categories").and_then(Value::as_arr) {
        Some(items) => {
            for (idx, item) in items.iter().enumerate() {
                let at = format!("categories[{idx}]");
                let cobj = match item.as_obj() {
                    Some(o) => o,
                    None => {
                        err(&mut errors, format!("{at}: must be an object"));
                        continue;
                    }
                };
                check_keys(
                    &mut errors,
                    &at,
                    cobj,
                    &[
                        "name",
                        "file",
                        "group",
                        "weight",
                        "target_rows",
                        "cap_rows",
                        "description",
                        "intents",
                    ],
                );
                let name = req_str(&mut errors, &at, cobj, "name")
                    .unwrap_or("")
                    .to_string();
                let file = req_str(&mut errors, &at, cobj, "file")
                    .unwrap_or("")
                    .to_string();
                let group = req_str(&mut errors, &at, cobj, "group")
                    .unwrap_or("")
                    .to_string();
                let description = req_str(&mut errors, &at, cobj, "description")
                    .unwrap_or("")
                    .to_string();
                let weight = match item.get("weight") {
                    None => 0.0,
                    Some(v) => match v.as_f64() {
                        Some(x) => x,
                        None => {
                            err(&mut errors, format!("{at}: weight must be a number"));
                            0.0
                        }
                    },
                };
                let target_rows = match item.get("target_rows") {
                    None => default_target_rows,
                    Some(v) => match v.as_i64() {
                        Some(x) => x,
                        None => {
                            err(
                                &mut errors,
                                format!("{at}: target_rows must be a whole number"),
                            );
                            default_target_rows
                        }
                    },
                };
                // cap_rows is a hard append ceiling. When omitted it
                // equals target_rows, so setting a lower cap stops a
                // category without changing its growth target.
                let cap_rows = match item.get("cap_rows") {
                    None => target_rows,
                    Some(v) => match v.as_i64() {
                        Some(x) => x,
                        None => {
                            err(
                                &mut errors,
                                format!("{at}: cap_rows must be a whole number"),
                            );
                            target_rows
                        }
                    },
                };
                let mut intents: Vec<String> = Vec::new();
                match item.get("intents").and_then(Value::as_arr) {
                    Some(list) => {
                        for it in list {
                            match it.as_str() {
                                Some(s) if is_token(s) => {
                                    if intents.iter().any(|x| x == s) {
                                        err(&mut errors, format!("{at}: duplicate intent {s:?}"));
                                    }
                                    intents.push(s.to_string());
                                }
                                _ => err(&mut errors, format!("{at}: intents must be tokens")),
                            }
                        }
                    }
                    _ => err(&mut errors, format!("{at}: intents must be an array")),
                }
                if !is_slug(&name) {
                    err(&mut errors, format!("{at}: name {name:?} is not a slug"));
                }
                if file != format!("{name}.jsonl") {
                    err(
                        &mut errors,
                        format!("{at}: file {file:?} must be {name}.jsonl"),
                    );
                }
                if !seen_names.insert(name.clone()) {
                    err(&mut errors, format!("categories: duplicate name {name:?}"));
                }
                if !seen_files.insert(file.clone()) {
                    err(&mut errors, format!("categories: duplicate file {file:?}"));
                }
                if !group_names.iter().any(|g| g == &group) {
                    err(&mut errors, format!("{at}: unknown group {group:?}"));
                }
                if weight <= 0.0 {
                    err(&mut errors, format!("{at}: weight must be > 0"));
                }
                if target_rows <= 0 {
                    err(&mut errors, format!("{at}: target_rows must be > 0"));
                }
                if cap_rows <= 0 {
                    err(&mut errors, format!("{at}: cap_rows must be > 0"));
                }
                if intents.is_empty() {
                    err(&mut errors, format!("{at}: intents must be non-empty"));
                }
                if description.trim().is_empty() {
                    err(&mut errors, format!("{at}: description must be non-empty"));
                }
                categories.push(Category {
                    name,
                    file,
                    group,
                    weight,
                    target_rows,
                    cap_rows,
                    intents,
                });
            }
        }
        _ => err(
            &mut errors,
            "categories.json: categories must be an array".into(),
        ),
    }
    if categories.is_empty() {
        err(&mut errors, "categories.json: no categories".into());
    }
    // The FFI allow-list names real categories: a typo must not leave
    // a category silently unable to gate its own FFI rows.
    for name in &rules.ffi_allowed_categories {
        if !categories.iter().any(|c| &c.name == name) {
            err(
                &mut errors,
                format!("rules: ffi_allowed_categories names unknown category {name:?}"),
            );
        }
    }
    for name in &rules.system_allowed_categories {
        if !categories.iter().any(|c| &c.name == name) {
            err(
                &mut errors,
                format!("rules: system_allowed_categories names unknown category {name:?}"),
            );
        }
    }

    if errors.is_empty() {
        Ok(Categories { rules, categories })
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Value {
        crate::json::parse(
            r#"{
              "version": 1,
              "row_schema": ["id","category","intent","difficulty","turns"],
              "default_target_rows": 500,
              "rules": {"assistant_words_min": 8, "assistant_words_max": 30},
              "groups": [{"name": "g1", "weight": 1.0, "description": "d"}],
              "categories": [
                {"name": "greeting", "file": "greeting.jsonl", "group": "g1",
                 "weight": 1.3, "target_rows": 600, "description": "hellos",
                 "intents": ["confirm", "clarify"]}
              ]
            }"#,
        )
        .expect("fixture parses")
    }

    #[test]
    fn parses_fixture_and_defaults_rules() {
        let cats = parse(&fixture()).expect("valid");
        assert_eq!(cats.categories.len(), 1);
        assert_eq!(cats.rules.assistant_words_min, 8);
        assert_eq!(cats.rules.user_words_max, 40); // default
        assert!(cats.find("greeting").is_some());
    }

    #[test]
    fn parses_ffi_and_test_rules() {
        let v = crate::json::parse(
            r#"{
              "version": 1,
              "row_schema": ["id","category","intent","difficulty","turns"],
              "default_target_rows": 500,
              "rules": {
                "batch_min_test_share": 0.2,
                "ffi_requires_tests": true,
                "ffi_allowed_categories": ["unsafe_foundation", "ui_widget_tree"],
                "system_allowed_categories": ["ui_widget_tree"]
              },
              "groups": [{"name": "g1", "weight": 1.0, "description": "d"}],
              "categories": [
                {"name": "ui_widget_tree", "file": "ui_widget_tree.jsonl", "group": "g1",
                 "weight": 1.1, "description": "widgets", "intents": ["explain"]},
                {"name": "unsafe_foundation", "file": "unsafe_foundation.jsonl", "group": "g1",
                 "weight": 1.1, "description": "invariants", "intents": ["explain"]}
              ]
            }"#,
        )
        .expect("fixture parses");
        let cats = parse(&v).expect("valid");
        assert_eq!(cats.rules.batch_min_test_share, 0.2);
        assert!(cats.rules.ffi_requires_tests);
        assert_eq!(
            cats.rules.ffi_allowed_categories,
            vec!["unsafe_foundation", "ui_widget_tree"]
        );
        assert_eq!(cats.rules.system_allowed_categories, vec!["ui_widget_tree"]);
    }

    #[test]
    fn rejects_an_unknown_ffi_category() {
        let mut v = fixture();
        if let Value::Obj(pairs) = &mut v {
            for (k, val) in pairs.iter_mut() {
                if k == "rules" {
                    *val = crate::json::parse(
                        r#"{"assistant_words_min": 8, "assistant_words_max": 30, "ffi_allowed_categories": ["not_a_category"]}"#,
                    )
                    .expect("rules parse");
                }
            }
        }
        let errs = parse(&v).expect_err("must reject");
        assert!(
            errs.iter()
                .any(|e| e.contains("ffi_allowed_categories names unknown category")),
            "{errs:?}"
        );
    }

    #[test]
    fn rejects_an_unknown_system_category() {
        let mut v = fixture();
        if let Value::Obj(pairs) = &mut v {
            for (k, val) in pairs.iter_mut() {
                if k == "rules" {
                    *val =
                        crate::json::parse(r#"{"system_allowed_categories": ["not_a_category"]}"#)
                            .expect("rules parse");
                }
            }
        }
        let errs = parse(&v).expect_err("must reject");
        assert!(
            errs.iter()
                .any(|e| e.contains("system_allowed_categories names unknown category")),
            "{errs:?}"
        );
    }

    #[test]
    fn rejects_bad_file_and_unknown_group() {
        let mut v = fixture();
        if let Value::Obj(pairs) = &mut v {
            for (k, val) in pairs.iter_mut() {
                if k == "categories" {
                    if let Value::Arr(items) = val {
                        if let Value::Obj(cat) = &mut items[0] {
                            for (ck, cv) in cat.iter_mut() {
                                if ck == "file" {
                                    *cv = Value::Str("wrong.jsonl".into());
                                }
                                if ck == "group" {
                                    *cv = Value::Str("nope".into());
                                }
                            }
                        }
                    }
                }
            }
        }
        let errs = parse(&v).expect_err("must reject");
        assert!(errs.iter().any(|e| e.contains("wrong.jsonl")), "{errs:?}");
        assert!(errs.iter().any(|e| e.contains("unknown group")), "{errs:?}");
    }
}
