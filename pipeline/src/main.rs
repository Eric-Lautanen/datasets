//! datasets pipeline: the one door into the `data/english/` corpus.
//!
//! std-only, zero dependencies. Subcommands:
//!   validate  check data/english against categories.json + the row law
//!   add       append a batch through the door (validate, dedup, lock)
//!   init      create empty <category>.jsonl files from categories.json
//!   status    row counts vs targets
//!   next      biggest deficits first (where the next rows belong)
//!   atlas     read-only per-category measurement (where to add, where to clean)
//!   check-rust  rustfmt + rustc -D warnings on .rs files / jsonl fences
//!   clean-scratch  remove stray root compiler artifacts (*.exe, *.rlib, ...)
//!   gate      house gate for this crate: fmt + clippy strict + tests

mod atlas;
mod categories;
mod corpus;
mod freshness;
mod json;
mod overlap;
mod rust_check;
mod scrape;
mod scratch;
mod template;
mod validate;
mod voice;

use std::path::{Path, PathBuf};
use std::process::Command;

const USAGE: &str = "\
datasets pipeline (std-only)

usage:
  pipeline validate [--english DIR] [--strict]
  pipeline add --category SLUG --rows FILE [--english DIR] [--by NAME] [--dry-run]
  pipeline init [--english DIR]
  pipeline status [--english DIR]
  pipeline next [--english DIR] [--top N]
  pipeline atlas [--english DIR] [--out FILE.csv] [--detail FILE.csv]
                 [--breakdown FILE] [--top N] [--ngram N]
  pipeline check-rust PATH... [--edition 2021] [--clippy] [--run] [--run-timeout N]
  pipeline check-overlap [--english DIR | --data DIR[,DIR]] [--held-ids FILE] [--suite FILE]
  pipeline check-voice [--english DIR]
  pipeline check-template [--english DIR] [--top N]
  pipeline vocab [--english DIR] [--out FILE.csv] [--top N] [--ngram N]
  pipeline scrape-repos [--english DIR] [--repos-root DIR] [--repo NAME]
                        [--max-lines N] [--no-sync] [--dry-run]
  pipeline clean-scratch [--dry-run]
  pipeline gate

exit codes: 0 ok, 1 validation/add/check failures, 2 usage or config errors
";

struct Cli {
    positionals: Vec<String>,
    english: PathBuf,
    strict: bool,
    dry_run: bool,
    no_sync: bool,
    clippy: bool,
    run: bool,
    run_timeout: u64,
    top: usize,
    edition: String,
    flags: std::collections::HashMap<String, String>,
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut cli = Cli {
        positionals: Vec::new(),
        english: PathBuf::from("data/english"),
        strict: false,
        dry_run: false,
        no_sync: false,
        clippy: false,
        run: false,
        run_timeout: 10,
        top: 10,
        edition: "2021".to_string(),
        flags: std::collections::HashMap::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "--strict" => cli.strict = true,
            "--dry-run" => cli.dry_run = true,
            "--no-sync" => cli.no_sync = true,
            "--clippy" => cli.clippy = true,
            "--run" => cli.run = true,
            "--english" | "--category" | "--rows" | "--file" | "--by" | "--top" | "--n"
            | "--edition" | "--run-timeout" | "--repos-root" | "--repo" | "--max-lines"
            | "--generated-dir" | "--out" | "--ngram" | "--detail" | "--breakdown"
            | "--held-ids" | "--suite" | "--data" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| format!("{a} needs a value"))?;
                i += 1;
                match a.as_str() {
                    "--english" => cli.english = PathBuf::from(v),
                    "--top" | "--n" => {
                        cli.top = v
                            .parse()
                            .map_err(|_| format!("--top {v:?} is not a number"))?;
                    }
                    "--edition" => cli.edition = v.clone(),
                    "--run-timeout" => {
                        cli.run_timeout = v
                            .parse()
                            .map_err(|_| format!("--run-timeout {v:?} is not a number"))?;
                    }
                    _ => {
                        cli.flags
                            .insert(a.trim_start_matches('-').to_string(), v.clone());
                    }
                }
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown flag {other}"));
            }
            other => cli.positionals.push(other.to_string()),
        }
        i += 1;
    }
    Ok(cli)
}

fn print_capped(lines: &[String], cap: usize, label: &str) {
    for line in lines.iter().take(cap) {
        println!("{line}");
    }
    if lines.len() > cap {
        println!("... and {} more {label}", lines.len() - cap);
    }
}

fn cmd_validate(cli: &Cli) -> i32 {
    let loaded = match corpus::load_corpus(&cli.english) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    if loaded.categories.is_none() {
        eprintln!(
            "note: no categories.json in {}; using default rules and file stems",
            cli.english.display()
        );
    }
    for e in &loaded.errors {
        println!("ERROR {e}");
    }
    print_capped(&loaded.warnings, 50, "warnings");
    let total_rows: usize = loaded.counts.values().sum();
    let n_cats = if let Some(c) = &loaded.categories {
        c.categories.len()
    } else {
        loaded.counts.len()
    };
    println!(
        "{}: {n_cats} categories, {total_rows} rows, {} errors, {} warnings",
        cli.english.display(),
        loaded.errors.len(),
        loaded.warnings.len()
    );
    if !loaded.errors.is_empty() {
        return 1;
    }
    if cli.strict && !loaded.warnings.is_empty() {
        return 1;
    }
    0
}

/// Read-only voice scan: slop words, style marks, echo gaps, formula
/// openers. It reports, it never writes a row.
fn cmd_voice(cli: &Cli) -> i32 {
    let report = match voice::scan(&cli.english) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    print_capped(&report.findings, 40, "findings");
    for file in &report.formula_files {
        println!("WARN {file}");
    }
    println!(
        "{}: {} rows, load errors {}, slop {}, style {}, echo gaps {}, formula files {}",
        cli.english.display(),
        report.rows,
        report.load_errors,
        report.slop,
        report.style,
        report.echo_gaps,
        report.formula_files.len()
    );
    if report.is_clean() {
        0
    } else {
        1
    }
}

/// Read-only template scan: how much of each category is one frame.
/// The append door refuses new rows past these ceilings; this reports
/// where the landed corpus still sits. It never writes a row.
fn cmd_template(cli: &Cli) -> i32 {
    let loaded = match corpus::load_corpus(&cli.english) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let rules = loaded
        .categories
        .as_ref()
        .map(|c| c.rules.clone())
        .unwrap_or_default();
    let mut by_cat: std::collections::BTreeMap<&str, Vec<&corpus::CorpusRow>> =
        std::collections::BTreeMap::new();
    for entry in &loaded.rows {
        if entry.valid {
            by_cat
                .entry(entry.row.category.as_str())
                .or_default()
                .push(entry);
        }
    }
    struct Line {
        slug: String,
        rows: usize,
        so: f64,
        art: f64,
        one: f64,
        long: f64,
        frag: f64,
        main: f64,
        test: f64,
        skel_dup: f64,
        violations: Vec<String>,
    }
    let pct = |n: usize, d: usize| -> f64 {
        if d == 0 {
            0.0
        } else {
            n as f64 * 100.0 / d as f64
        }
    };
    let mut lines: Vec<Line> = Vec::new();
    let mut checked = 0usize;
    for (slug, group) in &by_cat {
        if (group.len() as i64) < rules.min_rows_for_frame_check {
            continue;
        }
        checked += 1;
        let (mut so, mut art, mut one, mut long, mut frag, mut main, mut test) =
            (0, 0, 0, 0, 0, 0, 0);
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut skel_dup = 0usize;
        for entry in group {
            let shape = template::row_shape(
                &entry.row.turns,
                entry.row.code.as_deref(),
                rules.batch_long_reply_words as usize,
            );
            so += usize::from(shape.so);
            art += usize::from(shape.article_opener);
            one += usize::from(shape.sentences <= 1);
            long += usize::from(shape.long);
            frag += usize::from(shape.fragment_user);
            main += usize::from(shape.main_only);
            test += usize::from(shape.has_tests);
            let key =
                template::reply_skeleton(&template::assistant_text(&entry.row.turns)).join(" ");
            if !seen.insert(key) {
                skel_dup += 1;
            }
        }
        let n = group.len();
        let (so_p, art_p, one_p, long_p, frag_p, main_p, test_p, dup_p) = (
            pct(so, n),
            pct(art, n),
            pct(one, n),
            pct(long, n),
            pct(frag, n),
            pct(main, n),
            pct(test, n),
            pct(skel_dup, n),
        );
        let mut violations = Vec::new();
        let mut flag = |label: &str, p: f64, ceiling: f64| {
            if p / 100.0 > ceiling {
                violations.push(format!("{label} {p:.0}% > {:.0}%", ceiling * 100.0));
            }
        };
        flag("so", so_p, rules.batch_max_so_share);
        flag(
            "article_opener",
            art_p,
            rules.batch_max_article_opener_share,
        );
        flag(
            "single_sentence",
            one_p,
            rules.batch_max_single_sentence_share,
        );
        flag("fragment_user", frag_p, rules.batch_max_fragment_user_share);
        flag("main_only", main_p, rules.batch_max_main_only_share);
        if rules.batch_min_long_reply_share > 0.0
            && long_p / 100.0 < rules.batch_min_long_reply_share
        {
            violations.push(format!(
                "long_replies {long_p:.0}% < {:.0}%",
                rules.batch_min_long_reply_share * 100.0
            ));
        }
        if rules.batch_min_test_share > 0.0 && test_p / 100.0 < rules.batch_min_test_share {
            violations.push(format!(
                "tested_examples {test_p:.0}% < {:.0}%",
                rules.batch_min_test_share * 100.0
            ));
        }
        lines.push(Line {
            slug: slug.to_string(),
            rows: n,
            so: so_p,
            art: art_p,
            one: one_p,
            long: long_p,
            frag: frag_p,
            main: main_p,
            test: test_p,
            skel_dup: dup_p,
            violations,
        });
    }
    let mut dirty: Vec<&Line> = lines.iter().filter(|l| !l.violations.is_empty()).collect();
    dirty.sort_by(|a, b| b.rows.cmp(&a.rows).then_with(|| a.slug.cmp(&b.slug)));
    println!(
        "{:<24} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>6}  violations",
        "category", "rows", "so%", "art%", "one%", "long%", "frag%", "main%", "test%", "skdup%"
    );
    for l in dirty.iter().take(cli.top) {
        println!(
            "{:<24} {:>5} {:>5.0} {:>5.0} {:>5.0} {:>5.0} {:>5.0} {:>5.0} {:>5.0} {:>6.0}  {}",
            l.slug,
            l.rows,
            l.so,
            l.art,
            l.one,
            l.long,
            l.frag,
            l.main,
            l.test,
            l.skel_dup,
            l.violations.join(", ")
        );
    }
    if dirty.len() > cli.top {
        println!("... and {} more categories", dirty.len() - cli.top);
    }
    println!(
        "{}: {} rows, {} categories checked, {} exceed a template ceiling or miss a floor",
        cli.english.display(),
        loaded.rows.len(),
        checked,
        dirty.len()
    );
    if dirty.is_empty() {
        0
    } else {
        1
    }
}

fn cmd_init(cli: &Cli) -> i32 {
    let cats = match corpus::load_categories(&cli.english) {
        Ok(Some(c)) => c,
        Ok(None) => {
            eprintln!(
                "no categories.json in {} (create it first; see pipeline README)",
                cli.english.display()
            );
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    match corpus::init_english(&cli.english, &cats) {
        Ok((created, existing)) => {
            println!(
                "init {}: {created} created, {existing} already present",
                cli.english.display()
            );
            0
        }
        Err(e) => {
            eprintln!("{e}");
            2
        }
    }
}

fn cmd_status(cli: &Cli, next_only: bool) -> i32 {
    let loaded = match corpus::load_corpus(&cli.english) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let cats = match &loaded.categories {
        Some(c) => c,
        None => {
            eprintln!(
                "no categories.json in {}; status needs one",
                cli.english.display()
            );
            return 2;
        }
    };
    if next_only {
        let mut deficits: Vec<(&categories::Category, i64)> = cats
            .categories
            .iter()
            .map(|c| {
                let rows = loaded.counts.get(&c.name).copied().unwrap_or(0) as i64;
                (c, c.target_rows - rows)
            })
            .filter(|(_, d)| *d > 0)
            .collect();
        deficits.sort_by(|a, b| {
            let sa = a.1 as f64 * a.0.weight;
            let sb = b.1 as f64 * b.0.weight;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        for (c, deficit) in deficits.iter().take(cli.top) {
            let rows = loaded.counts.get(&c.name).copied().unwrap_or(0);
            println!(
                "{:<24} deficit {:>5}  ({rows}/{} rows, {}, weight {})",
                c.name, deficit, c.target_rows, c.group, c.weight
            );
        }
        if deficits.is_empty() {
            println!("every category is at target");
        }
        return 0;
    }
    println!(
        "{:<24} {:<18} {:>7} {:>8} {:>6}",
        "category", "group", "rows", "target", "%"
    );
    let mut total_rows = 0i64;
    let mut total_target = 0i64;
    for c in &cats.categories {
        let rows = loaded.counts.get(&c.name).copied().unwrap_or(0) as i64;
        total_rows += rows;
        total_target += c.target_rows;
        let pct = if c.target_rows > 0 {
            rows as f64 * 100.0 / c.target_rows as f64
        } else {
            0.0
        };
        println!(
            "{:<24} {:<18} {:>7} {:>8} {:>5.1}",
            c.name, c.group, rows, c.target_rows, pct
        );
    }
    println!(
        "{:<24} {:<18} {:>7} {:>8} {:>5.1}",
        "TOTAL",
        "",
        total_rows,
        total_target,
        if total_target > 0 {
            total_rows as f64 * 100.0 / total_target as f64
        } else {
            0.0
        }
    );
    if !loaded.errors.is_empty() {
        eprintln!(
            "{} load error(s) present; see validate",
            loaded.errors.len()
        );
        return 1;
    }
    0
}

/// Read-only corpus measurement. Prints the two rankings a seeder needs
/// and optionally writes the full CSV plus a row-level detail file.
fn cmd_atlas(cli: &Cli) -> i32 {
    let ngram: usize = match cli.flags.get("ngram") {
        Some(s) => match s.parse() {
            Ok(n) if n >= 2 => n,
            _ => {
                eprintln!("--ngram {s:?} must be a number >= 2");
                return 2;
            }
        },
        None => 5,
    };
    let opts = atlas::Opts {
        dir: cli.english.clone(),
        out: cli.flags.get("out").map(PathBuf::from),
        detail: cli.flags.get("detail").map(PathBuf::from),
        breakdown: cli.flags.get("breakdown").map(PathBuf::from),
        top: cli.top,
        ngram,
    };
    let report = match atlas::run(&opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };

    let mut adds: Vec<&atlas::CatStat> = report.cats.iter().collect();
    adds.sort_by(|a, b| {
        b.add_priority
            .total_cmp(&a.add_priority)
            .then_with(|| a.category.cmp(&b.category))
    });
    let mut cleans: Vec<&atlas::CatStat> = report.cats.iter().collect();
    cleans.sort_by(|a, b| {
        b.clean_priority
            .total_cmp(&a.clean_priority)
            .then_with(|| a.category.cmp(&b.category))
    });

    println!(
        "atlas {}: {} categories, {} rows, {} load errors, {} load warnings, {} breakdown categories, {}-grams",
        cli.english.display(),
        report.cats.len(),
        report.total_rows,
        report.load_errors,
        report.load_warnings,
        report.breakdown_hits,
        ngram
    );
    if opts.breakdown.is_none() {
        println!(
            "note: no --breakdown FILE; loss_excess and the loss term of add_priority are inactive"
        );
    } else {
        for (d, loss) in &report.domain_loss {
            println!("domain {d} loss={loss:.4}");
        }
    }
    println!("-- add next (add_priority) --");
    for c in adds.iter().take(opts.top) {
        println!(
            "{:<26} add {:>5.1}  deficit {:>4}  novelty {:>5.1}%  heldout {}  zero_overlap {:>4.1}%",
            c.category,
            c.add_priority,
            c.deficit,
            c.novelty_pct,
            match c.heldout_loss {
                Some(l) => format!("{l:.4}"),
                None => "-".to_string(),
            },
            c.zero_overlap_pct
        );
    }
    println!("-- clean first (clean_priority) --");
    for c in cleans.iter().take(opts.top) {
        println!(
            "{:<26} clean {:>5.1}  zero_overlap {:>5.1}%  opener {:>5.1}%  ngram_repeat {:>5.1}%  repeated {:>4.1}%",
            c.category,
            c.clean_priority,
            c.zero_overlap_pct,
            c.opener_top_pct,
            c.ngram_repeat_pct,
            c.repeated_reply_pct
        );
    }

    if let Some(path) = &opts.out {
        let mut csv = String::from(atlas::HEADER);
        csv.push('\n');
        for c in &report.cats {
            csv.push_str(&c.csv_row());
            csv.push('\n');
        }
        if let Err(e) = std::fs::write(path, csv) {
            eprintln!("cannot write {}: {e}", path.display());
            return 1;
        }
        println!("wrote {}: {} categories", path.display(), report.cats.len());
    }
    if let Some(path) = &opts.detail {
        let mut csv = String::from(atlas::DETAIL_HEADER);
        csv.push('\n');
        for r in &report.rows {
            csv.push_str(&r.csv_row());
            csv.push('\n');
        }
        if let Err(e) = std::fs::write(path, csv) {
            eprintln!("cannot write {}: {e}", path.display());
            return 1;
        }
        println!("wrote {}: {} rows", path.display(), report.rows.len());
    }
    if report.load_errors > 0 {
        1
    } else {
        0
    }
}

fn overlap_paths(cli: &Cli) -> overlap::OverlapPaths {
    let mut paths = overlap::OverlapPaths::default();
    if let Some(p) = cli.flags.get("held-ids") {
        paths.held_ids = PathBuf::from(p);
    }
    if let Some(p) = cli.flags.get("suite") {
        paths.suite = PathBuf::from(p);
    }
    paths
}

fn cmd_check_overlap(cli: &Cli) -> i32 {
    let dirs: Vec<PathBuf> = match cli.flags.get("data") {
        Some(s) => s
            .split(',')
            .map(|p| PathBuf::from(p.trim()))
            .filter(|p| !p.as_os_str().is_empty())
            .collect(),
        None => vec![cli.english.clone()],
    };
    let mut rows = Vec::new();
    for dir in &dirs {
        let loaded = match corpus::load_corpus(dir) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        };
        if !loaded.errors.is_empty() {
            eprintln!(
                "{}: {} corpus error(s); first: {}",
                dir.display(),
                loaded.errors.len(),
                loaded.errors[0]
            );
            return 2;
        }
        rows.extend(loaded.rows);
    }
    let paths = overlap_paths(cli);
    let refs = match overlap::load_refs(&rows, &paths) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut train_rows = 0usize;
    let mut hits = 0usize;
    let mut heldout_hits = 0usize;
    let mut test_hits = 0usize;
    for entry in &rows {
        if !entry.valid || refs.is_held(&entry.row.id) {
            continue;
        }
        train_rows += 1;
        if let Some(hit) = refs.check_turns(&entry.row.turns) {
            hits += 1;
            if hit.kind == "test" {
                test_hits += 1;
            } else {
                heldout_hits += 1;
            }
            if hits <= 40 {
                let how = if hit.exact {
                    "exact".to_string()
                } else {
                    format!("similarity {:.2}", hit.similarity)
                };
                println!(
                    "OVERLAP {} ~ {} ({}, {how})",
                    entry.row.id, hit.source, hit.kind
                );
            }
        }
    }
    if hits > 40 {
        println!("... and {} more overlapping train rows", hits - 40);
    }
    println!(
        "check-overlap: suite={} held_ref_rows={} test_prompts={} missing_held_ids={} train_rows={} overlapping_train_rows={} heldout_hits={} test_hits={}",
        refs.suite_version,
        refs.held_ref_rows,
        refs.test_prompts,
        refs.missing_held_ids,
        train_rows,
        hits,
        heldout_hits,
        test_hits
    );
    0
}

fn cmd_add(cli: &Cli) -> i32 {
    // The door must run the gate it was built with. A prebuilt exe from
    // before the gate would append rows unchecked, so a stale binary
    // refuses here (dry runs included: they would report a false pass).
    if let Err(e) = freshness::check_running_binary() {
        eprintln!("{e}");
        return 2;
    }
    let slug = match cli.flags.get("category") {
        Some(s) => s.clone(),
        None => {
            eprintln!("add needs --category SLUG");
            return 2;
        }
    };
    let rows_path = match cli.flags.get("rows").or_else(|| cli.flags.get("file")) {
        Some(s) => PathBuf::from(s),
        None => {
            eprintln!("add needs --rows FILE");
            return 2;
        }
    };
    let cats = match corpus::load_categories(&cli.english) {
        Ok(Some(c)) => c,
        Ok(None) => {
            eprintln!(
                "no categories.json in {}; add needs one",
                cli.english.display()
            );
            return 2;
        }
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let parsed = match corpus::parse_input_file(&rows_path, &slug) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let overlap_paths = overlap_paths(cli);
    let code = match corpus::add_rows(
        &cli.english,
        &cats,
        &slug,
        parsed.rows,
        Some(&parsed.row_numbers),
        corpus::AddOpts {
            by: cli.flags.get("by").map(|s| s.as_str()),
            dry_run: cli.dry_run,
            overlap: &overlap_paths,
        },
    ) {
        Ok(report) => {
            for e in &parsed.errors {
                println!("SKIPPED {e}");
            }
            for s in &report.skipped {
                println!("SKIPPED {s}");
            }
            let mode = if report.dry_run {
                "dry-run: would append"
            } else {
                "appended"
            };
            println!(
                "{mode} {} row(s) to {} (batch {})",
                report.accepted.len(),
                cats.find(&slug).map(|c| c.file.as_str()).unwrap_or("?"),
                report.batch
            );
            if report.accepted.is_empty() {
                1
            } else {
                0
            }
        }
        Err(e) => {
            eprintln!("{e}");
            2
        }
    };
    if let Ok(root) = std::env::current_dir() {
        auto_clean_scratch(&root);
    }
    code
}

fn cmd_scrape_repos(cli: &Cli) -> i32 {
    let repos_root = cli
        .flags
        .get("repos-root")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tmp/repos"));
    let max_lines: usize = match cli.flags.get("max-lines") {
        None => 80,
        Some(s) => match s.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("--max-lines {s:?} is not a number");
                return 2;
            }
        },
    };
    let opts = scrape::Opts {
        repos_root,
        generated_dir: cli
            .flags
            .get("generated-dir")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("data/rust/repos")),
        data_dir: cli.english.clone(),
        sync: !cli.no_sync,
        dry_run: cli.dry_run,
        clippy: cli.clippy,
        max_lines,
        only_repo: cli.flags.get("repo").cloned(),
    };
    match scrape::run(&opts) {
        Ok(rep) => {
            for line in &rep.lines {
                println!("{line}");
            }
            for g in rep.gated_out.iter().take(20) {
                println!("GATED-OUT {g}");
            }
            if rep.gated_out.len() > 20 {
                println!("... and {} more gated out", rep.gated_out.len() - 20);
            }
            for s in &rep.skip_reasons {
                println!("SKIPPED {s}");
            }
            println!(
                "scrape-repos: scanned {} .rs file(s), selected {}, gated out {}, landed {}, skipped {}, failed {}",
                rep.scanned,
                rep.selected,
                rep.gated_out.len(),
                rep.landed,
                rep.skipped,
                rep.failures
            );
            if rep.failures > 0 {
                1
            } else {
                0
            }
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn auto_clean_scratch(root: &Path) {
    match scratch::sweep_scratch(root, false) {
        Ok(sweep) => {
            if !sweep.removed.is_empty() {
                println!(
                    "clean-scratch: removed {} compiler artifact(s) from {}",
                    sweep.removed.len(),
                    root.display()
                );
            }
            for failure in &sweep.failed {
                eprintln!("clean-scratch: left {failure}");
            }
        }
        Err(e) => eprintln!("clean-scratch: {e}"),
    }
}

fn cmd_clean_scratch(cli: &Cli) -> i32 {
    let root = match std::env::current_dir() {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("cannot read current directory: {e}");
            return 2;
        }
    };
    match scratch::sweep_scratch(&root, cli.dry_run) {
        Ok(sweep) => {
            let verb = if cli.dry_run {
                "would remove"
            } else {
                "removed"
            };
            for path in &sweep.removed {
                println!("{}", path.display());
            }
            for failure in &sweep.failed {
                eprintln!("could not remove {failure}");
            }
            println!(
                "clean-scratch: {verb} {} compiler artifact(s) in {}",
                sweep.removed.len(),
                root.display()
            );
            if sweep.failed.is_empty() {
                0
            } else {
                1
            }
        }
        Err(e) => {
            eprintln!("clean-scratch: {e}");
            2
        }
    }
}

fn cmd_check_rust(cli: &Cli) -> i32 {
    if cli.positionals.is_empty() {
        eprintln!("check-rust needs at least one path (.rs, .jsonl, or directory)");
        return 2;
    }
    let paths: Vec<PathBuf> = cli.positionals.iter().map(PathBuf::from).collect();
    let code =
        match rust_check::check_paths(&paths, &cli.edition, cli.clippy, cli.run, cli.run_timeout) {
            Ok((checked, with_tests, failures)) => {
                for f in &failures {
                    println!("FAIL {f}");
                }
                println!(
                    "check-rust: {checked} rust unit(s), {with_tests} with tests, {} failure(s)",
                    failures.len()
                );
                if failures.is_empty() {
                    0
                } else {
                    1
                }
            }
            Err(e) => {
                eprintln!("{e}");
                2
            }
        };
    if let Ok(root) = std::env::current_dir() {
        auto_clean_scratch(&root);
    }
    code
}

fn run_gate_step(label: &str, mut cmd: Command) -> bool {
    println!("gate: {label}");
    match cmd.status() {
        Ok(s) if s.success() => true,
        Ok(s) => {
            eprintln!("gate: {label} failed ({s})");
            false
        }
        Err(e) => {
            eprintln!("gate: {label} could not run: {e}");
            false
        }
    }
}

fn cmd_gate() -> i32 {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = manifest_dir.join("Cargo.toml");
    let m = manifest.to_str().unwrap_or("Cargo.toml");
    let cargo = |args: &[&str]| {
        let mut c = Command::new("cargo");
        c.args(args);
        c
    };
    if !run_gate_step(
        "cargo fmt --check",
        cargo(&["fmt", "--manifest-path", m, "--all", "--", "--check"]),
    ) {
        return 1;
    }
    if !run_gate_step(
        "cargo clippy -D warnings",
        cargo(&[
            "clippy",
            "--manifest-path",
            m,
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]),
    ) {
        return 1;
    }
    if !run_gate_step("cargo test", cargo(&["test", "--manifest-path", m])) {
        return 1;
    }
    // Validate the english corpus when it sits beside this crate.
    let english = manifest_dir.parent().map(|p| p.join("data/english"));
    match english {
        Some(dir) if dir.is_dir() => {
            println!("gate: validate {}", dir.display());
            match corpus::load_corpus(&dir) {
                Ok(loaded) => {
                    for e in loaded.errors.iter().take(20) {
                        println!("ERROR {e}");
                    }
                    println!(
                        "gate: {} rows, {} errors, {} warnings",
                        loaded.counts.values().sum::<usize>(),
                        loaded.errors.len(),
                        loaded.warnings.len()
                    );
                    if !loaded.errors.is_empty() {
                        return 1;
                    }
                }
                Err(e) => {
                    eprintln!("gate: validate could not load corpus: {e}");
                    return 1;
                }
            }
        }
        _ => println!("gate: no data/english beside pipeline/, skipping corpus validate"),
    }
    let root = manifest_dir.parent().unwrap_or_else(|| Path::new("."));
    auto_clean_scratch(root);
    println!("gate: ok");
    0
}

fn run() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return if args.is_empty() { 2 } else { 0 };
    }
    let cmd = args[0].as_str();
    let cli = match parse_args(&args[1..]) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };
    match cmd {
        "validate" => cmd_validate(&cli),
        "add" | "append" => cmd_add(&cli),
        "init" => cmd_init(&cli),
        "status" | "stats" => cmd_status(&cli, false),
        "next" => cmd_status(&cli, true),
        "atlas" => cmd_atlas(&cli),
        "check-rust" => cmd_check_rust(&cli),
        "check-overlap" => cmd_check_overlap(&cli),
        "check-voice" => cmd_voice(&cli),
        "check-template" => cmd_template(&cli),
        "vocab" => cmd_vocab(&cli),
        "scrape-repos" => cmd_scrape_repos(&cli),
        "clean-scratch" => cmd_clean_scratch(&cli),
        "gate" => cmd_gate(),
        other => {
            eprintln!("unknown subcommand {other:?}\n{USAGE}");
            2
        }
    }
}

fn cmd_vocab(cli: &Cli) -> i32 {
    let loaded = match corpus::load_corpus(&cli.english) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let ngram: usize = match cli.flags.get("ngram") {
        Some(v) => match v.parse() {
            Ok(n) if n >= 2 => n,
            _ => {
                eprintln!("--ngram {v:?} must be a number >= 2");
                return 2;
            }
        },
        None => 3,
    };
    let mut words: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut grams: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for entry in &loaded.rows {
        for (_role, text) in &entry.row.turns {
            let tokens: Vec<String> = text
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .filter(|w| !w.is_empty())
                .map(|w| w.to_ascii_lowercase())
                .collect();
            for w in &tokens {
                *words.entry(w.clone()).or_insert(0) += 1;
            }
            for window in tokens.windows(ngram) {
                *grams.entry(window.join(" ")).or_insert(0) += 1;
            }
        }
    }
    let mut word_rows: Vec<(String, usize)> = words.into_iter().collect();
    word_rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut gram_rows: Vec<(String, usize)> = grams.into_iter().filter(|(_, c)| *c > 1).collect();
    gram_rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut csv = String::from("kind,text,count\n");
    for (word, count) in word_rows.iter().take(cli.top) {
        csv.push_str(&format!("word,\"{}\",{count}\n", word.replace('"', "\"\"")));
    }
    for (gram, count) in gram_rows.iter().take(cli.top) {
        csv.push_str(&format!(
            "{ngram}gram,\"{}\",{count}\n",
            gram.replace('"', "\"\"")
        ));
    }

    match cli.flags.get("out") {
        Some(path) => {
            if let Err(e) = std::fs::write(path, csv) {
                eprintln!("cannot write {path}: {e}");
                return 1;
            }
            println!(
                "wrote {path}: {} words, {} repeated {ngram}-grams",
                word_rows.len(),
                gram_rows.len()
            );
        }
        None => print!("{csv}"),
    }
    0
}

fn main() {
    std::process::exit(run());
}
