use super::*;
use serde_json::json;

#[test]
fn parse_accepts_unset_empty_none_and_terse_only() {
    assert_eq!(parse(None), Ok(Style::None));
    assert_eq!(parse(Some("")), Ok(Style::None));
    assert_eq!(parse(Some("none")), Ok(Style::None));
    assert_eq!(parse(Some("terse")), Ok(Style::Terse));
    for bad in ["Terse", " terse", "terse ", "0", "1", "verbose"] {
        assert!(parse(Some(bad)).is_err(), "{bad:?}");
    }
    assert_eq!((encode(None), encode(Some("none")), encode(Some("terse"))), (0, 0, 1));
    for s in [Style::None, Style::Terse] {
        assert_eq!(Style::from_code(s.code()), s);
        assert_eq!(Style::parse(s.name()), Some(s));
    }
}

/// One copy of the text: the engine compiles tools/think_styles/terse.txt in,
/// tools/think_styles.py reads the same file at runtime and carries no copy.
#[test]
fn the_text_is_the_file_the_python_tool_reads() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = std::fs::read_to_string(root.join("tools/think_styles/terse.txt")).unwrap();
    assert_eq!(Style::Terse.text(), file.trim_end_matches(['\n', '\r']));
    assert_eq!(Style::None.text(), "");
    let tool = std::fs::read_to_string(root.join("tools/think_styles.py")).unwrap();
    assert!(tool.contains("_read(\"terse\")"), "think_styles.py must read the shared file");
    assert!(!tool.contains("write short bullet points"), "think_styles.py must not carry a second copy");
    // The Python spelling of `apply` (text, blank line, system), when python3 is available.
    if let Ok(out) = std::process::Command::new("python3")
        .args(["-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import think_styles as t; \
               sys.stdout.write(t.apply('SYS', 'terse'))"])
        .arg(root.join("tools"))
        .output()
    {
        if out.status.success() {
            assert_eq!(String::from_utf8(out.stdout).unwrap(), apply("SYS", Style::Terse).unwrap());
        }
    }
}

#[test]
fn apply_prepends_once() {
    let t = Style::Terse.text();
    assert_eq!(apply("SYS", Style::Terse).unwrap(), format!("{t}\n\nSYS"));
    assert_eq!(apply("", Style::Terse).unwrap(), t);
    assert_eq!(apply("SYS", Style::None), None);
    assert_eq!(apply("", Style::None), None);
    assert_eq!(apply(&format!("{t}\n\nSYS"), Style::Terse), None);
    assert_eq!(apply(t, Style::Terse), None);
    // A leading BOM or whitespace before the client's copy is tolerated.
    assert_eq!(apply(&format!("\u{feff}{t}\n\nSYS"), Style::Terse), None);
    assert_eq!(apply(&format!(" \n\t{t}"), Style::Terse), None);
    // Only a prefix counts.
    assert_eq!(apply(&format!("SYS\n\n{t}"), Style::Terse).unwrap(), format!("{t}\n\nSYS\n\n{t}"));
}

#[test]
fn request_fields_per_wire() {
    let r = |v: serde_json::Value, anthropic| requested(&v, anthropic);
    assert_eq!(r(json!({}), false).unwrap(), None);
    assert_eq!(r(json!({"think_style":null}), false).unwrap(), None);
    assert_eq!(r(json!({"think_style":"terse"}), false).unwrap(), Some(Style::Terse));
    assert_eq!(r(json!({"think_style":"none"}), false).unwrap(), Some(Style::None));
    assert_eq!(r(json!({"thinking":{"type":"enabled","style":"none"}}), true).unwrap(), Some(Style::None));
    assert_eq!(r(json!({"thinking":{"style":"terse"}}), true).unwrap(), Some(Style::Terse));
    // Anthropic also reads a top-level think_style (LiteLLM's anthropic route forwards an OpenAI-format
    // client's extra field there); thinking.style wins. The OpenAI wires ignore thinking.style.
    assert_eq!(r(json!({"think_style":"terse"}), true).unwrap(), Some(Style::Terse));
    assert_eq!(r(json!({"think_style":"terse","thinking":{"style":"none"}}), true).unwrap(), Some(Style::None));
    assert_eq!(r(json!({"thinking":{"style":"terse"}}), false).unwrap(), None);
    for bad in [json!("verbose"), json!(1), json!(true), json!({}), json!("")] {
        let e = r(json!({"think_style":bad.clone()}), false).unwrap_err();
        assert_eq!(format!("{e:#}"), "think_style must be \"none\" or \"terse\"", "{bad}");
        let e = r(json!({"think_style":bad.clone()}), true).unwrap_err();
        assert_eq!(format!("{e:#}"), "think_style must be \"none\" or \"terse\"", "{bad}");
        let e = r(json!({"thinking":{"style":bad.clone()}}), true).unwrap_err();
        assert_eq!(format!("{e:#}"), "thinking.style must be \"none\" or \"terse\"", "{bad}");
    }
}

/// The flag (boot: unset in the tests, so none) and a runtime override, on a
/// test-local cell: the process-wide one is read by every thinking `prepare()`
/// in other tests, so no test sets it. The request field wins over the flag.
#[test]
fn runtime_override_and_request_precedence() {
    use crate::runtime_flags::Override;
    assert_eq!(configured(), Style::None);
    assert_eq!(boot_line(), None);
    let cell = Override::new();
    assert_eq!(configured_in(&cell), Style::None);
    cell.set(Some(encode(Some("terse"))));
    assert_eq!(configured_in(&cell), Style::Terse);
    let flag = configured_in(&cell);
    let pick = |req: serde_json::Value, anthropic| requested(&req, anthropic).unwrap().unwrap_or(flag);
    assert_eq!(pick(json!({}), false), Style::Terse);
    assert_eq!(pick(json!({"think_style":"none"}), false), Style::None);
    assert_eq!(pick(json!({"thinking":{"style":"none"}}), true), Style::None);
    cell.set(Some(encode(Some(""))));
    assert_eq!(configured_in(&cell), Style::None);
    cell.set(None);
    assert_eq!(configured_in(&cell), Style::None);
    // The registry's entry targets the process cell with the same encoding.
    let entry = crate::runtime_flags::FLAGS.iter().find(|f| f.name == "WW_THINK_STYLE").unwrap();
    assert_eq!(((entry.encode)(Some("terse")), (entry.encode)(Some("none")), (entry.encode)(None)), (1, 0, 0));
    assert!((entry.valid)("terse") && (entry.valid)("none") && !(entry.valid)("Terse"));
    assert_eq!(resolve(&json!({"think_style":"terse"}), false).unwrap(), Style::Terse);
}
