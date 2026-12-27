//! Restores provider-visible Tool results from persisted data.
use serde_json::Value;

const KIB: usize = 1024;

pub(crate) fn limit_tool_result_text(name: &str, content: &str) -> String {
    let Some(limit) = replay_limit(name) else {
        return content.to_string();
    };
    if name.trim() == "GetMcpTools" {
        return recover_mcp_discovery(content, limit);
    }
    let content = match name.trim() {
        "GenerateImage" => compact_generate_image(content),
        "Shell" => compact_shell(content),
        "PatchEdit" | "PatchEditLines" | "PatchEditSpan" | "StrReplace" | "Edit" | "Write" => {
            compact_edit(name, content)
        }
        _ => None,
    }
    .unwrap_or_else(|| content.to_string());
    truncate_replay_text(name, &content, limit)
}

fn recover_mcp_discovery(content: &str, limit: usize) -> String {
    let trimmed = content.trim_start();
    let malformed = serde_json::from_str::<Value>(content).is_err();
    let incomplete = malformed
        && (trimmed.starts_with('{')
            || trimmed.starts_with('[')
            || content.contains("[truncated: GetMcpTools"));
    if content.len() <= limit && !incomplete {
        return content.to_string();
    }
    serde_json::json!({
        "error": "incomplete_discovery_result",
        "message": "The previous GetMcpTools result is incomplete or exceeds the discovery limit. Query GetMcpTools again with server and toolName for a complete definition, or narrow an index query with server or pattern. Do not infer arguments from the discarded result or repeat an oversized exact query without a definition change.",
    })
    .to_string()
}

fn replay_limit(name: &str) -> Option<usize> {
    match name.trim() {
        "GenerateImage" | "WebSearch" => Some(16 * KIB),
        "Read" => Some(64 * KIB),
        "Shell" => Some(128 * KIB),
        "Grep" | "Glob" => Some(32 * KIB),
        "PatchEdit" | "PatchEditLines" | "PatchEditSpan" | "StrReplace" => Some(4 * KIB),
        "Edit" | "EditNotebook" | "Write" | "WebFetch" => Some(32 * KIB),
        "CallMcpTool" | "FetchMcpResource" | "ListMcpResources" | "GetMcpTools"
        | "SembleSearch" | "SembleFindRelated" => Some(32 * KIB),
        _ => None,
    }
}

fn truncate_replay_text(name: &str, content: &str, limit: usize) -> String {
    if content.len() <= limit {
        return content.to_string();
    }
    let original = content.len();
    let mut shown = limit;
    loop {
        let notice = format!(
            "\n\n[truncated: {name} result exceeded {limit} bytes; showing {shown} of {original} bytes]"
        );
        let available = limit.saturating_sub(notice.len());
        let kept = utf8_prefix(content, available);
        if kept.len() == shown {
            return format!("{}{notice}", kept.trim_end_matches('\n'));
        }
        shown = kept.len();
    }
}

fn compact_generate_image(content: &str) -> Option<String> {
    let mut value = serde_json::from_str::<Value>(content.trim()).ok()?;
    if !replace_image_data(&mut value) {
        return None;
    }
    serde_json::to_string(&value).ok()
}

fn replace_image_data(value: &mut Value) -> bool {
    match value {
        Value::Object(object) => {
            let mut changed = false;
            for (key, child) in object.iter_mut() {
                if matches!(key.as_str(), "image_data" | "imageData") {
                    if let Value::String(data) = child {
                        if data.starts_with("[base64 image data omitted from replay; bytes=") {
                            continue;
                        }
                        *child = Value::String(format!(
                            "[base64 image data omitted from replay; bytes={}]",
                            data.trim().len()
                        ));
                        changed = true;
                        continue;
                    }
                }
                changed |= replace_image_data(child);
            }
            changed
        }
        Value::Array(items) => items.iter_mut().any(replace_image_data),
        _ => false,
    }
}

fn compact_shell(content: &str) -> Option<String> {
    let mut value = serde_json::from_str::<Value>(content.trim()).ok()?;
    if !compact_shell_fields(&mut value) {
        return None;
    }
    serde_json::to_string(&value).ok()
}

fn compact_shell_fields(value: &mut Value) -> bool {
    match value {
        Value::Object(object) => {
            let mut changed = false;
            for (key, child) in object.iter_mut() {
                if let Value::String(text) = child {
                    let limit = match key.as_str() {
                        "stdout" | "stderr" => Some(16 * KIB),
                        "interleaved_output" | "interleavedOutput" => Some(32 * KIB),
                        _ => None,
                    };
                    if let Some(limit) = limit {
                        let next = truncate_middle(
                            &format!("Shell {key}"),
                            &denoise_terminal(text),
                            limit,
                        );
                        if next != *text {
                            *text = next;
                            changed = true;
                        }
                        continue;
                    }
                }
                changed |= compact_shell_fields(child);
            }
            changed
        }
        Value::Array(items) => items.iter_mut().any(compact_shell_fields),
        _ => false,
    }
}

/// Removes terminal noise that carries no information for the model: ANSI
/// colour/cursor escapes and the overwritten frames of `\r` progress lines.
/// Pure and deterministic, so replayed history stays byte-stable.
fn denoise_terminal(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            plain.push(c);
            continue;
        }
        match chars.peek() {
            Some('[') => {
                chars.next();
                // CSI: parameters, then one final byte in @..~.
                for next in chars.by_ref() {
                    if ('@'..='~').contains(&next) {
                        break;
                    }
                }
            }
            Some(']') => {
                chars.next();
                // OSC: ends at BEL or ESC \.
                while let Some(next) = chars.next() {
                    if next == '\x07' {
                        break;
                    }
                    if next == '\x1b' && chars.peek() == Some(&'\\') {
                        chars.next();
                        break;
                    }
                }
            }
            _ => {
                chars.next();
            }
        }
    }
    plain
        .split('\n')
        .map(|line| {
            let line = line.strip_suffix('\r').unwrap_or(line);
            line.rsplit('\r').next().unwrap_or(line)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn compact_edit(name: &str, content: &str) -> Option<String> {
    let value = serde_json::from_str::<Value>(content.trim()).ok()?;
    let success = value.get("success")?.as_object()?;
    let diff = success
        .get("diff_string")
        .or_else(|| success.get("diffString"))
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(|text| truncate_replay_text(name, text, edit_limit(name)));
    if let Some(diff) = diff {
        return Some(serde_json::json!({"success": {"diff_string": diff}}).to_string());
    }
    let after = success
        .get("after_full_file_content")
        .or_else(|| success.get("afterFullFileContent"))
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(|text| truncate_replay_text(name, text, edit_limit(name)));
    after
        .map(|after| serde_json::json!({"success": {"after_full_file_content": after}}).to_string())
}

fn edit_limit(name: &str) -> usize {
    match name.trim() {
        "PatchEdit" | "PatchEditLines" | "PatchEditSpan" | "StrReplace" => 4 * KIB,
        _ => 32 * KIB,
    }
}

fn truncate_middle(name: &str, content: &str, limit: usize) -> String {
    if content.len() <= limit {
        return content.to_string();
    }
    let original = content.len();
    let mut shown = limit;
    loop {
        let notice = format!(
            "\n\n[truncated: {name} result exceeded {limit} bytes; omitted middle; showing {shown} of {original} bytes]\n\n"
        );
        let available = limit.saturating_sub(notice.len());
        let head = utf8_prefix(content, available / 2);
        let tail = utf8_suffix(content, available.saturating_sub(head.len()));
        let next_shown = head.len() + tail.len();
        let next_notice = format!(
            "\n\n[truncated: {name} result exceeded {limit} bytes; omitted middle; showing {next_shown} of {original} bytes]\n\n"
        );
        let output = format!("{head}{next_notice}{tail}");
        if output.len() <= limit || next_notice == notice {
            return output;
        }
        shown = next_shown;
    }
}

fn utf8_prefix(value: &str, limit: usize) -> &str {
    let mut end = limit.min(value.len());
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn utf8_suffix(value: &str, limit: usize) -> &str {
    let mut start = value.len().saturating_sub(limit);
    while start < value.len() && !value.is_char_boundary(start) {
        start += 1;
    }
    &value[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_preserves_complete_json_at_the_byte_limit() {
        for bytes in [32 * KIB - 1, 32 * KIB] {
            let content = serde_json::json!({"tools": [], "padding": ""}).to_string();
            let content = content.replace(
                "\"padding\":\"\"",
                &format!("\"padding\":\"{}\"", "x".repeat(bytes - content.len())),
            );
            assert_eq!(content.len(), bytes);
            assert_eq!(limit_tool_result_text("GetMcpTools", &content), content);
        }
    }

    #[test]
    fn discovery_recovers_oversized_and_previously_truncated_results() {
        let oversized =
            serde_json::json!({"tools": [], "padding": "x".repeat(32 * KIB)}).to_string();
        for content in [
            oversized,
            "{\"tools\":[{\"inputSchema\":".into(),
            "{\"tools\":[]}\n\n[truncated: GetMcpTools result exceeded 32768 bytes]".into(),
        ] {
            let recovered = limit_tool_result_text("GetMcpTools", &content);
            assert!(recovered.len() <= 32 * KIB);
            let value: Value = serde_json::from_str(&recovered).unwrap();
            assert_eq!(value["error"], "incomplete_discovery_result");
            assert!(value["message"]
                .as_str()
                .unwrap()
                .contains("server and toolName"));
            assert_eq!(limit_tool_result_text("GetMcpTools", &recovered), recovered);
        }
    }

    #[test]
    fn discovery_recovers_one_byte_above_the_limit() {
        let prefix = "{\"padding\":\"";
        let suffix = "\"}";
        let content = format!(
            "{prefix}{}{suffix}",
            "x".repeat(32 * KIB + 1 - prefix.len() - suffix.len())
        );
        assert_eq!(content.len(), 32 * KIB + 1);
        let value: Value =
            serde_json::from_str(&limit_tool_result_text("GetMcpTools", &content)).unwrap();
        assert_eq!(value["error"], "incomplete_discovery_result");
    }

    #[test]
    fn discovery_keeps_plain_errors_and_does_not_change_business_results() {
        let error = "MCP state permission denied";
        assert_eq!(limit_tool_result_text("GetMcpTools", error), error);
        let business = "{\"partial\":";
        assert_eq!(limit_tool_result_text("CallMcpTool", business), business);
        let oversized = "x".repeat(32 * KIB + 1);
        let business = limit_tool_result_text("CallMcpTool", &oversized);
        assert!(business.contains("[truncated: CallMcpTool"));
        assert!(!business.contains("incomplete_discovery_result"));
    }

    #[test]
    fn a_truncation_marker_inside_a_complete_definition_is_not_corruption() {
        let content = serde_json::json!({
            "tools": [{
                "description": "Reports [truncated: GetMcpTools output] in log files",
                "inputSchema": {"type": "object"},
            }],
        })
        .to_string();
        assert_eq!(limit_tool_result_text("GetMcpTools", &content), content);
    }

    #[test]
    fn terminal_noise_is_removed_deterministically() {
        let raw = "\x1b[32mok\x1b[0m\r\n10%\r50%\r100%\n\x1b]0;title\x07done";
        assert_eq!(super::denoise_terminal(raw), "ok\n100%\ndone");
        assert_eq!(super::denoise_terminal(raw), super::denoise_terminal(raw));
    }
}
