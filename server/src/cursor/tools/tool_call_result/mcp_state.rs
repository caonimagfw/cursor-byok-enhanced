//! Tracks MCP state required to build Tool results.
use serde_json::Value;

use crate::{cursor::protocol::proto::agent::v1 as pb, model::ToolResult, Error, Result};

use super::{gate::MCP_TEXT_LIMIT, prost_json, ToolCompletion};
use crate::cursor::tools::runtime::{ExecContext, McpRoute, PendingExec};

const INDEX_HINT: &str = "This is an index, not a tool definition. routable only marks a preauthorized server/tool candidate, not a verified wire identity or schema. Narrow with server or pattern; use server + toolName to fetch and verify one complete definition before calling. Reuse an existing valid definition; do not guess arguments. Results are not paginated.";
type DiscoveryResult = std::result::Result<Value, (&'static str, &'static str)>;

pub(super) fn complete(
    pending: PendingExec,
    result: &pb::McpStateExecResult,
) -> Result<ToolCompletion> {
    let call = &pending.call;
    let args = pb::GetMcpToolsArgs {
        server: call
            .arguments
            .get("server")
            .and_then(Value::as_str)
            .map(str::to_string),
        tool_name: call
            .arguments
            .get("toolName")
            .and_then(Value::as_str)
            .map(str::to_string),
        pattern: call
            .arguments
            .get("pattern")
            .and_then(Value::as_str)
            .map(str::to_string),
        tool_call_id: call.call_id.clone(),
    };
    let query = Query::parse(&call.arguments);
    let discovered = match query {
        Err(error) => Err(("invalid_arguments", error.to_string())),
        Ok(query) => match result.result.as_ref() {
            Some(pb::mcp_state_exec_result::Result::Success(success)) => {
                discover(&query, &pending.context, success)
                    .map_err(|(code, message)| (code, message.to_string()))
            }
            Some(pb::mcp_state_exec_result::Result::Error(error)) => {
                Err(("state_error", error.error.clone()))
            }
            Some(pb::mcp_state_exec_result::Result::Rejected(rejected)) => {
                Err(("permission_denied", rejected.reason.clone()))
            }
            None => Err(("state_error", "McpStateExecResult is missing result".into())),
        },
    };
    let (content, is_error, result) = match discovered {
        Ok(value) => {
            let content = value.to_string();
            let wire = pb::get_mcp_tools_agent_result::Result::Success(pb::GetMcpToolsSuccess {
                content: content.clone(),
                output_file_path: None,
            });
            (content, false, wire)
        }
        Err((code, message)) => failure(code, &message),
    };
    Ok(ToolCompletion::new(
        call,
        pending.started_at_ms,
        ToolResult {
            call_id: call.call_id.clone(),
            content,
            is_error,
            image: None,
        },
        pb::tool_call::Tool::GetMcpToolsToolCall(pb::GetMcpToolsToolCall {
            args: Some(args),
            result: Some(pb::GetMcpToolsAgentResult {
                result: Some(result),
            }),
        }),
    ))
}

fn failure(code: &str, message: &str) -> (String, bool, pb::get_mcp_tools_agent_result::Result) {
    let mut content = serde_json::json!({"error": code, "message": message}).to_string();
    if content.len() > MCP_TEXT_LIMIT {
        content = serde_json::json!({
            "error": code,
            "message": "MCP discovery failed; error details exceed the result limit.",
        })
        .to_string();
    }
    (
        content.clone(),
        true,
        pb::get_mcp_tools_agent_result::Result::Error(pb::GetMcpToolsError { error: content }),
    )
}

struct Query<'a> {
    server: Option<&'a str>,
    tool: Option<&'a str>,
    pattern: Option<regex::Regex>,
}

impl<'a> Query<'a> {
    fn parse(arguments: &'a Value) -> Result<Self> {
        let object = arguments
            .as_object()
            .ok_or_else(|| Error::Protocol("GetMcpTools arguments must be a JSON object".into()))?;
        for key in ["server", "toolName", "pattern"] {
            if object.get(key).is_some_and(|value| {
                !value.is_string()
                    || (key != "pattern"
                        && value.as_str().is_none_or(|value| value.trim().is_empty()))
            }) {
                return Err(Error::Protocol(format!(
                    "GetMcpTools {key} must be a non-empty string (pattern may be empty)"
                )));
            }
        }
        let server = arguments.get("server").and_then(Value::as_str);
        let tool = arguments.get("toolName").and_then(Value::as_str);
        let pattern = arguments.get("pattern").and_then(Value::as_str);
        if tool.is_some() && (server.is_none() || pattern.is_some()) {
            return Err(Error::Protocol(
                "GetMcpTools toolName requires server and cannot be combined with pattern".into(),
            ));
        }
        if pattern.is_some_and(|pattern| pattern.chars().count() > 256) {
            return Err(Error::Protocol(
                "GetMcpTools pattern exceeds 256 characters".into(),
            ));
        }
        let pattern = pattern
            .map(regex::Regex::new)
            .transpose()
            .map_err(|error| Error::Protocol(format!("invalid GetMcpTools pattern: {error}")))?;
        Ok(Self {
            server,
            tool,
            pattern,
        })
    }
}

fn discover(
    query: &Query<'_>,
    context: &ExecContext,
    success: &pb::McpStateSuccess,
) -> DiscoveryResult {
    if let (Some(server), Some(tool)) = (query.server, query.tool) {
        return exact_definition(context, success, server, tool);
    }
    let mut servers = success
        .servers
        .iter()
        .filter(|server| {
            query
                .server
                .is_none_or(|filter| filter == server.server_identifier)
        })
        .collect::<Vec<_>>();
    servers.sort_by(|left, right| left.server_identifier.cmp(&right.server_identifier));
    if query.server.is_some() && servers.is_empty() {
        return Err((
            "server_not_found",
            "The requested MCP server is absent from live state.",
        ));
    }
    let server_index = query.server.is_none() && query.pattern.is_none();
    let mut entries = Vec::new();
    for server in servers {
        let status = server.status.as_deref().unwrap_or("unknown");
        if server_index {
            entries.push(serde_json::json!({
                "server": server.server_identifier,
                "serverName": server.server_name,
                "serverStatus": status,
                "toolCount": server.tools.len(),
                "routableToolCount": server.tools.iter().filter(|tool| {
                    route_candidate(context, success, server, tool) && server_available(server)
                }).count(),
            }));
            continue;
        }
        let server_matches = query.server.is_none()
            && query.pattern.as_ref().is_some_and(|pattern| {
                pattern.is_match(&server.server_identifier) || pattern.is_match(&server.server_name)
            });
        let mut tools = server
            .tools
            .iter()
            .filter(|tool| {
                server_matches
                    || query
                        .pattern
                        .as_ref()
                        .is_none_or(|pattern| pattern.is_match(&tool.tool_name))
            })
            .collect::<Vec<_>>();
        tools.sort_by(|left, right| left.tool_name.cmp(&right.tool_name));
        for tool in tools {
            entries.push(serde_json::json!({
                "server": server.server_identifier,
                "serverName": server.server_name,
                "serverStatus": status,
                "toolName": tool.tool_name,
                "routable": route_candidate(context, success, server, tool) && server_available(server),
            }));
        }
    }
    Ok(bounded_index(
        if server_index { "servers" } else { "tools" },
        entries,
    ))
}

fn bounded_index(key: &str, entries: Vec<Value>) -> Value {
    let total = entries.len();
    let mut result = serde_json::json!({
        (key): [],
        "totalMatches": total,
        "returnedMatches": total,
        "truncated": false,
        "hint": INDEX_HINT,
    });
    // Reserve the widest counters and the narrowing hint before adding entries;
    // otherwise metadata can push complete JSON over the replay limit.
    let mut bytes = result.to_string().len();
    let mut retained = Vec::new();
    for entry in entries {
        let added = entry.to_string().len() + usize::from(!retained.is_empty());
        if bytes.saturating_add(added) > MCP_TEXT_LIMIT {
            break;
        }
        bytes += added;
        retained.push(entry);
    }
    result["returnedMatches"] = serde_json::json!(retained.len());
    result["truncated"] = serde_json::json!(retained.len() < total);
    result[key] = Value::Array(retained);
    result
}

fn route_candidate(
    context: &ExecContext,
    success: &pb::McpStateSuccess,
    server: &pb::McpStateServer,
    tool: &pb::McpToolDefinition,
) -> bool {
    context
        .mcp_routes
        .get(&(server.server_identifier.clone(), tool.tool_name.clone()))
        .is_some_and(|route| {
            if route.requires_discovery {
                return discovery_identity_matches(context, success, server, tool, route)
                    && route.discovered.get().is_none_or(|known| known == tool);
            }
            !route.name.trim().is_empty()
                && route.name == tool.name
                && route.provider_identifier == tool.provider_identifier
                && route.tool_name == tool.tool_name
        })
}

fn discovery_identity_matches(
    context: &ExecContext,
    success: &pb::McpStateSuccess,
    server: &pb::McpStateServer,
    tool: &pb::McpToolDefinition,
    route: &McpRoute,
) -> bool {
    let provider = tool.provider_identifier.as_str();
    if tool.name.trim().is_empty()
        || provider.trim().is_empty()
        || route.tool_name != tool.tool_name
        || !(provider == server.server_identifier || provider == route.provider_identifier)
    {
        return false;
    }
    let live_conflict = success.servers.iter().any(|other| {
        other.server_identifier != server.server_identifier
            && (other.server_identifier == provider || other.server_name == provider)
    });
    let authorized_conflict = context.mcp_routes.iter().any(|((identifier, _), other)| {
        identifier != &server.server_identifier
            && (identifier == provider || other.provider_identifier == provider)
    });
    !live_conflict && !authorized_conflict
}

fn server_available(server: &pb::McpStateServer) -> bool {
    server
        .status
        .as_deref()
        .is_none_or(|status| matches!(status.to_ascii_lowercase().as_str(), "connected" | "ready"))
}

fn exact_definition(
    context: &ExecContext,
    success: &pb::McpStateSuccess,
    server_id: &str,
    tool_name: &str,
) -> DiscoveryResult {
    let mut servers = success
        .servers
        .iter()
        .filter(|server| server.server_identifier == server_id);
    let Some(server) = servers.next() else {
        return Err((
            "server_not_found",
            "The requested MCP server is absent from live state.",
        ));
    };
    if servers.next().is_some() {
        return Err((
            "route_changed",
            "Live MCP state contains conflicting server identities. Refresh the turn context before calling.",
        ));
    }
    if !server_available(server) {
        let status = server
            .status
            .as_deref()
            .unwrap_or_default()
            .to_ascii_lowercase();
        return if status.contains("auth") || status.contains("permission") {
            Err((
                "permission_denied",
                "The MCP server requires authentication or permission. Use its authorized authentication flow; do not infer arguments.",
            ))
        } else if matches!(status.as_str(), "disconnected" | "disabled" | "stopped") {
            Err((
                "server_disconnected",
                "The MCP server is disconnected or disabled. Reconnect it before querying the definition.",
            ))
        } else {
            Err((
                "server_unavailable",
                "The MCP server is not ready. Wait for a state change before retrying.",
            ))
        };
    }
    let mut tools = server
        .tools
        .iter()
        .filter(|tool| tool.tool_name == tool_name);
    let Some(tool) = tools.next() else {
        return Err((
            "tool_not_found",
            "The requested tool is absent from the MCP server.",
        ));
    };
    if tools.next().is_some() {
        return Err((
            "route_changed",
            "Live MCP state contains conflicting tool identities. Refresh the turn context before calling.",
        ));
    }
    let Some(route) = context
        .mcp_routes
        .get(&(server_id.to_string(), tool_name.to_string()))
    else {
        return Err((
            "not_routable",
            "This tool has no authorized route in this turn. Discovery cannot register or authorize it; refresh the turn context.",
        ));
    };
    let identity_matches = if route.requires_discovery {
        discovery_identity_matches(context, success, server, tool, route)
            && route.discovered.get().is_none_or(|known| known == tool)
    } else {
        !route.name.trim().is_empty()
            && !route.provider_identifier.trim().is_empty()
            && route.name == tool.name
            && route.provider_identifier == tool.provider_identifier
            && route.tool_name == tool.tool_name
    };
    if !identity_matches {
        return Err((
            "route_changed",
            "The live tool identity differs from this turn's executable route. Refresh the turn context before calling.",
        ));
    }
    let value = serde_json::json!({
        "tools": [{
            "server": server.server_identifier,
            "serverName": server.server_name,
            "serverStatus": server.status.as_deref().unwrap_or("unknown"),
            "toolName": tool.tool_name,
            "description": tool.description,
            "inputSchema": schema(tool)?,
        }],
        "serverInstructions": server.instructions.iter()
            .map(|value| value.instructions.as_str())
            .filter(|value| !value.trim().is_empty())
            .collect::<Vec<_>>(),
    });
    if value.to_string().len() > MCP_TEXT_LIMIT {
        return Err((
            "definition_too_large",
            "The complete tool definition and server instructions exceed 32 KiB. Use an already available authorized direct definition only if it is complete and equivalent; otherwise stop. Do not guess arguments or repeat this exact query without a definition change.",
        ));
    }
    if route.requires_discovery {
        if let Err(candidate) = route.discovered.set(tool.clone()) {
            if route.discovered.get() != Some(&candidate) {
                return Err((
                    "route_changed",
                    "A concurrent discovery resolved a different definition for this route. Refresh the turn context before calling.",
                ));
            }
        }
    }
    Ok(value)
}

fn schema(tool: &pb::McpToolDefinition) -> DiscoveryResult {
    let value = match tool.input_schema_json.as_deref() {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str::<Value>(raw)
            .map_err(|_| ("invalid_schema", "The MCP input schema is not valid JSON."))?,
        _ => tool.input_schema.as_ref().map(prost_json).ok_or((
            "missing_schema",
            "The MCP tool has no input schema. Do not infer arguments.",
        ))?,
    };
    if !value.is_object()
        || value
            .get("type")
            .is_some_and(|kind| kind.as_str() != Some("object"))
        || value
            .get("properties")
            .is_some_and(|properties| !properties.is_object())
        || value.get("required").is_some_and(|required| {
            required
                .as_array()
                .is_none_or(|items| items.iter().any(|item| !item.is_string()))
        })
    {
        return Err((
            "invalid_schema",
            "The MCP input schema must describe object arguments with valid properties and required fields.",
        ));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cursor::tools::{
            codec,
            runtime::{ExecStage, McpRoute},
        },
        model::{limit_tool_result_text, ToolCall},
    };
    use serde_json::json;

    fn fixture() -> (ExecContext, pb::McpStateSuccess) {
        let tool = pb::McpToolDefinition {
            name: "docs-search".into(),
            provider_identifier: "docs-provider".into(),
            tool_name: "search".into(),
            description: "Search docs".into(),
            input_schema_json: Some(
                json!({
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                })
                .to_string(),
            ),
            ..Default::default()
        };
        let mut context = ExecContext::default();
        context.mcp_routes.insert(
            ("docs".into(), "search".into()),
            McpRoute {
                name: tool.name.clone(),
                provider_identifier: tool.provider_identifier.clone(),
                tool_name: tool.tool_name.clone(),
                description: tool.description.clone(),
                requires_discovery: false,
                discovered: Default::default(),
            },
        );
        let state = pb::McpStateSuccess {
            servers: vec![pb::McpStateServer {
                server_identifier: "docs".into(),
                server_name: "Docs".into(),
                status: Some("ready".into()),
                tools: vec![tool],
                instructions: vec![pb::McpInstructions {
                    server_name: "Docs".into(),
                    server_identifier: "docs".into(),
                    instructions: "Use the project's docs scope.".into(),
                }],
                ..Default::default()
            }],
        };
        (context, state)
    }

    fn meta_fixture() -> (ExecContext, pb::McpStateSuccess) {
        let (mut context, mut state) = fixture();
        let route = context
            .mcp_routes
            .get_mut(&("docs".into(), "search".into()))
            .unwrap();
        route.requires_discovery = true;
        route.provider_identifier = "Docs".into();
        state.servers[0].tools[0].name = "custom.actual.wire".into();
        state.servers[0].tools[0].provider_identifier = "Docs".into();
        (context, state)
    }

    fn lookup(
        arguments: Value,
        context: &ExecContext,
        state: &pb::McpStateSuccess,
    ) -> DiscoveryResult {
        discover(&Query::parse(&arguments).unwrap(), context, state)
    }

    fn pending(arguments: Value, context: ExecContext) -> PendingExec {
        PendingExec {
            call: ToolCall {
                index: 0,
                call_id: "discover".into(),
                model_call_id: "model:0".into(),
                name: "GetMcpTools".into(),
                arguments_text: arguments.to_string(),
                arguments,
                argument_error: None,
            },
            context,
            started_at_ms: 0,
            stdout: String::new(),
            stderr: String::new(),
            stage: ExecStage::Direct,
        }
    }

    #[test]
    fn no_arguments_return_only_a_server_index() {
        let (context, state) = fixture();
        let value = lookup(json!({}), &context, &state).unwrap();
        assert_eq!(value["totalMatches"], 1);
        assert_eq!(value["servers"][0]["server"], "docs");
        assert_eq!(value["servers"][0]["toolCount"], 1);
        assert_eq!(value["servers"][0]["routableToolCount"], 1);
        assert!(value.get("tools").is_none());
        assert!(!value.to_string().contains("inputSchema"));
        assert!(!value.to_string().contains("Search docs"));
    }

    #[test]
    fn batch_queries_never_load_or_validate_schemas() {
        let (context, mut state) = fixture();
        state.servers[0].tools[0].input_schema_json = Some("not JSON".repeat(MCP_TEXT_LIMIT));
        for arguments in [
            json!({"server": "docs"}),
            json!({"pattern": "docs"}),
            json!({"server": "docs", "pattern": "search"}),
        ] {
            let value = lookup(arguments, &context, &state).unwrap();
            assert_eq!(value["tools"][0]["toolName"], "search");
            assert!(value["tools"][0].get("inputSchema").is_none());
            assert!(value["tools"][0].get("description").is_none());
            assert!(value.get("serverInstructions").is_none());
            assert!(value.to_string().len() < 1024);
        }
    }

    #[test]
    fn a_scoped_pattern_matches_tool_names_not_the_server_name() {
        let (context, state) = fixture();
        let value = lookup(
            json!({"server": "docs", "pattern": "docs"}),
            &context,
            &state,
        )
        .unwrap();
        assert_eq!(value["tools"], json!([]));
        assert_eq!(value["totalMatches"], 0);
        let value = lookup(json!({"pattern": "Docs"}), &context, &state).unwrap();
        assert_eq!(value["tools"][0]["toolName"], "search");
    }

    #[test]
    fn arguments_validate_types_combinations_regex_and_character_limit() {
        for arguments in [
            Value::Null,
            json!([]),
            json!({"server": null}),
            json!({"server": ""}),
            json!({"server": " "}),
            json!({"server": 1}),
            json!({"toolName": "search"}),
            json!({"server": "docs", "toolName": ""}),
            json!({"server": "docs", "toolName": true}),
            json!({"server": "docs", "toolName": "search", "pattern": "search"}),
            json!({"pattern": 1}),
            json!({"pattern": "["}),
            json!({"pattern": "(?=search)"}),
            json!({"pattern": "a".repeat(257)}),
            json!({"pattern": "中".repeat(257)}),
        ] {
            assert!(Query::parse(&arguments).is_err(), "{arguments}");
        }
        assert!(Query::parse(&json!({"pattern": "中".repeat(256)})).is_ok());
        assert!(Query::parse(&json!({"pattern": ""})).is_ok());
    }

    #[test]
    fn exact_definition_is_complete_repeatable_and_dispatchable() {
        let (context, state) = fixture();
        let arguments = json!({"server": "docs", "toolName": "search"});
        let result = pb::McpStateExecResult {
            result: Some(pb::mcp_state_exec_result::Result::Success(state)),
        };
        let first = complete(pending(arguments.clone(), context.clone()), &result).unwrap();
        let second = complete(pending(arguments, context.clone()), &result).unwrap();
        assert!(!first.result().is_error);
        assert_eq!(first.result().content, second.result().content);
        assert_eq!(
            first.result().content,
            limit_tool_result_text("GetMcpTools", &first.result().content)
        );
        let value: Value = serde_json::from_str(&first.result().content).unwrap();
        assert_eq!(
            value["tools"][0]["inputSchema"]["required"],
            json!(["query"])
        );
        assert_eq!(
            value["serverInstructions"],
            json!(["Use the project's docs scope."])
        );
        let mut call = pending(
            json!({"server": "docs", "toolName": "search", "arguments": {"query": "api"}}),
            context.clone(),
        )
        .call;
        call.name = "CallMcpTool".into();
        let route = &context.mcp_routes[&("docs".into(), "search".into())];
        let wire = codec::mcp_meta_request(1, &call, "docs", route, None).unwrap();
        let Some(pb::agent_server_message::Message::ExecServerMessage(exec)) = wire.message else {
            panic!("expected executable MCP request");
        };
        let Some(pb::exec_server_message::Message::McpArgs(args)) = exec.message else {
            panic!("expected MCP arguments");
        };
        assert_eq!(args.name, route.name);
        assert_eq!(args.provider_identifier, route.provider_identifier);
        assert_eq!(args.tool_name, route.tool_name);
        assert_eq!(args.server_identifier, "docs");
    }

    #[test]
    fn original_tool_names_resolve_through_the_captured_wire_identity() {
        for (wire_name, provider) in [
            ("arbitrary.wire", "docs-provider"),
            ("mcp__docs__search", "docs-provider"),
            ("mcp-docs-search", "docs"),
            ("identifier-alias", "docs"),
        ] {
            let (mut context, mut state) = fixture();
            let route = context
                .mcp_routes
                .get_mut(&("docs".into(), "search".into()))
                .unwrap();
            route.name = wire_name.into();
            route.provider_identifier = provider.into();
            let tool = &mut state.servers[0].tools[0];
            tool.name = wire_name.into();
            tool.provider_identifier = provider.into();

            let index = lookup(json!({"server": "docs"}), &context, &state).unwrap();
            assert_eq!(index["tools"][0]["toolName"], "search");
            assert_eq!(index["tools"][0]["routable"], true);
            let definition = lookup(
                json!({"server": "docs", "toolName": "search"}),
                &context,
                &state,
            )
            .unwrap();
            assert_eq!(definition["tools"][0]["toolName"], "search");
            assert_eq!(definition["tools"][0]["inputSchema"]["type"], "object");

            let mut call = pending(
                json!({"server": "docs", "toolName": "search", "arguments": {"query": "api"}}),
                context.clone(),
            )
            .call;
            call.name = "CallMcpTool".into();
            let route = &context.mcp_routes[&("docs".into(), "search".into())];
            let wire = codec::mcp_meta_request(1, &call, "docs", route, None).unwrap();
            let Some(pb::agent_server_message::Message::ExecServerMessage(exec)) = wire.message
            else {
                panic!("expected executable MCP request");
            };
            let Some(pb::exec_server_message::Message::McpArgs(args)) = exec.message else {
                panic!("expected MCP arguments");
            };
            assert_eq!(args.name, wire_name);
            assert_eq!(args.provider_identifier, provider);
            assert_eq!(args.tool_name, "search");
            assert_eq!(args.server_identifier, "docs");
        }
    }

    #[test]
    fn meta_only_discovery_binds_the_real_wire_for_shared_exec_contexts() {
        for (provider, live_name) in [
            ("Docs", "Docs"),
            ("docs", "Docs"),
            ("Docs", "Live docs title"),
        ] {
            let (context, mut state) = meta_fixture();
            state.servers[0].server_name = live_name.into();
            state.servers[0].tools[0].provider_identifier = provider.into();
            let other_exec = context.clone();
            let key = ("docs".into(), "search".into());
            let route = &context.mcp_routes[&key];
            let mut call = pending(
                json!({"server": "docs", "toolName": "search", "arguments": {"query": "api"}}),
                context.clone(),
            )
            .call;
            call.name = "CallMcpTool".into();
            let error = codec::mcp_meta_request(1, &call, "docs", route, None).unwrap_err();
            assert!(error.to_string().contains("call GetMcpTools"));
            let index = lookup(json!({"server": "docs"}), &context, &state).unwrap();
            assert_eq!(index["tools"][0]["routable"], true);
            assert!(index["hint"].as_str().unwrap().contains("preauthorized"));
            assert!(route.discovered.get().is_none());
            let arguments = json!({"server": "docs", "toolName": "search"});
            let definition = lookup(arguments.clone(), &context, &state).unwrap();
            assert_eq!(lookup(arguments, &other_exec, &state).unwrap(), definition);
            assert_eq!(route.discovered.get(), Some(&state.servers[0].tools[0]));
            assert_eq!(route.name, "docs-search");
            let shared_route = &other_exec.mcp_routes[&key];
            let wire = codec::mcp_meta_request(1, &call, "docs", shared_route, None).unwrap();
            let Some(pb::agent_server_message::Message::ExecServerMessage(exec)) = wire.message
            else {
                panic!("expected executable MCP request");
            };
            let Some(pb::exec_server_message::Message::McpArgs(args)) = exec.message else {
                panic!("expected MCP arguments");
            };
            assert_eq!(args.name, "custom.actual.wire");
            assert_eq!(args.provider_identifier, provider);
            assert_eq!(args.tool_name, "search");
            assert_eq!(context.mcp_routes.len(), 1);
            let (another_turn, _) = meta_fixture();
            assert!(another_turn.mcp_routes[&key].discovered.get().is_none());
        }
    }

    #[test]
    fn failed_meta_only_queries_do_not_bind_a_definition() {
        for failure in [
            "missing",
            "invalid",
            "oversized",
            "instructions",
            "provider",
            "wire",
            "offline",
        ] {
            let (context, mut state) = meta_fixture();
            let tool = &mut state.servers[0].tools[0];
            let expected = match failure {
                "missing" => {
                    tool.input_schema_json = None;
                    "missing_schema"
                }
                "invalid" => {
                    tool.input_schema_json = Some("{".into());
                    "invalid_schema"
                }
                "oversized" => {
                    tool.input_schema_json = Some(
                        json!({
                            "type": "object",
                            "description": "x".repeat(MCP_TEXT_LIMIT),
                        })
                        .to_string(),
                    );
                    "definition_too_large"
                }
                "instructions" => {
                    state.servers[0].instructions[0].instructions = "x".repeat(MCP_TEXT_LIMIT);
                    "definition_too_large"
                }
                "provider" => {
                    tool.provider_identifier = "unapproved-provider".into();
                    "route_changed"
                }
                "wire" => {
                    tool.name.clear();
                    "route_changed"
                }
                "offline" => {
                    state.servers[0].status = Some("disconnected".into());
                    "server_disconnected"
                }
                _ => unreachable!(),
            };
            let error = lookup(
                json!({"server": "docs", "toolName": "search"}),
                &context,
                &state,
            )
            .unwrap_err();
            assert_eq!(error.0, expected, "{failure}");
            assert!(context.mcp_routes[&("docs".into(), "search".into())]
                .discovered
                .get()
                .is_none());
        }
    }

    #[test]
    fn meta_only_provider_aliases_must_be_unique_and_preauthorized() {
        for conflict in ["live-name", "live-id", "authorized-alias", "changed-name"] {
            let (mut context, mut state) = meta_fixture();
            match conflict {
                "live-name" | "live-id" => {
                    let mut other = state.servers[0].clone();
                    other.server_identifier = if conflict == "live-id" {
                        "Docs".into()
                    } else {
                        "another-server".into()
                    };
                    state.servers.push(other);
                }
                "authorized-alias" => {
                    let other = context.mcp_routes[&("docs".into(), "search".into())].clone();
                    context
                        .mcp_routes
                        .insert(("another-server".into(), "search".into()), other);
                }
                "changed-name" => {
                    state.servers[0].server_name = "Unapproved server".into();
                    state.servers[0].tools[0].provider_identifier = "Unapproved server".into();
                }
                _ => unreachable!(),
            }
            assert_eq!(
                lookup(
                    json!({"server": "docs", "toolName": "search"}),
                    &context,
                    &state,
                )
                .unwrap_err()
                .0,
                "route_changed",
                "{conflict}"
            );
            assert!(context.mcp_routes[&("docs".into(), "search".into())]
                .discovered
                .get()
                .is_none());
        }
    }

    #[test]
    fn a_bound_meta_only_definition_cannot_be_replaced() {
        for field in ["wire", "provider", "schema", "description"] {
            let (context, mut state) = meta_fixture();
            let arguments = json!({"server": "docs", "toolName": "search"});
            lookup(arguments.clone(), &context, &state).unwrap();
            let original = state.servers[0].tools[0].clone();
            let tool = &mut state.servers[0].tools[0];
            match field {
                "wire" => tool.name = "different.wire".into(),
                "provider" => tool.provider_identifier = "docs".into(),
                "schema" => tool.input_schema_json = Some("{\"type\":\"object\"}".into()),
                "description" => tool.description.push_str(" changed"),
                _ => unreachable!(),
            }
            assert_eq!(
                lookup(arguments, &context, &state).unwrap_err().0,
                "route_changed",
                "{field}"
            );
            assert_eq!(
                context.mcp_routes[&("docs".into(), "search".into())]
                    .discovered
                    .get(),
                Some(&original)
            );
        }
    }

    #[test]
    fn concurrent_meta_only_queries_accept_only_one_identical_definition() {
        for changed in [false, true] {
            let (context, first) = meta_fixture();
            let second_context = context.clone();
            let mut second = first.clone();
            if changed {
                second.servers[0].tools[0].name = "different.wire".into();
            }
            let barrier = std::sync::Barrier::new(2);
            let (left, right) = std::thread::scope(|scope| {
                let left = scope.spawn(|| {
                    barrier.wait();
                    lookup(
                        json!({"server": "docs", "toolName": "search"}),
                        &context,
                        &first,
                    )
                });
                let right = scope.spawn(|| {
                    barrier.wait();
                    lookup(
                        json!({"server": "docs", "toolName": "search"}),
                        &second_context,
                        &second,
                    )
                });
                (left.join().unwrap(), right.join().unwrap())
            });
            if changed {
                assert_ne!(left.is_ok(), right.is_ok());
                assert_eq!(
                    left.err().or_else(|| right.err()).unwrap().0,
                    "route_changed"
                );
            } else {
                assert_eq!(left.unwrap(), right.unwrap());
            }
            assert!(context.mcp_routes[&("docs".into(), "search".into())]
                .discovered
                .get()
                .is_some());
        }
    }

    #[test]
    fn live_discovery_cannot_authorize_new_tools_or_same_named_tools_on_other_servers() {
        let (context, mut state) = fixture();
        let mut unauthorized_tool = state.servers[0].tools[0].clone();
        unauthorized_tool.tool_name = "unapproved".into();
        unauthorized_tool.name = "docs-unapproved".into();
        state.servers[0].tools.push(unauthorized_tool);
        let mut unauthorized_server = state.servers[0].clone();
        unauthorized_server.server_identifier = "unapproved-server".into();
        unauthorized_server.server_name = "Unapproved server".into();
        unauthorized_server.tools.truncate(1);
        state.servers.push(unauthorized_server);

        let result = pb::McpStateExecResult {
            result: Some(pb::mcp_state_exec_result::Result::Success(state)),
        };
        let completion =
            complete(pending(json!({"pattern": ".*"}), context.clone()), &result).unwrap();
        assert!(!completion.result().is_error);
        let index: Value = serde_json::from_str(&completion.result().content).unwrap();
        let tools = index["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 3);
        for tool in tools {
            let authorized = tool["server"] == "docs" && tool["toolName"] == "search";
            assert_eq!(tool["routable"], authorized);
            assert!(tool.get("inputSchema").is_none());
        }
        for arguments in [
            json!({"server": "docs", "toolName": "unapproved"}),
            json!({"server": "unapproved-server", "toolName": "search"}),
        ] {
            let completion = complete(pending(arguments, context.clone()), &result).unwrap();
            assert!(completion.result().is_error);
            let value: Value = serde_json::from_str(&completion.result().content).unwrap();
            assert_eq!(value["error"], "not_routable");
            assert!(value.get("tools").is_none());
        }
        assert_eq!(context.mcp_routes.len(), 1);
        assert!(context
            .mcp_routes
            .contains_key(&("docs".into(), "search".into())));
    }

    #[test]
    fn exact_queries_require_the_snapshot_route_and_live_identity() {
        let (mut context, mut state) = fixture();
        let arguments = json!({"server": "docs", "toolName": "search"});
        let route = context
            .mcp_routes
            .remove(&("docs".into(), "search".into()))
            .unwrap();
        assert_eq!(
            lookup(arguments.clone(), &context, &state).unwrap_err().0,
            "not_routable"
        );
        let index = lookup(json!({"server": "docs"}), &context, &state).unwrap();
        assert_eq!(index["tools"][0]["routable"], false);
        context
            .mcp_routes
            .insert(("docs".into(), "search".into()), route);
        state.servers[0].tools[0].provider_identifier = "another-provider".into();
        assert_eq!(
            lookup(arguments, &context, &state).unwrap_err().0,
            "route_changed"
        );
    }

    #[test]
    fn exact_queries_distinguish_absence_and_server_failures() {
        let (context, mut state) = fixture();
        assert_eq!(
            lookup(
                json!({"server": "absent", "toolName": "search"}),
                &context,
                &state,
            )
            .unwrap_err()
            .0,
            "server_not_found"
        );
        assert_eq!(
            lookup(
                json!({"server": "docs", "toolName": "absent"}),
                &context,
                &state,
            )
            .unwrap_err()
            .0,
            "tool_not_found"
        );
        for (status, code) in [
            ("disconnected", "server_disconnected"),
            ("disabled", "server_disconnected"),
            ("needsAuth", "permission_denied"),
            ("permissionDenied", "permission_denied"),
            ("loading", "server_unavailable"),
        ] {
            state.servers[0].status = Some(status.into());
            assert_eq!(
                lookup(
                    json!({"server": "docs", "toolName": "search"}),
                    &context,
                    &state,
                )
                .unwrap_err()
                .0,
                code
            );
            let index = lookup(json!({"server": "docs"}), &context, &state).unwrap();
            assert_eq!(index["tools"][0]["routable"], false);
        }
    }

    #[test]
    fn schemas_do_not_fabricate_empty_objects_or_return_invalid_json_as_text() {
        let (_, mut state) = fixture();
        let tool = &mut state.servers[0].tools[0];
        tool.input_schema_json = None;
        assert_eq!(schema(tool).unwrap_err().0, "missing_schema");
        for raw in [
            "{",
            "null",
            "[]",
            "\"schema\"",
            "{\"type\":\"string\"}",
            "{\"properties\":[]}",
            "{\"required\":[1]}",
        ] {
            tool.input_schema_json = Some(raw.into());
            assert_eq!(schema(tool).unwrap_err().0, "invalid_schema", "{raw}");
        }
        tool.input_schema_json = Some("{}".into());
        assert_eq!(schema(tool).unwrap(), json!({}));
        tool.input_schema_json = None;
        tool.input_schema = Some(prost_types::Value {
            kind: Some(prost_types::value::Kind::StructValue(prost_types::Struct {
                fields: Default::default(),
            })),
        });
        assert_eq!(schema(tool).unwrap(), json!({}));
    }

    #[test]
    fn exact_definition_checks_the_complete_serialized_byte_limit() {
        let (context, mut state) = fixture();
        state.servers[0].tools[0].description.clear();
        let arguments = json!({"server": "docs", "toolName": "search"});
        let overhead = lookup(arguments.clone(), &context, &state)
            .unwrap()
            .to_string()
            .len();
        for bytes in [MCP_TEXT_LIMIT - 1, MCP_TEXT_LIMIT, MCP_TEXT_LIMIT + 1] {
            state.servers[0].tools[0].description = "x".repeat(bytes - overhead);
            let result = lookup(arguments.clone(), &context, &state);
            if bytes > MCP_TEXT_LIMIT {
                assert_eq!(result.unwrap_err().0, "definition_too_large");
            } else {
                let content = result.unwrap().to_string();
                assert_eq!(content.len(), bytes);
                assert_eq!(limit_tool_result_text("GetMcpTools", &content), content);
            }
        }
    }

    #[test]
    fn oversized_instructions_return_an_error_instead_of_a_partial_schema() {
        let (context, mut state) = fixture();
        state.servers[0].instructions[0].instructions = "中\\\"".repeat(MCP_TEXT_LIMIT);
        let result = pb::McpStateExecResult {
            result: Some(pb::mcp_state_exec_result::Result::Success(state)),
        };
        let completion = complete(
            pending(json!({"server": "docs", "toolName": "search"}), context),
            &result,
        )
        .unwrap();
        assert!(completion.result().is_error);
        assert!(completion.result().content.len() <= MCP_TEXT_LIMIT);
        let value: Value = serde_json::from_str(&completion.result().content).unwrap();
        assert_eq!(value["error"], "definition_too_large");
        assert!(value.get("tools").is_none());
        assert!(value["message"]
            .as_str()
            .unwrap()
            .contains("otherwise stop"));
        let Some(pb::tool_call::Tool::GetMcpToolsToolCall(tool)) =
            completion.tool_call().tool.as_ref()
        else {
            panic!("expected discovery wire state");
        };
        let Some(pb::get_mcp_tools_agent_result::Result::Error(error)) = tool
            .result
            .as_ref()
            .and_then(|result| result.result.as_ref())
        else {
            panic!("expected discovery error");
        };
        assert_eq!(error.error, completion.result().content);
    }

    #[test]
    fn duplicate_live_identities_are_not_returned_as_definitions() {
        let (context, mut state) = fixture();
        let arguments = json!({"server": "docs", "toolName": "search"});
        state.servers.push(state.servers[0].clone());
        assert_eq!(
            lookup(arguments.clone(), &context, &state).unwrap_err().0,
            "route_changed"
        );
        state.servers.pop();
        let duplicate = state.servers[0].tools[0].clone();
        state.servers[0].tools.push(duplicate);
        assert_eq!(
            lookup(arguments, &context, &state).unwrap_err().0,
            "route_changed"
        );
    }

    #[test]
    fn bounded_indexes_keep_complete_entries_totals_and_narrowing_hint() {
        let entries = (0..1000)
            .map(|index| {
                json!({
                    "server": "server",
                    "toolName": format!("tool-{index}-{}", "中\\\"".repeat(30)),
                    "serverStatus": "ready",
                })
            })
            .collect::<Vec<_>>();
        let value = bounded_index("tools", entries.clone());
        let content = value.to_string();
        assert!(content.len() <= MCP_TEXT_LIMIT);
        assert_eq!(value["totalMatches"], 1000);
        assert_eq!(value["truncated"], true);
        let retained = value["tools"].as_array().unwrap();
        assert_eq!(value["returnedMatches"], retained.len());
        assert_eq!(retained, &entries[..retained.len()]);
        assert!(value["hint"].as_str().unwrap().contains("not paginated"));
        assert_eq!(serde_json::from_str::<Value>(&content).unwrap(), value);
        let value = bounded_index(
            "tools",
            vec![json!({"toolName": "x".repeat(MCP_TEXT_LIMIT)})],
        );
        assert_eq!(value["totalMatches"], 1);
        assert_eq!(value["returnedMatches"], 0);
        assert!(value.to_string().len() <= MCP_TEXT_LIMIT);
    }

    #[test]
    fn indexes_are_stable_across_live_state_ordering() {
        let (context, mut state) = fixture();
        let mut server = state.servers[0].clone();
        server.server_identifier = "another".into();
        state.servers.push(server);
        let mut tool = state.servers[0].tools[0].clone();
        tool.tool_name = "another".into();
        state.servers[0].tools.push(tool);
        for arguments in [json!({}), json!({"pattern": ".*"})] {
            let before = lookup(arguments.clone(), &context, &state).unwrap();
            state.servers.reverse();
            for server in &mut state.servers {
                server.tools.reverse();
            }
            assert_eq!(lookup(arguments, &context, &state).unwrap(), before);
        }
    }

    #[test]
    fn rejected_and_invalid_requests_produce_complete_error_results() {
        let (context, _) = fixture();
        let rejected = pb::McpStateExecResult {
            result: Some(pb::mcp_state_exec_result::Result::Rejected(
                pb::McpStateRejected {
                    reason: "Permission denied".into(),
                },
            )),
        };
        for (arguments, code) in [
            (json!({}), "permission_denied"),
            (json!({"pattern": "["}), "invalid_arguments"),
        ] {
            let completion = complete(pending(arguments, context.clone()), &rejected).unwrap();
            assert!(completion.result().is_error);
            let value: Value = serde_json::from_str(&completion.result().content).unwrap();
            assert_eq!(value["error"], code);
        }
        let (content, is_error, _) = failure("state_error", &"\"中".repeat(MCP_TEXT_LIMIT));
        assert!(is_error);
        assert!(content.len() <= MCP_TEXT_LIMIT);
        assert!(serde_json::from_str::<Value>(&content).is_ok());
    }
}
