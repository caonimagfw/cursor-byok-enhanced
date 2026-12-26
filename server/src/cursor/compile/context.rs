//! Compiles rules, skills, MCP metadata, and environment context.
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};

use prost::Message;
use serde_json::Value;

use crate::{
    cursor::{
        protocol::proto::agent::v1 as pb, services::context_sync::RequestContextSynchronizer,
        tools::runtime::McpRoute,
    },
    model::{normalize_tool_name, ToolDefinition},
    store::BlobId,
    Error, Result,
};

pub async fn hydrate(
    request: &pb::AgentRunRequest,
    context_sync: &RequestContextSynchronizer,
    conversation_id: &str,
) -> Result<pb::RequestContext> {
    let parts = request
        .action
        .as_ref()
        .and_then(|action| action.request_context_parts.as_ref());
    // Headless clients (for example `cursor-agent -p`) can start a
    // context-bearing action without inlining a RequestContext or uploading
    // context blobs. Ask the client to compute it through the exec resource
    // protocol, the same way blob-referenced context is loaded.
    if parts.is_none()
        && inline_request_context(request).is_none()
        && expects_request_context(request)
    {
        // The client computes its context locally and answers in milliseconds;
        // keep the wait short so clients that cannot answer are not stalled.
        return match context_sync
            .load_with_timeout(conversation_id, std::time::Duration::from_secs(10))
            .await
        {
            Ok(loaded) => Ok(loaded),
            Err(error) => {
                tracing::warn!(
                    %error,
                    "cannot load Cursor request context; continuing without it"
                );
                Ok(pb::RequestContext::default())
            }
        };
    }
    let mut context = request_context(request).cloned().unwrap_or_default();
    let Some(parts) = parts else {
        if is_background_completion(request) {
            return context_sync.load(conversation_id).await;
        }
        return Ok(context);
    };

    if let Some(current) = context_sync
        .refresh_if_missing(parts, conversation_id)
        .await?
    {
        if current.env.is_some() {
            context.env = current.env;
        }
        if current.user_permissions_auto_run.is_some() {
            context.user_permissions_auto_run = current.user_permissions_auto_run;
        }
        if current.project_permissions_auto_run.is_some() {
            context.project_permissions_auto_run = current.project_permissions_auto_run;
        }
        if current.admin_permissions_auto_run.is_some() {
            context.admin_permissions_auto_run = current.admin_permissions_auto_run;
        }
        context.rules = current.rules;
        context.non_file_rules = current.non_file_rules;
        context.cloud_rule = current.cloud_rule;
        context.agent_skills = current.agent_skills;
        context.skill_options = current.skill_options;
        context.custom_subagents = current.custom_subagents;
        context.tools = current.tools;
        context.mcp_instructions = current.mcp_instructions;
        context.mcp_file_system_options = current.mcp_file_system_options;
        context.mcp_meta_tool_options = current.mcp_meta_tool_options;
        return Ok(context);
    }

    if let Some(part) = decode_part::<pb::RequestContextRulesPart>(
        "rules",
        &parts.rules_blob_id,
        parts.rules_byte_length,
        context_sync,
    )
    .await?
    {
        context.rules = part.rules;
        context.non_file_rules = part.non_file_rules;
        context.cloud_rule = part.cloud_rule;
    }
    if let Some(part) = decode_part::<pb::RequestContextSkillsPart>(
        "skills",
        &parts.skills_blob_id,
        parts.skills_byte_length,
        context_sync,
    )
    .await?
    {
        context.agent_skills = part.agent_skills;
        context.skill_options = part.skill_options;
    }
    if let Some(part) = decode_part::<pb::RequestContextSubagentsPart>(
        "subagents",
        &parts.subagents_blob_id,
        parts.subagents_byte_length,
        context_sync,
    )
    .await?
    {
        context.custom_subagents = part.custom_subagents;
    }
    if let Some(part) = decode_part::<pb::RequestContextMcpsPart>(
        "MCP",
        &parts.mcps_blob_id,
        parts.mcps_byte_length,
        context_sync,
    )
    .await?
    {
        context.tools = part.tools;
        context.mcp_instructions = part.mcp_instructions;
        context.mcp_file_system_options = part.mcp_file_system_options;
        context.mcp_meta_tool_options = part.mcp_meta_tool_options;
    }
    Ok(context)
}

fn is_background_completion(request: &pb::AgentRunRequest) -> bool {
    matches!(
        request
            .action
            .as_ref()
            .and_then(|action| action.action.as_ref()),
        Some(pb::conversation_action::Action::BackgroundTaskCompletionAction(_))
    )
}

async fn decode_part<T: Message + Default>(
    name: &str,
    raw_id: &[u8],
    expected_length: u32,
    context_sync: &RequestContextSynchronizer,
) -> Result<Option<T>> {
    if raw_id.is_empty() {
        if expected_length != 0 {
            return Err(Error::Protocol(format!(
                "{name} context has a byte length but no BlobID"
            )));
        }
        return Ok(None);
    }
    let id = BlobId::from_bytes(raw_id)?;
    let data = context_sync.get(&id).await?.ok_or_else(|| {
        Error::Protocol(format!(
            "{name} context Blob is missing: {}",
            id.to_base64()
        ))
    })?;
    if data.len() != expected_length as usize {
        return Err(Error::Protocol(format!(
            "{name} context Blob length mismatch: expected {expected_length}, got {}",
            data.len()
        )));
    }
    T::decode(data.as_slice())
        .map(Some)
        .map_err(|error| Error::Protocol(format!("invalid {name} context Blob: {error}")))
}

/// 把本地 md 规则目录(rules 服务的存储)合并进请求上下文,
/// 使 BYOK 运行在 IDE 未携带这些规则时也能消费它们。
/// 与 IDE 已发规则按内容去重;读取失败只告警,不影响运行。
pub fn merge_local_rules(context: &mut pb::RequestContext, rules_dir: &Path) {
    let records = match crate::cursor::services::knowledge::RuleStore::open(rules_dir.into())
        .and_then(|store| store.list())
    {
        Ok(records) => records,
        Err(error) => {
            tracing::warn!(%error, "cannot read local rules; continuing without them");
            return;
        }
    };
    let existing = context
        .rules
        .iter()
        .chain(context.non_file_rules.iter())
        .map(|rule| rule.content.trim().to_owned())
        .chain(context.cloud_rule.iter().map(|rule| rule.trim().to_owned()))
        .collect::<HashSet<_>>();
    for record in records {
        if record.knowledge.trim().is_empty() || existing.contains(record.knowledge.trim()) {
            continue;
        }
        context.non_file_rules.push(pb::CursorRule {
            content: record.knowledge,
            ..Default::default()
        });
    }
}

pub fn request_context(request: &pb::AgentRunRequest) -> Option<&pb::RequestContext> {
    request
        .action
        .as_ref()
        .and_then(|action| action.request_context_parts.as_ref())
        .and_then(|parts| parts.dynamic_context.as_ref())
        .or_else(|| inline_request_context(request))
}

/// Request context carried directly on the conversation action.
fn inline_request_context(request: &pb::AgentRunRequest) -> Option<&pb::RequestContext> {
    match request.action.as_ref()?.action.as_ref()? {
        pb::conversation_action::Action::UserMessageAction(action) => {
            action.request_context.as_ref()
        }
        pb::conversation_action::Action::ExecutePlanAction(action) => {
            action.request_context.as_ref()
        }
        pb::conversation_action::Action::ResumeAction(action) => action.request_context.as_ref(),
        pb::conversation_action::Action::SubscriptionNotificationAction(action) => {
            action.request_context.as_ref()
        }
        _ => None,
    }
}

fn expects_request_context(request: &pb::AgentRunRequest) -> bool {
    matches!(
        request
            .action
            .as_ref()
            .and_then(|action| action.action.as_ref()),
        Some(
            pb::conversation_action::Action::UserMessageAction(_)
                | pb::conversation_action::Action::ExecutePlanAction(_)
        )
    )
}

/// How the MCP meta-tool catalogue is rendered into request context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpCatalogMode {
    /// Full tool descriptions and input schemas for runs without discovery.
    Full,
    /// Name-only discovery index, including markup and guidance in the budget.
    Compact { budget: u64 },
    /// No catalogue or discovery guidance.
    None,
}

/// Maximum estimated tokens allocated to a discovery index.
pub const MCP_CATALOG_COMPACT_TOKENS: u64 = 8_000;

/// Index budget for the resolved model window; zero denotes an unknown window.
pub fn mcp_catalog_budget(window: u64) -> u64 {
    if window == 0 {
        return 4_000;
    }
    (window / 20).min(MCP_CATALOG_COMPACT_TOKENS)
}

pub fn compile_context(context: &pb::RequestContext, mcp_mode: McpCatalogMode) -> String {
    let mut sections = Vec::new();
    let mut transcripts = None;
    if let Some(env) = &context.env {
        let workspace = env
            .workspace_paths
            .first()
            .map(String::as_str)
            .unwrap_or("");
        let repo = context.git_repos.iter().find(|repo| repo.path == workspace);
        // No calendar date here: the per-turn runtime message already stamps
        // the time, and a context that changed at midnight would invalidate the
        // cached prefix of every conversation in progress.
        sections.push(format!(
            "<user_info>\nOS Version: {}\n\nShell: {}\n\nWorkspace Path: {}\n\nIs directory a git repo: {}\n\nTerminals folder: {}\n\nNote: Prefer using absolute paths over relative paths as tool call args when possible.\n</user_info>",
            env.os_version,
            env.shell,
            workspace,
            repo.map(|repo| format!("Yes, at {}", repo.path)).unwrap_or_else(|| "No".into()),
            env.terminals_folder,
        ));
        if !env.agent_transcripts_folder.is_empty() {
            transcripts = Some(format!(
                "<agent_transcripts>\nAgent transcripts (past chats) live in {}. They have names like <uuid>.jsonl, cite parent chat transcripts to the user as [<title for chat <=6 words>\n](<uuid excluding .jsonl>). Don't discuss the folder structure.\n</agent_transcripts>",
                env.agent_transcripts_folder
            ));
        }
    }
    sections.extend(context.git_repos.iter().map(|repo| {
        format!(
            "<git_status>\nThis is the git status at the start of the conversation. Note that this status is a snapshot in time, and will not update during the conversation.\n\n\nGit repo: {}\n\n```\n{}\n```\n</git_status>",
            repo.path, repo.status
        )
    }));
    sections.extend(transcripts);
    let skill_contents = context
        .agent_skills
        .iter()
        .map(|skill| skill.content.as_str())
        .filter(|content| !content.is_empty())
        .collect::<HashSet<_>>();
    let mut rules = context
        .rules
        .iter()
        .chain(context.non_file_rules.iter())
        .filter(|rule| {
            !rule.content.trim().is_empty()
                && !is_skill_rule(rule)
                && !skill_contents.contains(rule.content.as_str())
        })
        .map(|rule| format!("<user_rule>\n{}\n</user_rule>", rule.content))
        .collect::<Vec<_>>();
    rules.extend(
        context
            .cloud_rule
            .iter()
            .map(|rule| format!("<user_rule>\n{rule}\n</user_rule>")),
    );
    if !rules.is_empty() {
        sections.push(format!("<rules>\n{}\n</rules>", rules.join("\n")));
    }
    let skills = context
        .agent_skills
        .iter()
        .filter(|skill| !skill.disable_model_invocation)
        .map(|skill| {
            format!(
                "<agent_skill fullPath=\"{}\">{}</agent_skill>",
                xml(&skill.full_path),
                xml(&skill.description),
            )
        })
        .collect::<Vec<_>>();
    if !skills.is_empty() {
        sections.push(format!(
            "<agent_skills>\n<available_skills>\n{}\n</available_skills>\n</agent_skills>",
            skills.join("\n")
        ));
    }
    let subagents = context
        .custom_subagents
        .iter()
        .map(|agent| {
            format!(
                "<subagent name=\"{}\">{}</subagent>",
                xml(&agent.name),
                agent.description
            )
        })
        .collect::<Vec<_>>();
    if !subagents.is_empty() {
        sections.push(format!(
            "<subagents>\n{}\n</subagents>",
            subagents.join("\n")
        ));
    }
    {
        let section = compile_mcp_section(context, mcp_mode);
        if !section.is_empty() {
            sections.push(section);
        }
    }
    let instructions = compile_mcp_instructions(context);
    if !instructions.is_empty() {
        sections.push(instructions);
    }
    sections.join("\n\n")
}

fn compile_mcp_section(context: &pb::RequestContext, mode: McpCatalogMode) -> String {
    if mode == McpCatalogMode::None {
        return String::new();
    }
    let entries = mcp_catalog_entries(context);
    if entries.is_empty() {
        return String::new();
    }
    if let McpCatalogMode::Compact { budget } = mode {
        for tier in 0..3 {
            if let Some(index) = compact_mcp_index(&entries, budget, tier) {
                return index;
            }
        }
        return String::new();
    }
    let servers = entries
        .values()
        .map(|(server, tool)| compile_mcp_descriptor(server, tool))
        .collect::<Vec<_>>();
    format!(
        "<mcp_meta_tools>\nUse CallMcpTool for a listed tool with a valid input schema. If its schema is absent, use an available direct definition or read its definition_path using an available file tool. Do not guess missing parameters.\n<mcp_meta_tool_servers>\n{}\n</mcp_meta_tool_servers>\n</mcp_meta_tools>",
        servers.join("\n")
    )
}

const MCP_DISCOVERY_GUIDANCE: &str = "Use GetMcpTools to search available server/tool names. If a valid definition is already available, call it directly; otherwise fetch its schema with {\"server\":\"<identifier>\",\"toolName\":\"<name>\"}, then use CallMcpTool. Only routes authorized for this turn are executable; discovery does not grant permissions.";

fn compact_mcp_index(entries: &McpCatalogEntries<'_>, budget: u64, tier: u8) -> Option<String> {
    let limit = usize::try_from(budget.saturating_mul(3)).unwrap_or(usize::MAX);
    let mut output = format!("<mcp_meta_tools>\n{MCP_DISCOVERY_GUIDANCE}\n");
    if output.len() > limit {
        return None;
    }
    let mut previous_server = None;
    if tier < 2 {
        for (identifier, name) in entries.keys() {
            if identifier.len() > limit || (tier == 0 && name.len() > limit) {
                return None;
            }
            if previous_server != Some(*identifier) {
                if previous_server.is_some() {
                    output.push_str("</server>\n");
                }
                output.push_str(&format!("<server identifier=\"{}\">\n", xml(identifier)));
                previous_server = Some(*identifier);
            }
            if tier == 0 {
                output.push_str(&format!("<tool name=\"{}\"/>\n", xml(name)));
            }
            if output.len() > limit {
                return None;
            }
        }
        if previous_server.is_some() {
            output.push_str("</server>\n");
        }
    }
    output.push_str("</mcp_meta_tools>");
    (output.len() <= limit && crate::model::estimate_text_tokens(&output) <= budget)
        .then_some(output)
}

fn compile_mcp_instructions(context: &pb::RequestContext) -> String {
    let mut instructions = std::collections::BTreeSet::new();
    for instruction in &context.mcp_instructions {
        if !instruction.instructions.trim().is_empty() {
            instructions.insert((
                instruction.server_identifier.as_str(),
                instruction.server_name.as_str(),
                instruction.instructions.as_str(),
            ));
        }
    }
    for server in context
        .mcp_meta_tool_options
        .iter()
        .flat_map(|options| &options.mcp_descriptors)
    {
        if let Some(instruction) = server
            .server_use_instructions
            .as_deref()
            .filter(|instruction| !instruction.trim().is_empty())
        {
            instructions.insert((
                server.server_identifier.as_str(),
                server.server_name.as_str(),
                instruction,
            ));
        }
    }
    instructions
        .into_iter()
        .map(|(identifier, name, instruction)| {
            format!(
                "<mcp_instructions server=\"{}\" name=\"{}\">{}</mcp_instructions>",
                xml(identifier),
                xml(name),
                xml(instruction),
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn compile_mcp_descriptor(server: &pb::McpDescriptor, tool: &pb::McpToolDescriptor) -> String {
    let mut lines = vec![format!(
        "<mcp_meta_tool_server name=\"{}\" identifier=\"{}\"><mcp_tool name=\"{}\">",
        xml(mcp_provider(server)),
        xml(&server.server_identifier),
        xml(&tool.tool_name),
    )];
    if let Some(path) = tool
        .definition_path
        .as_deref()
        .filter(|path| !path.trim().is_empty())
    {
        lines.push(format!("<definition_path>{}</definition_path>", xml(path)));
    }
    if let Some(description) = tool.description.as_deref() {
        lines.push(format!("<description>{}</description>", xml(description)));
    }
    if let Some(schema) = mcp_input_schema(tool) {
        lines.push(format!("<input_schema>{}</input_schema>", xml(&schema)));
    }
    lines.push("</mcp_tool></mcp_meta_tool_server>".into());
    lines.join("\n")
}

fn mcp_input_schema(tool: &pb::McpToolDescriptor) -> Option<String> {
    tool.input_schema_json
        .as_deref()
        .filter(|value| !value.trim().is_empty())
        .map(|value| {
            serde_json::from_str::<Value>(value)
                .map(|value| value.to_string())
                .unwrap_or_else(|_| value.to_string())
        })
        .or_else(|| {
            tool.input_schema
                .as_ref()
                .map(prost_value)
                .map(|value| value.to_string())
        })
}

pub fn meta_mcp_routes(
    context: &pb::RequestContext,
    dynamic: &BTreeMap<String, (pb::McpToolDefinition, ToolDefinition)>,
) -> HashMap<(String, String), McpRoute> {
    let entries = mcp_catalog_entries(context);
    let mut aliases: HashMap<&str, HashSet<&str>> = HashMap::new();
    for server in context
        .mcp_meta_tool_options
        .iter()
        .flat_map(|options| &options.mcp_descriptors)
    {
        for alias in [server.server_identifier.as_str(), mcp_provider(server)] {
            if !alias.trim().is_empty() {
                aliases
                    .entry(alias)
                    .or_default()
                    .insert(&server.server_identifier);
            }
        }
    }
    let mut candidates: HashMap<(&str, &str), &pb::McpToolDefinition> = HashMap::new();
    let mut conflicts = HashSet::new();
    for (wire, _) in dynamic.values() {
        let Some(servers) = aliases.get(wire.provider_identifier.as_str()) else {
            continue;
        };
        for identifier in servers {
            let key = (*identifier, wire.tool_name.as_str());
            if !entries.contains_key(&key) {
                continue;
            }
            if servers.len() != 1 || wire.name.trim().is_empty() {
                conflicts.insert(key);
                continue;
            }
            if let Some(existing) = candidates.get(&key) {
                if *existing != wire {
                    conflicts.insert(key);
                }
            } else {
                candidates.insert(key, wire);
            }
        }
    }
    entries
        .into_iter()
        .filter_map(|(key @ (identifier, name), (server, tool))| {
            if conflicts.contains(&key) {
                return None;
            }
            let route = match candidates.get(&key) {
                Some(wire) => McpRoute {
                    name: wire.name.clone(),
                    provider_identifier: wire.provider_identifier.clone(),
                    tool_name: wire.tool_name.clone(),
                    description: wire.description.clone(),
                    requires_discovery: false,
                    discovered: Default::default(),
                },
                None => McpRoute {
                    name: format!("{identifier}-{name}"),
                    provider_identifier: mcp_provider(server).to_string(),
                    tool_name: name.to_string(),
                    description: tool.description.clone().unwrap_or_default(),
                    requires_discovery: true,
                    discovered: Default::default(),
                },
            };
            Some(((identifier.to_string(), name.to_string()), route))
        })
        .collect()
}

type McpCatalogEntries<'a> =
    BTreeMap<(&'a str, &'a str), (&'a pb::McpDescriptor, &'a pb::McpToolDescriptor)>;

fn mcp_provider(server: &pb::McpDescriptor) -> &str {
    if server.server_name.trim().is_empty() {
        &server.server_identifier
    } else {
        &server.server_name
    }
}

fn mcp_catalog_entries(context: &pb::RequestContext) -> McpCatalogEntries<'_> {
    let mut entries: McpCatalogEntries<'_> = BTreeMap::new();
    let mut conflicts = HashSet::new();
    for server in context
        .mcp_meta_tool_options
        .iter()
        .flat_map(|options| &options.mcp_descriptors)
        .filter(|server| !server.server_identifier.trim().is_empty())
    {
        for tool in &server.tools {
            let key = (server.server_identifier.as_str(), tool.tool_name.as_str());
            if tool.tool_name.trim().is_empty() || conflicts.contains(&key) {
                continue;
            }
            if let Some((existing_server, existing_tool)) = entries.get(&key) {
                if mcp_provider(existing_server) != mcp_provider(server) || *existing_tool != tool {
                    entries.remove(&key);
                    conflicts.insert(key);
                }
            } else {
                entries.insert(key, (server, tool));
            }
        }
    }
    entries
}

/// Identity of a direct MCP tool definition: wire name, provider identifier
/// and original tool name.
pub type McpToolIdentity = (String, String, String);

/// Actual direct identities covered by unique equivalent executable meta routes.
/// Callers must also require CallMcpTool and, for compact mode, GetMcpTools.
pub fn meta_covered_tools(
    context: &pb::RequestContext,
    mode: McpCatalogMode,
    dynamic: &BTreeMap<String, (pb::McpToolDefinition, ToolDefinition)>,
) -> HashSet<McpToolIdentity> {
    if mode == McpCatalogMode::None {
        return HashSet::new();
    }
    let routes = meta_mcp_routes(context, dynamic);
    let entries = mcp_catalog_entries(context);
    entries
        .into_iter()
        .filter_map(|((identifier, name), (server, tool))| {
            let route = routes.get(&(identifier.to_string(), name.to_string()))?;
            let (wire, definition) = dynamic.get(&normalize_tool_name(&route.name))?;
            if route.name != wire.name
                || route.provider_identifier != wire.provider_identifier
                || route.tool_name != wire.tool_name
            {
                return None;
            }
            let schema = mcp_input_schema(tool)?;
            let parameters = serde_json::from_str::<Value>(&schema).ok()?;
            let parameters = normalize_mcp_parameters(&tool.tool_name, parameters).ok()?;
            if parameters != definition.parameters {
                return None;
            }
            if matches!(mode, McpCatalogMode::Compact { .. })
                && !mcp_discovery_definition_fits(context, server, tool, parameters)
            {
                return None;
            }
            Some((
                wire.name.clone(),
                wire.provider_identifier.clone(),
                wire.tool_name.clone(),
            ))
        })
        .collect()
}

fn mcp_discovery_definition_fits(
    context: &pb::RequestContext,
    server: &pb::McpDescriptor,
    tool: &pb::McpToolDescriptor,
    parameters: Value,
) -> bool {
    let instructions = context
        .mcp_instructions
        .iter()
        .filter(|instruction| {
            instruction.server_identifier == server.server_identifier
                || (instruction.server_identifier.is_empty()
                    && instruction.server_name == mcp_provider(server))
        })
        .map(|instruction| instruction.instructions.as_str())
        .chain(server.server_use_instructions.as_deref())
        .filter(|instruction| !instruction.trim().is_empty())
        .collect::<Vec<_>>();
    let result = serde_json::json!({
        "tools": [{
            "server": server.server_identifier,
            "serverName": server.server_name,
            "serverStatus": "unknown",
            "toolName": tool.tool_name,
            "description": tool.description,
            "inputSchema": parameters,
        }],
        "serverInstructions": instructions,
    });
    // GetMcpTools is capped at 32 KiB by both result gating and replay;
    // reserve 8 KiB for discovery metadata, escaping, and result guidance.
    serde_json::to_string_pretty(&result).is_ok_and(|result| result.len() <= 24 * 1024)
}

fn is_skill_rule(rule: &pb::CursorRule) -> bool {
    Path::new(&rule.full_path)
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("SKILL.md"))
}

pub fn selected_context(user: &pb::UserMessage) -> Option<String> {
    let selected = user.selected_context.as_ref()?;
    let mut sections = selected.extra_context.clone();
    sections.extend(
        selected
            .files
            .iter()
            .map(|file| format!("<file path=\"{}\">\n{}\n</file>", file.path, file.content)),
    );
    sections.extend(
        selected
            .code_selections
            .iter()
            .map(|value| format!("<code path=\"{}\">\n{}\n</code>", value.path, value.content)),
    );
    sections.extend(selected.terminals.iter().map(|value| {
        format!(
            "<terminal title=\"{}\">\n{}\n</terminal>",
            value.title.as_deref().unwrap_or_default(),
            value.content
        )
    }));
    sections.extend(selected.terminal_selections.iter().map(|value| {
        format!(
            "<terminal_selection title=\"{}\">\n{}\n</terminal_selection>",
            value.title.as_deref().unwrap_or_default(),
            value.content
        )
    }));
    sections.extend(selected.cursor_rules.iter().filter_map(|value| {
        value.rule.as_ref().map(|rule| {
            format!(
                "<rule path=\"{}\">\n{}\n</rule>",
                rule.full_path, rule.content
            )
        })
    }));
    sections.extend(selected.cursor_commands.iter().map(|value| {
        format!(
            "<command name=\"{}\">\n{}\n</command>",
            value.name, value.content
        )
    }));
    sections.extend(selected.selected_skills.iter().map(|value| {
        format!(
            "<skill path=\"{}\">\n{}\n{}\n</skill>",
            value.full_path, value.description, value.content
        )
    }));
    sections.extend(selected.external_links.iter().map(|value| {
        format!(
            "External link: {}{}",
            value.url,
            value
                .pdf_content
                .as_deref()
                .map(|content| format!("\n{content}"))
                .unwrap_or_default()
        )
    }));
    Some(sections.join("\n\n"))
}

pub fn dynamic_mcp(
    request: &pb::AgentRunRequest,
    context: &pb::RequestContext,
) -> Result<BTreeMap<String, (pb::McpToolDefinition, ToolDefinition)>> {
    let direct = request
        .mcp_tools
        .iter()
        .flat_map(|tools| tools.mcp_tools.iter());
    let contextual = context.tools.iter();
    let mut output = BTreeMap::new();
    for wire in direct.chain(contextual) {
        if wire.name.is_empty() {
            return Err(Error::Protocol(
                "MCP tool definition is missing name".into(),
            ));
        }
        let parameters = match wire.input_schema_json.as_deref() {
            Some(json) if !json.trim().is_empty() => serde_json::from_str(json)?,
            _ => prost_value(wire.input_schema.as_ref().ok_or_else(|| {
                Error::Protocol(format!("MCP tool {} is missing input schema", wire.name))
            })?),
        };
        let parameters = normalize_mcp_parameters(&wire.name, parameters)?;
        let name = normalize_tool_name(&wire.name);
        let definition = ToolDefinition {
            name: name.clone(),
            description: wire.description.clone(),
            parameters,
        };
        if let Some((existing, _)) = output.get(&name) {
            if existing == wire {
                continue;
            }
            return Err(Error::Protocol(format!(
                "duplicate MCP tool name after normalization: {name}"
            )));
        }
        output.insert(name, (wire.clone(), definition));
    }
    Ok(output)
}

fn normalize_mcp_parameters(tool_name: &str, mut parameters: Value) -> Result<Value> {
    let schema = parameters
        .as_object_mut()
        .ok_or_else(|| invalid_mcp_parameters(tool_name))?;
    match schema.get("type") {
        Some(Value::String(schema_type)) if schema_type == "object" => return Ok(parameters),
        Some(_) => return Err(invalid_mcp_parameters(tool_name)),
        None => {}
    }
    let object_only_union = ["anyOf", "oneOf"].into_iter().any(|keyword| {
        schema
            .get(keyword)
            .and_then(Value::as_array)
            .is_some_and(|branches| {
                !branches.is_empty()
                    && branches.iter().all(|branch| {
                        branch
                            .as_object()
                            .and_then(|branch| branch.get("type"))
                            .and_then(Value::as_str)
                            == Some("object")
                    })
            })
    });
    if !object_only_union {
        return Err(invalid_mcp_parameters(tool_name));
    }
    // OpenAI-compatible function schemas (and the corresponding schema
    // validators used by other providers) require the root schema to declare
    // an object type. Cursor's app-control MCP sometimes sends an object-only
    // `anyOf`/`oneOf` schema without that root annotation. Preserve the union
    // while adding the annotation to the model-facing copy.
    schema.insert("type".into(), Value::String("object".into()));
    Ok(parameters)
}

fn invalid_mcp_parameters(tool_name: &str) -> Error {
    Error::Protocol(format!(
        "MCP tool {tool_name} input schema must describe an object"
    ))
}

fn prost_value(value: &prost_types::Value) -> Value {
    use prost_types::value::Kind;
    match value.kind.as_ref() {
        None | Some(Kind::NullValue(_)) => Value::Null,
        Some(Kind::NumberValue(value)) => serde_json::Number::from_f64(*value)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Some(Kind::StringValue(value)) => Value::String(value.clone()),
        Some(Kind::BoolValue(value)) => Value::Bool(*value),
        Some(Kind::StructValue(value)) => Value::Object(
            value
                .fields
                .iter()
                .map(|(key, value)| (key.clone(), prost_value(value)))
                .collect(),
        ),
        Some(Kind::ListValue(value)) => {
            Value::Array(value.values.iter().map(prost_value).collect())
        }
    }
}

fn xml(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(content: &str) -> pb::CursorRule {
        pb::CursorRule {
            content: content.into(),
            ..Default::default()
        }
    }

    #[test]
    fn merge_local_rules_appends_and_dedupes_by_content() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("a.md"), "shared rule").unwrap();
        std::fs::write(directory.path().join("b.md"), "local only rule").unwrap();
        std::fs::write(directory.path().join("c.md"), "   \n").unwrap();

        let mut context = pb::RequestContext {
            non_file_rules: vec![rule("  shared rule  ")],
            ..Default::default()
        };
        merge_local_rules(&mut context, directory.path());

        let contents = context
            .non_file_rules
            .iter()
            .map(|rule| rule.content.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            contents,
            ["  shared rule  ", "local only rule"],
            "IDE-sent duplicate is kept once and blank local rules are skipped"
        );
    }

    #[test]
    fn merge_local_rules_survives_a_missing_directory() {
        let directory = tempfile::tempdir().unwrap();
        let mut context = pb::RequestContext::default();
        merge_local_rules(&mut context, &directory.path().join("nested/rules"));
        assert!(context.non_file_rules.is_empty());
    }

    fn mcp_tool(name: &str) -> pb::McpToolDescriptor {
        pb::McpToolDescriptor {
            tool_name: name.into(),
            description: Some("Useful tool description for the test".into()),
            input_schema_json: Some(format!(
                "{{\"type\":\"object\",\"properties\":{{\"value\":{{\"type\":\"string\",\"description\":\"{}\"}}}}}}",
                "x".repeat(400)
            )),
            ..Default::default()
        }
    }

    fn catalog(tool_count: usize) -> pb::RequestContext {
        pb::RequestContext {
            mcp_meta_tool_options: Some(pb::McpMetaToolOptions {
                enabled: true,
                mcp_descriptors: vec![pb::McpDescriptor {
                    server_name: "test-server".into(),
                    server_identifier: "test-server".into(),
                    tools: (0..tool_count)
                        .map(|index| mcp_tool(&format!("tool_{index}")))
                        .collect(),
                    ..Default::default()
                }],
            }),
            ..Default::default()
        }
    }

    fn compact_mode(budget: u64) -> McpCatalogMode {
        McpCatalogMode::Compact { budget }
    }

    fn direct_tool(name: &str, provider: &str, tool: &str) -> pb::McpToolDefinition {
        pb::McpToolDefinition {
            name: name.into(),
            provider_identifier: provider.into(),
            tool_name: tool.into(),
            description: mcp_tool(tool).description.unwrap(),
            input_schema_json: mcp_tool(tool).input_schema_json,
            ..Default::default()
        }
    }

    fn direct_map(
        tools: Vec<pb::McpToolDefinition>,
    ) -> BTreeMap<String, (pb::McpToolDefinition, ToolDefinition)> {
        dynamic_mcp(
            &pb::AgentRunRequest::default(),
            &pb::RequestContext {
                tools,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn compact_mode_omits_descriptions_paths_and_schemas_even_for_one_tool() {
        let context = catalog(1);
        let compact = compile_mcp_section(&context, compact_mode(4_000));
        assert!(compact.contains("tool_0"));
        assert!(compact.contains("GetMcpTools"));
        assert!(!compact.contains("<input_schema>"));
        assert!(!compact.contains("<definition_path>"));
        assert!(!compact.contains("Useful tool description"));
        assert!(compile_mcp_section(&context, McpCatalogMode::Full).contains("<input_schema>"));
    }

    #[test]
    fn index_budget_uses_final_window_and_unknown_default() {
        for (window, expected) in [
            (0, 4_000),
            (1, 0),
            (19, 0),
            (20, 1),
            (79_999, 3_999),
            (80_000, 4_000),
            (160_000, 8_000),
            (244_800, 8_000),
            (u64::MAX, 8_000),
        ] {
            assert_eq!(mcp_catalog_budget(window), expected);
        }
    }

    #[test]
    fn index_is_bounded_for_all_requested_scales_and_budgets() {
        for count in [0, 1, 313, 367, 1_000, 2_000] {
            let context = catalog(count);
            for budget in [0, 1, 100, 500, 4_000, 8_000] {
                let output = compile_mcp_section(&context, compact_mode(budget));
                assert!(crate::model::estimate_text_tokens(&output) <= budget);
                assert!(output.len() as u64 <= 3 * budget);
                if count == 0 {
                    assert!(output.is_empty());
                }
                if output.contains("<tool name=") {
                    assert!(output.contains(&format!("name=\"tool_{}\"", count - 1)));
                    assert_eq!(output.matches("<tool name=").count(), count);
                }
                if !output.is_empty() {
                    assert!(output.ends_with("</mcp_meta_tools>"));
                }
            }
        }
    }

    #[test]
    fn index_falls_back_to_services_then_guidance_then_empty_without_cutting_entries() {
        let mut context = catalog(2_000);
        let services = compile_mcp_section(&context, compact_mode(4_000));
        assert!(services.contains("<server identifier=\"test-server\">"));
        assert!(!services.contains("<tool name="));
        assert!(services.contains("GetMcpTools"));

        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .server_identifier = "长".repeat(10_000);
        let guidance = compile_mcp_section(&context, compact_mode(4_000));
        assert!(guidance.contains("GetMcpTools"));
        assert!(!guidance.contains("<server"));
        assert!(compile_mcp_section(&context, compact_mode(1)).is_empty());
        assert_eq!(
            meta_mcp_routes(&catalog(2_000), &BTreeMap::new()).len(),
            2_000
        );
    }

    #[test]
    fn exact_index_limits_include_markup_guidance_and_utf8_bytes() {
        let mut context = catalog(1);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .tools[0]
            .tool_name = "中文<&\"".repeat(30);
        let entries = mcp_catalog_entries(&context);
        let full_index = compact_mcp_index(&entries, 8_000, 0).unwrap();
        let minimum = crate::model::estimate_text_tokens(&full_index)
            .max((full_index.len() as u64).div_ceil(3));
        assert_eq!(compact_mcp_index(&entries, minimum, 0).unwrap(), full_index);
        assert!(compact_mcp_index(&entries, minimum - 1, 0).is_none());
        assert!(full_index.contains("中文&lt;&amp;&quot;"));
    }

    #[test]
    fn index_is_stable_across_server_and_tool_order_and_ignores_enabled_flag() {
        let mut context = catalog(313);
        let mut other = context
            .mcp_meta_tool_options
            .as_ref()
            .unwrap()
            .mcp_descriptors[0]
            .clone();
        other.server_identifier = "aaa<&\"".into();
        other.server_name = "other".into();
        other.tools.truncate(3);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors
            .push(other);
        let expected = compile_mcp_section(&context, compact_mode(8_000));
        let options = context.mcp_meta_tool_options.as_mut().unwrap();
        options.enabled = false;
        options.mcp_descriptors.reverse();
        for server in &mut options.mcp_descriptors {
            server.tools.reverse();
        }
        assert_eq!(compile_mcp_section(&context, compact_mode(8_000)), expected);
        assert!(expected.contains("aaa&lt;&amp;&quot;"));
    }

    #[test]
    fn no_catalogue_or_routes_adds_no_discovery_text() {
        for context in [pb::RequestContext::default(), catalog(0)] {
            assert!(compile_context(&context, compact_mode(4_000)).is_empty());
        }
        assert!(compile_mcp_section(&catalog(1), McpCatalogMode::None).is_empty());
    }

    #[test]
    fn required_server_instructions_survive_index_degradation_and_none_mode() {
        let mut context = catalog(1);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .server_use_instructions = Some("Never modify production data.".into());
        context.mcp_instructions.push(pb::McpInstructions {
            server_identifier: "test-server".into(),
            server_name: "test-server".into(),
            instructions: "Require explicit approval before writes.".into(),
        });
        for mode in [compact_mode(0), McpCatalogMode::None] {
            let output = compile_context(&context, mode);
            assert!(output.contains("Never modify production data."));
            assert!(output.contains("Require explicit approval before writes."));
            assert!(!output.contains("GetMcpTools"));
            assert!(!output.contains("<mcp_meta_tools>"));
        }
    }

    #[test]
    fn direct_coverage_matches_original_tool_and_unique_provider_alias_not_wire_name() {
        let mut context = catalog(1);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .server_name = "friendly-provider".into();
        for (name, provider) in [
            ("arbitrary.wire", "friendly-provider"),
            ("identifier-alias", "test-server"),
            ("mcp__friendly__tool_0", "friendly-provider"),
            ("mcp-test-server-tool_0", "test-server"),
        ] {
            let dynamic = direct_map(vec![
                direct_tool(name, provider, "tool_0"),
                direct_tool("other-server", "other", "tool_0"),
                direct_tool("wrong-tool", "friendly-provider", "tool_1"),
            ]);
            let covered = meta_covered_tools(&context, compact_mode(4_000), &dynamic);
            assert_eq!(covered.len(), 1);
            assert!(covered.contains(&(name.into(), provider.into(), "tool_0".into())));
            let routes = meta_mcp_routes(&context, &dynamic);
            let route = &routes[&("test-server".into(), "tool_0".into())];
            assert_eq!(route.name, name);
            assert_eq!(route.provider_identifier, provider);
            assert_eq!(route.tool_name, "tool_0");
            assert_eq!(dynamic.len(), 3);
        }
    }

    #[test]
    fn multiple_wire_identities_for_one_route_keep_all_direct_tools() {
        let mut context = catalog(1);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .server_name = "friendly-provider".into();
        let mut tools = vec![
            direct_tool("first.wire", "friendly-provider", "tool_0"),
            direct_tool("second-wire", "test-server", "tool_0"),
            direct_tool("third_wire", "friendly-provider", "tool_0"),
        ];
        for _ in 0..2 {
            let dynamic = direct_map(tools.clone());
            assert!(meta_mcp_routes(&context, &dynamic).is_empty());
            for mode in [McpCatalogMode::Full, compact_mode(4_000)] {
                assert!(meta_covered_tools(&context, mode, &dynamic).is_empty());
            }
            assert_eq!(dynamic.len(), 3);
            tools.reverse();
        }
    }

    #[test]
    fn routes_without_direct_definitions_retain_descriptor_identity() {
        let mut context = catalog(2);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .server_name = "friendly-provider".into();
        let dynamic = direct_map(vec![direct_tool("actual.wire", "test-server", "tool_0")]);
        let routes = meta_mcp_routes(&context, &dynamic);
        assert_eq!(routes.len(), 2);
        let direct_route = &routes[&("test-server".into(), "tool_0".into())];
        assert_eq!(direct_route.name, "actual.wire");
        assert_eq!(direct_route.provider_identifier, "test-server");
        let descriptor_route = &routes[&("test-server".into(), "tool_1".into())];
        assert_eq!(descriptor_route.name, "test-server-tool_1");
        assert_eq!(descriptor_route.provider_identifier, "friendly-provider");
        assert_eq!(descriptor_route.tool_name, "tool_1");
        for mode in [McpCatalogMode::Full, compact_mode(4_000)] {
            let covered = meta_covered_tools(&context, mode, &dynamic);
            assert_eq!(covered.len(), 1);
            for (name, provider, tool) in covered {
                assert!(routes.values().any(|route| {
                    route.name == name
                        && route.provider_identifier == provider
                        && route.tool_name == tool
                }));
            }
        }
    }

    #[test]
    fn ambiguous_provider_aliases_do_not_remove_direct_tools() {
        let mut context = catalog(1);
        let options = context.mcp_meta_tool_options.as_mut().unwrap();
        let mut other = options.mcp_descriptors[0].clone();
        other.server_identifier = "other-id".into();
        options.mcp_descriptors.push(other);
        let dynamic = direct_map(vec![direct_tool("wire", "test-server", "tool_0")]);
        assert!(meta_covered_tools(&context, compact_mode(4_000), &dynamic).is_empty());
        assert!(meta_mcp_routes(&context, &dynamic).is_empty());
        assert_eq!(meta_mcp_routes(&context, &BTreeMap::new()).len(), 2);
    }

    #[test]
    fn same_tool_name_on_distinct_services_keeps_independent_coverage() {
        let mut context = catalog(1);
        let options = context.mcp_meta_tool_options.as_mut().unwrap();
        let mut other = options.mcp_descriptors[0].clone();
        other.server_identifier = "other-id".into();
        other.server_name = "other-provider".into();
        options.mcp_descriptors.push(other);
        let dynamic = direct_map(vec![
            direct_tool("first-wire", "test-server", "tool_0"),
            direct_tool("second-wire", "other-provider", "tool_0"),
        ]);
        let covered = meta_covered_tools(&context, compact_mode(4_000), &dynamic);
        assert_eq!(covered.len(), 2);
        assert_eq!(meta_mcp_routes(&context, &dynamic).len(), 2);
    }

    #[test]
    fn duplicate_routes_merge_but_conflicts_are_permanently_excluded() {
        let mut context = catalog(1);
        let original = context
            .mcp_meta_tool_options
            .as_ref()
            .unwrap()
            .mcp_descriptors[0]
            .clone();
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors
            .push(original.clone());
        assert_eq!(meta_mcp_routes(&context, &BTreeMap::new()).len(), 1);
        let mut conflict = original.clone();
        conflict.server_name = "different-provider".into();
        let options = context.mcp_meta_tool_options.as_mut().unwrap();
        options.mcp_descriptors.push(conflict);
        options.mcp_descriptors.push(original);
        assert!(meta_mcp_routes(&context, &BTreeMap::new()).is_empty());
        assert!(compile_mcp_section(&context, compact_mode(4_000)).is_empty());
        let dynamic = direct_map(vec![direct_tool("wire", "test-server", "tool_0")]);
        assert!(meta_covered_tools(&context, compact_mode(4_000), &dynamic).is_empty());
    }

    #[test]
    fn conflicting_schemas_for_one_route_do_not_silently_choose_one() {
        let mut context = catalog(1);
        let options = context.mcp_meta_tool_options.as_mut().unwrap();
        let mut duplicate = options.mcp_descriptors[0].clone();
        duplicate.tools[0].input_schema_json = Some(r#"{"type":"object"}"#.into());
        options.mcp_descriptors.push(duplicate);
        assert!(meta_mcp_routes(&context, &BTreeMap::new()).is_empty());
    }

    #[test]
    fn absent_invalid_different_or_oversized_discovered_schema_keeps_direct_tool() {
        let dynamic = direct_map(vec![direct_tool("wire", "test-server", "tool_0")]);
        for schema in [
            None,
            Some("invalid".to_string()),
            Some(r#"{"type":"string"}"#.into()),
            Some(r#"{"type":"object","properties":{}}"#.into()),
        ] {
            let mut context = catalog(1);
            context
                .mcp_meta_tool_options
                .as_mut()
                .unwrap()
                .mcp_descriptors[0]
                .tools[0]
                .input_schema_json = schema;
            for mode in [McpCatalogMode::Full, compact_mode(4_000)] {
                assert!(meta_covered_tools(&context, mode, &dynamic).is_empty());
            }
        }
        let mut context = catalog(1);
        let schema = serde_json::json!({
            "type": "object", "description": "x".repeat(32 * 1024),
        })
        .to_string();
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .tools[0]
            .input_schema_json = Some(schema.clone());
        let mut wire = direct_tool("wire", "test-server", "tool_0");
        wire.input_schema_json = Some(schema);
        let dynamic = direct_map(vec![wire]);
        assert!(meta_covered_tools(&context, compact_mode(4_000), &dynamic).is_empty());
        assert_eq!(
            meta_covered_tools(&context, McpCatalogMode::Full, &dynamic).len(),
            1
        );
        assert!(meta_covered_tools(&catalog(1), McpCatalogMode::None, &dynamic).is_empty());
    }

    #[test]
    fn discovery_size_reserve_includes_description_instructions_and_json_escaping() {
        let mut context = catalog(1);
        let dynamic = direct_map(vec![direct_tool("wire", "test-server", "tool_0")]);
        assert_eq!(
            meta_covered_tools(&context, compact_mode(4_000), &dynamic).len(),
            1
        );
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .tools[0]
            .description = Some("\"\\\n".repeat(10_000));
        assert!(meta_covered_tools(&context, compact_mode(4_000), &dynamic).is_empty());
        context = catalog(1);
        context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors[0]
            .server_use_instructions = Some("constraint".repeat(4_000));
        assert!(meta_covered_tools(&context, compact_mode(4_000), &dynamic).is_empty());
    }

    #[test]
    fn discovery_result_size_boundary_preserves_eight_kibibytes_of_headroom() {
        let mut context = catalog(1);
        let mut server = context
            .mcp_meta_tool_options
            .as_mut()
            .unwrap()
            .mcp_descriptors
            .pop()
            .unwrap();
        let mut tool = server.tools.pop().unwrap();
        let parameters =
            serde_json::from_str::<Value>(tool.input_schema_json.as_deref().unwrap()).unwrap();
        tool.description = Some(String::new());
        let base = serde_json::to_string_pretty(&serde_json::json!({
            "tools": [{
                "server": server.server_identifier,
                "serverName": server.server_name,
                "serverStatus": "unknown",
                "toolName": tool.tool_name,
                "description": tool.description,
                "inputSchema": parameters,
            }],
            "serverInstructions": [],
        }))
        .unwrap()
        .len();
        for size in [24 * 1024 - 1, 24 * 1024, 24 * 1024 + 1] {
            tool.description = Some("x".repeat(size - base));
            assert_eq!(
                mcp_discovery_definition_fits(&context, &server, &tool, parameters.clone()),
                size <= 24 * 1024,
            );
        }
    }

    #[test]
    fn unrelated_server_instructions_do_not_disable_safe_coverage() {
        let mut context = catalog(1);
        context.mcp_instructions.push(pb::McpInstructions {
            server_identifier: "unrelated".into(),
            server_name: "unrelated".into(),
            instructions: "constraint".repeat(4_000),
        });
        let dynamic = direct_map(vec![direct_tool("wire", "test-server", "tool_0")]);
        assert_eq!(
            meta_covered_tools(&context, compact_mode(4_000), &dynamic).len(),
            1
        );
    }

    #[test]
    fn duplicate_definitions_from_both_sources_merge_only_when_completely_equal() {
        let wire = direct_tool("wire", "test-server", "tool_0");
        let mut context = pb::RequestContext {
            tools: vec![wire.clone()],
            ..Default::default()
        };
        let mut request = pb::AgentRunRequest {
            mcp_tools: Some(Default::default()),
            ..Default::default()
        };
        request.mcp_tools.as_mut().unwrap().mcp_tools.push(wire);
        assert_eq!(dynamic_mcp(&request, &context).unwrap().len(), 1);
        context.tools[0].description.push_str("different");
        assert!(dynamic_mcp(&request, &context).is_err());
    }

    #[test]
    fn normalized_wire_name_collision_is_an_error_not_an_alias() {
        let context = pb::RequestContext {
            tools: vec![
                direct_tool("wire.name", "test-server", "tool_0"),
                direct_tool("wire_name", "test-server", "tool_0"),
            ],
            ..Default::default()
        };
        let error = dynamic_mcp(&pb::AgentRunRequest::default(), &context).unwrap_err();
        assert!(error
            .to_string()
            .contains("duplicate MCP tool name after normalization"));
    }
}
