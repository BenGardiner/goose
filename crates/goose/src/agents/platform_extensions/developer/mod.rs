mod edit;
pub mod image;
pub mod shell;
mod shell_output_streaming;
mod shell_process;
pub mod tree;

use crate::agents::platform_extensions::PlatformExtension;
use crate::agents::ToolCallContext;
use anyhow::Result;
use async_trait::async_trait;
use edit::{EditTools, FileEditParams, FileWriteParams};
use image::{ImageReadParams, ImageTool};
use indoc::indoc;
use oi_kit_agent::mcp::client::Error;
use rmcp::model::{
    Annotations, CallToolResult, ContentBlock, Implementation, InitializeResult, JsonObject,
    ServerCapabilities, TextContent, Tool, ToolAnnotations,
};
use schemars::{schema_for, JsonSchema};
use serde_json::Value;
use shell::{
    active_shell_dialect, shell_display_name, ShellDialect, ShellOutput, ShellParams, ShellTool,
};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tree::{TreeParams, TreeTool};

pub static EXTENSION_NAME: &str = "developer";

fn visible_text(text: impl Into<String>) -> ContentBlock {
    ContentBlock::Text(
        TextContent::new(text).with_annotations(Annotations::default().with_priority(0.0)),
    )
}

pub struct DeveloperClient {
    info: InitializeResult,
    shell_tool: Arc<ShellTool>,
    edit_tools: Arc<EditTools>,
    tree_tool: Arc<TreeTool>,
    image_tool: Arc<ImageTool>,
}

fn developer_instructions() -> String {
    developer_instructions_for(active_shell_dialect(), which::which("rg").is_ok())
}

fn developer_instructions_for(dialect: ShellDialect, has_rg: bool) -> String {
    match dialect {
        ShellDialect::PowerShell => {
            let search_hint = if has_rg {
                "prefer rg (which respects .gitignore) or Select-String (via shell)"
            } else {
                "prefer Select-String (via shell)"
            };
            format!(
                indoc! {"
                    Use the developer extension to build software and operate a terminal.

                    Make sure to use the tools *efficiently* - reading all the content you need in as few
                    iterations as possible and then making the requested edits or running commands. You are
                    responsible for managing your context window, and to minimize unnecessary turns which
                    cost the user money.

                    For editing software, prefer the flow of using tree to understand the codebase structure
                    and file sizes. When you need to search, {search_hint}.
                    Then use Get-Content (with Select-Object -Skip/-First for line ranges) to gather the
                    context you need, always reading before editing. Use write and edit to efficiently make
                    changes. Test and verify as appropriate.
                "},
                search_hint = search_hint,
            )
        }
        ShellDialect::Cmd => {
            let search_hint = if has_rg {
                "prefer rg (which respects .gitignore) or findstr (via shell)"
            } else {
                "prefer findstr (via shell)"
            };
            format!(
                indoc! {"
                    Use the developer extension to build software and operate a terminal.

                    Make sure to use the tools *efficiently* - reading all the content you need in as few
                    iterations as possible and then making the requested edits or running commands. You are
                    responsible for managing your context window, and to minimize unnecessary turns which
                    cost the user money.

                    For editing software, prefer the flow of using tree to understand the codebase structure
                    and file sizes. When you need to search, {search_hint}.
                    Then use type to gather the context you need, always reading before editing.
                    Use write and edit to efficiently make changes. Test and verify as appropriate.
                "},
                search_hint = search_hint,
            )
        }
        ShellDialect::Posix => indoc! {"
            Use the developer extension to build software and operate a terminal.

            Make sure to use the tools *efficiently* - reading all the content you need in as few
            iterations as possible and then making the requested edits or running commands. You are
            responsible for managing your context window, and to minimize unnecessary turns which
            cost the user money.

            For editing software, prefer the flow of using tree to understand the codebase structure
            and file sizes. When you need to search, prefer rg which correctly respects gitignored
            content. Then use cat or sed to gather the context you need, always reading before editing.
            Use write and edit to efficiently make changes. Test and verify as appropriate.

            When running Python scripts or commands, always use `python3` instead of `python`.
        "}
        .to_string(),
    }
}

fn shell_tool_description(shell: &str, dialect: ShellDialect) -> String {
    let dialect_note = match dialect {
        ShellDialect::Cmd => {
            " Commands must be on a single line — cmd.exe silently truncates at the \
             first newline. Use `&` to chain (e.g. `echo a & echo b`) or set \
             GOOSE_SHELL=powershell for multi-line support."
        }
        ShellDialect::PowerShell | ShellDialect::Posix => "",
    };
    format!(
        "Execute a shell command in the current dir. Commands run under `{shell}` \
         (set GOOSE_SHELL to override) - write command strings in that shell's \
         syntax.{dialect_note} Returns an object with stdout and stderr as separate \
         fields. The output of each stream is limited to up to 2000 lines, and \
         longer outputs will be saved to a temporary file.",
    )
}

impl DeveloperClient {
    pub fn new() -> Result<Self> {
        let info = InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(EXTENSION_NAME, "1.0.0").with_title("Developer"))
            .with_instructions(developer_instructions());

        Ok(Self {
            info,
            shell_tool: Arc::new(ShellTool::new()?),
            edit_tools: Arc::new(EditTools::new()),
            tree_tool: Arc::new(TreeTool::new()),
            image_tool: Arc::new(ImageTool::new()),
        })
    }

    fn schema<T: JsonSchema>() -> JsonObject {
        serde_json::to_value(schema_for!(T))
            .expect("schema serialization should succeed")
            .as_object()
            .expect("schema should serialize to an object")
            .clone()
    }

    fn parse_args<T: serde::de::DeserializeOwned>(
        arguments: Option<JsonObject>,
    ) -> Result<T, String> {
        let value = arguments
            .map(Value::Object)
            .ok_or_else(|| "Missing arguments".to_string())?;
        serde_json::from_value(value).map_err(|e| format!("Failed to parse arguments: {e}"))
    }

    pub(crate) fn get_tools() -> Vec<Tool> {
        vec![
            Tool::new(
                "write".to_string(),
                "Create a new file or overwrite an existing file. Creates parent directories if needed.".to_string(),
                Self::schema::<FileWriteParams>(),
            )
            .annotate(ToolAnnotations::from_raw(
                Some("Write".to_string()),
                Some(false),
                Some(true),
                Some(false),
                Some(false),
            )),
            Tool::new(
                "edit".to_string(),
                "Edit a file by finding and replacing text. The before text must match exactly and uniquely. Use empty after text to delete.".to_string(),
                Self::schema::<FileEditParams>(),
            )
            .annotate(ToolAnnotations::from_raw(
                Some("Edit".to_string()),
                Some(false),
                Some(true),
                Some(false),
                Some(false),
            )),
            {
                let shell = shell_display_name();
                let dialect = ShellDialect::from_shell_name(&shell);
                let description = shell_tool_description(&shell, dialect);
                Tool::new("shell".to_string(), description, Self::schema::<ShellParams>())
            }
            .with_output_schema::<ShellOutput>()
            .annotate(ToolAnnotations::from_raw(
                Some("Shell".to_string()),
                Some(false),
                Some(true),
                Some(false),
                Some(true),
            )),
            Tool::new(
                "tree".to_string(),
                "List a directory tree with line counts. Traversal respects .gitignore rules. \
                 Cloud-storage placeholders that are not downloaded to this machine are listed \
                 by size instead of being read."
                    .to_string(),
                Self::schema::<TreeParams>(),
            )
            .annotate(ToolAnnotations::from_raw(
                Some("Tree".to_string()),
                Some(true),
                Some(false),
                Some(true),
                Some(false),
            )),
            Tool::new(
                "read_image".to_string(),
                "Read IMAGE FILES ONLY (png, jpeg, gif, and webp) from a local file path or http(s) URL and return image content for inspection. To read text files, use the shell tool (for example, cat or type).".to_string(),
                Self::schema::<ImageReadParams>(),
            )
            .annotate(ToolAnnotations::from_raw(
                Some("Read Image".to_string()),
                Some(false),
                Some(false),
                Some(true),
                Some(true),
            )),
        ]
    }
}

#[async_trait]
impl PlatformExtension for DeveloperClient {
    async fn list_tools(&self, _session_id: &str) -> Result<Vec<Tool>, Error> {
        Ok(Self::get_tools())
    }

    async fn call_tool(
        &self,
        ctx: &ToolCallContext,
        name: &str,
        arguments: Option<JsonObject>,
        cancel_token: CancellationToken,
    ) -> Result<CallToolResult, Error> {
        let working_dir = ctx.working_dir.as_deref();
        match name {
            "shell" => match Self::parse_args::<ShellParams>(arguments) {
                Ok(params) => Ok(self
                    .shell_tool
                    .shell_with_cwd_and_emitter(
                        params,
                        working_dir,
                        Some(&ctx.session_id),
                        ctx.notification_emitter().cloned(),
                        cancel_token,
                    )
                    .await),
                Err(error) => Ok(ShellTool::error_result(&format!("Error: {error}"), None)),
            },
            "write" => match Self::parse_args::<FileWriteParams>(arguments) {
                Ok(params) => Ok(self.edit_tools.file_write_with_cwd(params, working_dir)),
                Err(error) => Ok(CallToolResult::error(vec![visible_text(format!(
                    "Error: {error}"
                ))])),
            },
            "edit" => match Self::parse_args::<FileEditParams>(arguments) {
                Ok(params) => Ok(self.edit_tools.file_edit_with_cwd(params, working_dir)),
                Err(error) => Ok(CallToolResult::error(vec![visible_text(format!(
                    "Error: {error}"
                ))])),
            },
            "tree" => match Self::parse_args::<TreeParams>(arguments) {
                Ok(params) => Ok(self.tree_tool.tree_with_cwd(params, working_dir)),
                Err(error) => Ok(CallToolResult::error(vec![visible_text(format!(
                    "Error: {error}"
                ))])),
            },
            "read_image" => match Self::parse_args::<ImageReadParams>(arguments) {
                Ok(params) => Ok(self
                    .image_tool
                    .image_read_with_cwd(params, working_dir)
                    .await),
                Err(error) => Ok(CallToolResult::error(vec![visible_text(format!(
                    "Error: {error}"
                ))])),
            },
            _ => Ok(CallToolResult::error(vec![visible_text(format!(
                "Error: Unknown tool: {name}"
            ))])),
        }
    }

    fn get_info(&self) -> Option<&InitializeResult> {
        Some(&self.info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::ContentBlock;
    use rmcp::object;
    use std::fs;

    #[test]
    fn developer_tools_are_flat() {
        let names: Vec<String> = DeveloperClient::get_tools()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();

        assert_eq!(names, vec!["write", "edit", "shell", "tree", "read_image"]);
    }

    #[test]
    fn read_image_annotations_reflect_network_access() {
        let read_image = DeveloperClient::get_tools()
            .into_iter()
            .find(|tool| tool.name == "read_image")
            .unwrap();
        let annotations = read_image.annotations.unwrap();

        assert_eq!(annotations.read_only_hint, Some(false));
        assert_eq!(annotations.open_world_hint, Some(true));
    }

    #[test]
    fn read_image_description_identifies_its_image_only_purpose() {
        let read_image = DeveloperClient::get_tools()
            .into_iter()
            .find(|tool| tool.name == "read_image")
            .unwrap();

        assert_eq!(
            read_image.description.as_deref(),
            Some("Read IMAGE FILES ONLY (png, jpeg, gif, and webp) from a local file path or http(s) URL and return image content for inspection. To read text files, use the shell tool (for example, cat or type).")
        );
    }

    #[allow(dead_code)]
    fn first_text(result: &CallToolResult) -> &str {
        match &result.content[0] {
            ContentBlock::Text(text) => &text.text,
            _ => panic!("expected text content"),
        }
    }

    #[tokio::test]
    async fn developer_client_uses_working_dir_for_file_tools() {
        let temp = tempfile::tempdir().unwrap();
        let client = DeveloperClient::new().unwrap();
        let cwd = temp.path().join("workspace");
        fs::create_dir_all(&cwd).unwrap();

        let ctx = ToolCallContext::new("session".to_owned(), Some(cwd.clone()), None);
        let write = client
            .call_tool(
                &ctx,
                "write",
                Some(object!({
                    "path": "notes.txt",
                    "content": "first line"
                })),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(write.is_error, Some(false));
        assert_eq!(
            fs::read_to_string(cwd.join("notes.txt")).unwrap(),
            "first line"
        );

        let edit = client
            .call_tool(
                &ctx,
                "edit",
                Some(object!({
                    "path": "notes.txt",
                    "before": "first",
                    "after": "updated"
                })),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(edit.is_error, Some(false));
        assert_eq!(
            fs::read_to_string(cwd.join("notes.txt")).unwrap(),
            "updated line"
        );
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn developer_client_passes_session_id_to_shell_tool() {
        let client = DeveloperClient::new().unwrap();
        let ctx = ToolCallContext::new("session-789".to_owned(), None, None);

        let result = client
            .call_tool(
                &ctx,
                "shell",
                Some(object!({
                    "command": "printenv AGENT_SESSION_ID"
                })),
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.is_error, Some(false));
        assert_eq!(first_text(&result), "session-789");
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn developer_client_sets_agent_environment_for_shell_tool() {
        let client = DeveloperClient::new().unwrap();
        let ctx = ToolCallContext::new("session".to_owned(), None, None);

        let result = client
            .call_tool(
                &ctx,
                "shell",
                Some(object!({
                    "command": "printf '%s %s' \"$AGENT\" \"$GOOSE_TERMINAL\""
                })),
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(result.is_error, Some(false));
        assert_eq!(first_text(&result), "goose 1");
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn developer_client_uses_working_dir_for_shell_tool() {
        let temp = tempfile::tempdir().unwrap();
        let client = DeveloperClient::new().unwrap();
        let cwd = temp.path().join("workspace");
        fs::create_dir_all(&cwd).unwrap();

        let ctx = ToolCallContext::new("session".to_owned(), Some(cwd.clone()), None);
        let result = client
            .call_tool(
                &ctx,
                "shell",
                Some(object!({
                    "command": "pwd"
                })),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(result.is_error, Some(false));
        let observed = std::fs::canonicalize(first_text(&result)).unwrap();
        let expected = std::fs::canonicalize(&cwd).unwrap();
        assert_eq!(observed, expected);
    }

    #[test]
    fn developer_instructions_tailor_search_and_read_commands_per_dialect() {
        for dialect in ShellDialect::ALL {
            for has_rg in [true, false] {
                let text = developer_instructions_for(dialect, has_rg);
                match dialect {
                    ShellDialect::PowerShell => {
                        assert!(text.contains("Get-Content"));
                        assert!(text.contains("Select-String"));
                        assert!(!text.contains("findstr"));
                        assert_eq!(text.contains("prefer rg"), has_rg);
                    }
                    ShellDialect::Cmd => {
                        assert!(text.contains("findstr"));
                        assert!(text.contains("use type"));
                        assert!(!text.contains("Get-Content"));
                        assert_eq!(text.contains("prefer rg"), has_rg);
                    }
                    ShellDialect::Posix => {
                        assert!(text.contains("cat or sed"));
                        assert!(text.contains("python3"));
                        assert!(!text.contains("Get-Content"));
                        assert!(!text.contains("findstr"));
                    }
                }
            }
        }
    }

    #[test]
    fn shell_tool_description_emits_cmd_newline_note_only_for_cmd() {
        for dialect in ShellDialect::ALL {
            let shell = match dialect {
                ShellDialect::PowerShell => "pwsh",
                ShellDialect::Cmd => "cmd",
                ShellDialect::Posix => "bash",
            };
            let desc = shell_tool_description(shell, dialect);
            assert!(desc.contains(&format!("`{shell}`")));
            assert_eq!(
                desc.contains("cmd.exe silently truncates"),
                dialect == ShellDialect::Cmd
            );
        }
    }
}
