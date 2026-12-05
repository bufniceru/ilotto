# iLotto agent setup

## Startup files

- [AGENTS.md](../AGENTS.md) at the Git root is the shared source for standing instructions. Open the iLotto root as the project directory so a fresh Codex session starts with that guidance.
- [CLAUDE.md](../CLAUDE.md) imports the shared file using `@AGENTS.md`. Claude Code can load the same context at session start.
- [The guide index](AI_RULES.md) points to the detailed `.ai` documents. Apply the standing instructions on each task and open the topic guides when the work calls for them.

The saved Markdown provides project context across launches. Open a fresh session after changing the startup file to verify the updated instructions. Edit project facts in the [project context](AI_PROJECT_CONTEXT.md) and record durable decisions in the [decision log](AI_DECISION_LOG.md).

## Verify discovery

From the iLotto root, this command checks whether the installed Codex CLI includes the startup heading in its prompt input.

```powershell
codex debug prompt-input "Startup verification" |
    Select-String -SimpleMatch "# iLotto project instructions" -Quiet
```

Expect `True`. In Claude Code, start a fresh iLotto session and use `/context all` to inspect its loaded instruction files.

See [Codex project instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md) and [Claude Code shared instructions](https://code.claude.com/docs/en/memory#share-one-file-with-other-coding-tools) for discovery details.
