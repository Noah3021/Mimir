# Mimir — 个人 CLI 智能体（LangChain + LangGraph）

一个运行在终端中的个人 AI 助手：支持多模型切换（OpenAI / Claude / DeepSeek / Gemini / 任意 OpenAI 兼容接口）、本地文件读写、Shell 命令、网页抓取、联网搜索和基础工具（时间/计算器），会话通过 SQLite 持久化，可随时恢复；长对话按 token 自动压缩，并能读取项目说明文件 `MIMIR.md` 和 git 状态作为上下文。

## 安装

**Windows**：一行命令，不需要先装 Python，装好的 `mimir.exe` 直接可用：

```powershell
irm https://raw.githubusercontent.com/Noah3021/Mimir/main/install.ps1 | iex
```

脚本会把 `mimir.exe` 下载到 `%LOCALAPPDATA%\Mimir\bin` 并加入当前用户的 PATH，装完当前终端窗口就能直接用 `mimir` 命令；新开的窗口也会生效。安装指定版本：`irm .../install.ps1 | iex -Version v0.3.0`（或者先把脚本下载到本地，`.\install.ps1 -Version v0.3.0`）。

> 这种方式目前只覆盖 Windows；升级机制（替代下面的 `pipx upgrade`）还在设计中，当前重新运行一次上面的命令即可覆盖安装到最新版。

**其他平台 / 需要 Python 环境时**：需要 Python 3.11 及以上。推荐用 [pipx](https://pipx.pypa.io/) 或 [uv](https://docs.astral.sh/uv/) 安装，它们会为 Mimir 单独建一个环境，装好后 `mimir` 命令全局可用：

```bash
pipx install git+https://github.com/Noah3021/Mimir
# 或：uv tool install git+https://github.com/Noah3021/Mimir
```

安装指定版本：在地址后加标签，例如 `pipx install git+https://github.com/Noah3021/Mimir@v0.2.0`，可用的版本见 [Releases](https://github.com/Noah3021/Mimir/releases)。也可以从 Releases 页面下载 `.whl` 文件，再用 `pipx install <文件名>.whl` 安装。升级：`pipx upgrade mimir-agent`。

## 第一次使用

直接运行 `mimir`。首次启动会先显示品牌、版本和工作目录，再在同一个终端界面中完成配置；底部输入区始终可见：

```
$ mimir
Mimir v1.5.0
当前工作目录

● 欢迎使用 Mimir
  连接模型服务后，即可开始对话。

● 请输入提供商名称
  自定义名称，例如 阿里云百炼、OpenAI官方、中转站A

────────────────────────────────────────
› 输入提供商名称…
────────────────────────────────────────
连接服务 1/3 · Enter 继续
Esc 返回 · Ctrl+C 取消
```

- 在底部输入区依次填写提供商名称（自取）、Base URL、API Key，再用 `↑↓` 和 `Enter` 选择接口协议（OpenAI 兼容 / OpenAI Responses / Anthropic 兼容）。Key 使用掩码，不进入输入历史或对话记录。
- 协议选好后会自动获取模型列表（`GET /models`）：`↑↓` 滚动、空格勾选一个或多个模型，展开后用 `←→` 调整推理强度；OpenAI 兼容协议下，模型名命中 DeepSeek/Qwen/Kimi/GLM 等关键词时还能开关思考内容（reasoning_content）回传。在“测试模型”行按 `Enter` 可测试或重测连接，`Tab` 完成选择。获取失败时可重试、修改连接信息或手动输入模型名（逗号分隔）。等待网络请求时仍可返回或取消。
- 同一提供商下的模型在 `config.yaml` 中统一归属到顶层 `providers` 并共用一份 Base URL 与 API Key 环境变量（同时向下兼容旧版扁平 `models` 配置）。
- 从本次选择中确定默认模型，再确认“保存并开始对话”，即可直接发送第一条消息。`Esc` 返回上一步并保留本轮输入，第一步按 `Esc` 退出；`Ctrl+C` 取消整个向导，最终确认前不写入配置。
- 后续想再添加提供商或模型，直接在对话中输入 `/provider add` 即可热重载生效，无需退出终端（也可在命令行运行 `mimir init`）。在对话中输入 `/model` 用 `↑↓` 按提供商分组选择模型、`←→` 调整推理强度、`Enter` 切换。
- 遇到问题运行 `mimir doctor`，它会检查配置文件、模型连接、HTTPS 证书、联网搜索，以及 git 等可选工具。

`-p` 单次提问和管道调用缺少配置时会提示先运行 `mimir init`；`--version`、`doctor`、`init --import` 可直接执行。

配置和数据都保存在 `~/.mimir/`（Windows 为 `C:\Users\<用户名>\.mimir\`），可以用环境变量 `MIMIR_HOME` 改到别的目录：

```
~/.mimir/
├── config.yaml   # 你的模型和个人设置（mimir init 生成，可手动修改）
├── .env          # API Key
└── data/         # 会话数据库、对话记录、日志、输入历史
```

## 命令

| 命令 | 说明 |
| --- | --- |
| `mimir` | 开始对话 |
| `mimir init` | 添加模型 |
| `mimir init --import <目录>` | 从旧版本的源码目录导入配置、API Key 和会话数据（原目录不改动） |
| `mimir doctor` | 检查环境、模型和搜索（`--offline` 不测试模型和搜索连接） |

常用启动参数：

| 参数 | 说明 |
| --- | --- |
| `-m <名称>` | 指定模型（配置中 models 的键名） |
| `-t high` | 本次运行的推理强度（off / low / medium / high / xhigh） |
| `-w <目录>` | 文件/命令工具的工作目录（默认当前目录） |
| `--continue` | 继续最近一次会话 |
| `-r <ID>` | 恢复指定会话 |
| `-p "问题"` | 单次提问后退出 |
| `--yolo` | 跳过常规审批；沙箱外执行仍需单次确认 |
| `-c <文件>` | 使用其他配置文件 |

## 对话中的命令

| 命令 | 说明 |
| --- | --- |
| `/help` | 帮助 |
| `/new` | 新会话 |
| `/sessions` | 历史会话列表 |
| `/resume <序号或ID>` | 恢复会话 |
| `/delete <序号或ID>` | 删除会话 |
| `/undo` | 撤销当前会话最近一轮的文件改动（保留对话；有外部改动冲突时提示确认） |
| `/rewind [轮次序号]` | 按轮次回退对话与/或工作区文件（支持交互选择“双回退 / 仅文件 / 仅对话”） |
| `/history [条数]` | 当前会话记录（如 `/history 20` 只看最近 20 条，省略则显示全部） |
| `/provider [add\|delete 名称]` | 查看、添加或删除模型提供商（添加/删除后热重载生效） |
| `/model` | 按提供商分组选择模型并调整推理强度（`↑↓` 选模型、`←→` 调推理、`Enter` 切换、`Delete` 立即删除选中模型） |
| `/think [级别]` | 查看/设置推理强度（按模型分别记忆） |
| `/usage` | Token 用量与缓存命中率 |
| `/tools` | 可用工具 |
| `/todos` | 查看当前会话的任务清单 |
| `/agents [ID\|前缀\|序号] [all]` | 查看可用角色、当前会话的子任务记录，或指定子任务的对话摘要与 JSONL 路径（回答期间即时生效） |
| `/skills` | 查看已加载的技能（Skills）、自定义斜杠命令以及覆盖/禁用/跳过项 |
| `/plan [on\|off\|<任务>]` | 进入/退出计划模式（只读），或直接以计划模式发起任务 |
| `/permissions [reload]` | 查看当前生效的权限规则与来源，或热重载三层 `settings.yaml` |
| `/sandbox [模式]` | 查看 Shell 沙箱状态，或切换当前会话的隔离模式 |
| `/tasks` | 查看后台任务、运行状态和启动目录 |
| `/tasks kill <ID>` | 结束指定后台任务及其子进程 |
| `/approve on\|off` | 开关危险操作确认 |
| `/config` | 当前配置 |
| `/clear` | 清屏 |
| `/exit` 或 `退出` | 退出 |

在 `/model` 选择器中按 `Delete` 会立即删除当前选中的模型；若删除当前运行模型，会切换到可用的替代模型。至少保留一个模型，因此最后一个模型不能删除。

输入时 `Esc+Enter` 换行，`Esc` 中断当前回答，`←`（行首）切换查看子智能体列表与独立对话（`→` 或 `Esc` 返回主对话），`Shift+Tab` 按“默认（需审批）→ 自动编辑 → 计划（只读）→ 免审批”四态循环切换模式（仅在空闲时可切换，同时保留 `/approve on|off` 向下兼容），连按两次 `Ctrl+C` 退出。

## 配置说明

默认设置随程序一起安装（`mimir/default_config.yaml`）。`~/.mimir/config.yaml` 只需要写和默认值不同的部分，启动时逐项覆盖默认设置，例如只改上下文窗口：

```yaml
agent:
  default_model: deepseek
  context:
    window: 64000
models:
  deepseek:
    provider: deepseek
    base_url: https://api.deepseek.com
    model: deepseek-chat
    api_key: ${MIMIR_DEEPSEEK_API_KEY}   # 引用 ~/.mimir/.env 中的变量
```

- `agent`：名称、默认模型、系统提示词（支持 `{date}` `{workspace}` 等占位符；每个会话只渲染一次，以便命中提示词缓存）、单轮最大步数（`recursion_limit`，默认 50，超限自动补齐悬空调用并支持输入“继续”无缝续跑）、瞬态错误自动重试次数（`stream_retries`，默认 5，覆盖网络中断、429 限流与 5xx/529 服务端异常并遵守 `Retry-After`）、重复失败工具死循环拦截阈值（`loop_detect_threshold`，默认 3，范围 0..20，0 为关闭）。
  - `agent.context`：上下文窗口管理，见下文“上下文管理”。
  - `agent.project`：项目说明文件和 git 状态，见下文“项目说明（MIMIR.md）”。
  - `agent.subagents`：子智能体配置，`max_steps` 默认 25，必须为 1..100 的正整数；`models` 默认 `{}`，保存角色名到模型 profile 名的映射。自定义角色格式见下文“子智能体”与“扩展”。
- `models`：任意多个模型，`provider` 可选 `openai`（含 Gemini 及其他 OpenAI 兼容接口）/ `deepseek` / `anthropic`；值可用 `${ENV}` / `${ENV:默认值}` 引用环境变量；`context_window` 可单独设置窗口大小；额外字段（如 `use_responses_api`、`extra_body`）原样传给对应的模型类。
- `tools`：工作目录、禁用工具、需确认的工具、输出长度上限、`read`（`read_file` 默认读取行数 `max_lines`、单行截断长度 `max_line_chars`）、`search.ripgrep`（`glob` / `grep` 使用的 ripgrep：`auto` 默认，优先用程序自带的 rg，找不到再用 PATH 里的；也可填路径或 PATH 命令名；`off` 只用内置实现，找不到时会打警告并自动退回内置实现）、`shell`（`executable` 默认 `auto`，Windows 优先 Git Bash、其次 PowerShell / cmd，`null` 同 `auto`，想用 cmd 请显式填 `cmd.exe`；`timeout` 仅用于前台；`max_background` 为后台运行数量上限，默认 4，必须为正整数；`env_passthrough` 允许透传给子进程的敏感变量名；`output_dir` 保存前台超长输出与后台完整日志；`blocked_patterns` 危险片段黑名单）。旧配置里自己写过 `require_approval`、其中有 `edit_file` 但没有 `multi_edit` 的，启动时会自动把 `multi_edit` 也算作需要确认。
- `tools.web`：联网工具开关 `enabled`、是否允许读取内网地址 `allow_private_network`、网页域名黑名单 `blocked_domains`，以及搜索后端 `search.provider` 和 Key 引用 `search.api_key`，用法见下文。
- `skills`：Skills 与自定义斜杠命令配置，包含开关 `enabled`（默认 `true`）、兼容扫描 `.agents/skills` 目录 `compat_agents_dir`（默认 `true`）、额外技能根目录列表 `extra_dirs` 和按技能名禁用的 `disabled`。
- `mcp`：MCP 客户端配置，包含开关 `enabled`（默认 `true`）、直绑工具上限 `direct_tool_limit`（默认 `20`，超出自动转为延迟按需调用）与全局服务表 `servers`（也可写入 `~/.mimir/mcp.json` 或 `<工作目录>/.mimir/mcp.json`，兼容 `mcpServers` 格式）。
- `memory`：SQLite 数据库路径；`transcripts` 明文对话记录的开关与目录；`snapshots` 文件快照配置（`enabled` 默认 `true`、`dir` 默认 `data/snapshots`、`max_turns_per_session` 默认 `50` 轮超出自动淘汰最旧快照文件不删对话、`max_file_bytes` 默认 5 MB）。
- `cli` / `logging`：流式输出、显示工具调用/推理过程、输入历史、日志文件。

API Key 依次从当前目录的 `.env`、`~/.mimir/.env` 读取，系统环境变量优先。手动配置的写法见 `.env.example`。

### 网页抓取与搜索

可以让助手“读取这个文档页面并说明如何使用”，或“搜索这个报错并给出来源链接”。`web_fetch` 读取网页，`web_search` 通过 Tavily 搜索。网页和搜索结果都以外部数据提供给模型。

从 GitHub Releases 下载的 wheel、源码包和 Windows exe 默认使用维护者部署的搜索代理（`provider: proxy`），用户无需注册搜索账号，安装包里也不含任何搜索 Key。搜索请求发到代理，由代理持有 Tavily Key 转发。使用自己的 Key 时，在 `.env` 中设置 `MIMIR_SEARCH_API_KEY`，并在用户配置中把 `provider` 设为 `tavily`；使用自己的代理时设置 `MIMIR_SEARCH_ENDPOINT`（以及可选的访问令牌 `MIMIR_SEARCH_API_KEY`）。

通过 Git 仓库安装或从源码运行时，在 `.env` 中设置 `TAVILY_API_KEY`，再把以下内容合并到用户配置中：

```yaml
tools:
  web:
    enabled: true
    allow_private_network: false
    blocked_domains: []
    search:
      provider: tavily
      api_key: ${TAVILY_API_KEY:}
```

- 关闭搜索：将 `tools.web.search.provider` 设为 `none`；关闭所有联网工具：将 `tools.web.enabled` 设为 `false`。修改配置后重新启动 Mimir。
- `web_fetch` 把 HTML 转成 Markdown；JSON 和其他文本原样返回，图片、PDF 等只报告类型和大小。每次下载最多 5 MB，网络操作超时为 20 秒，同一 URL 在本次运行中缓存 15 分钟。
- 默认拒绝内网和本机目标。访问本地服务时，可设置 `tools.web.allow_private_network: true`；`blocked_domains` 支持精确域名和 `*.example.com` 子域名规则。同域重定向最多跟随 5 次，跨域重定向会返回新地址供确认。
- `web_fetch` 默认不需要确认，URL 超过 2000 字符或查询参数超过 500 字符时转为确认，调用行和确认框会显示完整 URL。也可将 `web_fetch` 加入 `tools.require_approval`，让每次抓取都先确认；关闭审批或选择“本次运行始终允许”后沿用其他工具的放行规则。
- `web_search` 默认返回 5 条结果，可请求 1–10 条；每条包括标题、链接和最多 300 字符的摘要。只读工具可以与其他只读调用并行执行。

运行 `mimir doctor` 可检查搜索是否开启、Key 是否已配置，并用关键词 `Mimir` 实际搜索一次，显示返回条数或失败原因。`mimir doctor --offline` 跳过模型和搜索连接测试，仍检查配置、HTTPS 证书和本地工具。

代理按客户端 IP 限流（默认每分钟 20 次），但所有使用默认代理的用户仍共同消耗维护者的 Tavily 额度。代理的部署见 [server/search_proxy](server/search_proxy)。

## 上下文管理

按估算 token 管理发给模型的历史（`agent.context`）：历史超过窗口的 80%（`high`）时，先把最近 3 轮之前的大段工具输出换成占位文字，仍超过 50%（`low`）再把最早的几轮对话交给模型生成摘要，替代原始消息。压缩点只在越过高水位时前移，其余时间发送内容的开头不变，便于命中提示词缓存。完整历史仍保存在会话数据库和对话记录中，`/history` 可以看到全部消息；`/config` 显示当前的窗口大小和摘要情况。

## 项目说明（MIMIR.md）

在工作目录下放一个 `MIMIR.md`，写上项目约定（代码风格、常用命令、注意事项等），Mimir 会在每个会话开始时读取它，连同 git 状态（当前分支、改动文件、最近 5 次提交）一起告诉模型。

- 这些内容拼在发给模型的第一条用户消息前面，不写进系统提示词，也不保存到会话历史。
- 会话中途修改或删除 `MIMIR.md`，下一轮会自动附带最新内容，终端会提示“检测到 MIMIR.md 已修改”。
- git 状态只在会话开始时收集一次，之后不自动更新。
- 可在 `agent.project` 中改文件名（`file`，留空不读取）、关闭 git 状态（`git_status: false`）、限制读取长度（`max_chars`）。

## 对话记录

对话有两份存储（都在 `~/.mimir/data/` 下）：

- `sessions.db`：LangGraph SQLite checkpointer，用于 `/resume`、`--continue` 恢复对话（二进制，不便直接查看），并保存 `turn_checkpoints` / `snapshot_files` 轮次快照索引。
- `transcripts/<工作目录名>/<会话ID>.jsonl`：明文记录，每行一条 JSON，可用任意编辑器打开。`/config` 中可看到当前会话的记录文件路径。
- `snapshots/<会话ID>/<轮次>/`：文件快照原始字节备份。每次 `write_file` / `edit_file` / `multi_edit`（含可写子智能体）落盘前自动按原始字节备份原文件或记录“原本不存在”标记，支持 GBK / UTF-8-SIG / CRLF 无损还原；`/undo` 撤销最近一轮文件改动，`/rewind` 可按轮次选择“同时回退对话与文件 / 仅回退文件 / 仅回退对话”（通过 `run_shell` 改动的文件不在快照范围内，回退时会给出醒目提示）。`/delete` 删除会话时一并级联清理快照索引与磁盘目录。

记录类型：`user`（输入）、`assistant`（回复正文、推理、工具调用、token 用量 `usage`、模型）、`tool`（工具结果）。每条都带 `timestamp`、`session_id`、`message_id`、`cwd`。恢复旧会话时，启用记录前的历史消息会在下一轮补写，并标记 `"backfilled": true`。

子智能体会话使用 `sub:<父会话ID>:<agent_id>` 作为 checkpoint 会话 ID，元数据保存在独立的 `subagent_runs` 表，明文记录写入 `transcripts/<工作目录名>/<父会话ID>.subagents/<agent_id>.jsonl`。`/delete` 删除父会话时一并清理子 checkpoint、元数据、明文记录和工具落盘输出，历史用量统计保留。

## 工具

| 工具 | 说明 | 默认需确认 |
| --- | --- | --- |
| `get_current_time` | 当前时间（可指定时区） | |
| `calculator` | 安全的数学表达式计算 | |
| `list_directory` | 列目录；`depth` 可列出多层，被 `.gitignore` 忽略的目录不展开 | |
| `read_file` | 读文件（带行号、分段；长行截断，截断时提示下一段的起始行） | |
| `glob` | 按文件名模式查找（如 `**/*.py`、`*.{yaml,yml}`），最近修改的排在前面 | |
| `grep` | 按正则搜索文件内容，可只列文件、列出命中行或统计个数 | |
| `write_file` | 新建、覆盖或追加（保留原文件的编码和换行风格） | ✓ |
| `edit_file` | 精确替换一处文本 | ✓ |
| `multi_edit` | 同一文件按顺序替换多处，任一处失败则整体不写 | ✓ |
| `run_shell` | 前台或后台执行命令；前台支持实时输出和 Esc 中断，`run_in_background=true` 时立即返回任务 ID；按平台使用 Shell 沙箱 | ✓ |
| `shell_output` | 读取后台任务新增输出、状态和退出码，可用正则过滤 | |
| `kill_shell` | 结束本次 Mimir 启动的后台任务进程树，返回最后输出 | |
| `todo_write` | 多步任务的任务清单（整体替换），终端里显示进度 | |
| `ask_user` | 需要你做决定时给出选项让你选择，也可自己输入 | |
| `submit_plan` | 计划模式（`/plan`）下提交完整 Markdown 实施方案供审批；非计划模式下仅记录方案摘要 | |
| `subagent` | 派发独立子任务或传入 `resume` 继续追问；只读角色可并行，可写角色按顺序执行 | 子工具按原规则确认 |
| `load_skill` | 按名称读取已安装技能的完整 `SKILL.md` 指引、技能目录与附属文件清单 | |
| `web_fetch` | 读取网页，HTML 转 Markdown；完整显示 URL，超长 URL 或查询参数触发确认 | 按参数 |
| `web_search` | Tavily 搜索，返回标题、链接和摘要；配置后启用 | |
| `mcp__<服务>__<工具>` | 直绑 MCP 外部工具（按配置与 `direct_tool_limit` 自动注册，超 64 字符附短哈希） | 非只读需确认 |
| `mcp_inspect` / `mcp_call` | 延迟加载 MCP 工具的 Schema 查询（只读）与按需调用（按具体目标工具粒度审批） | `mcp_call` 按参数 |
| `mcp_list_resources` / `mcp_read_resource` | 列出与读取支持 `resources` 能力的 MCP 外部资源 | 读取按服务只读 |

文件与本地搜索工具可读取工作目录、已启用技能目录及配置的工具输出目录，写入仍限于工作目录。覆盖或编辑已有文件前，助手必须先用 `read_file` 读过；读完之后文件被你或其他程序改过，会被要求重新读取，不会把你的改动冲掉。新建文件和追加不受这个限制。

确认写文件时，确认框里显示的是改动的 diff（新建文件显示前 40 行）；如果预计会失败（比如原文对不上），会直接提示原因。确认时可选择允许、本次运行始终允许、**本项目始终允许此类规则**（自动原子写入 `.mimir/settings.local.yaml`，保留注释与其他配置段）或拒绝（逐行模式用 `y`/`a`/`p`/`n` 或直接输入意见拒绝并反馈给助手）。`/tools` 列出所有工具、是否只读、是否需要确认；`/permissions` 分组查看全部生效规则与来源。

### 规则式权限系统与四态运行模式

- **三层 `settings.yaml` 合并与优先级**：按用户级 `~/.mimir/settings.yaml` → 项目级 `<工作目录>/.mimir/settings.yaml` → 本地级 `<工作目录>/.mimir/settings.local.yaml`（建议加入 `.gitignore`）依次加载，预留 `sandbox` 等扩展段；跨层累加 `allow` / `ask` / `deny` 规则并保留来源标注，评估严格遵守 **`deny > ask > allow`**（项目或用户级 `deny` 不可被本地 `allow` 或 `auto` 模式绕过）。历史 `config.yaml` 中的 `tools.blocked_patterns` 自动转译为等效内置 `deny` 规则，`tools.require_approval` 保留为未命中显式规则时的默认回退判定。
- **规则语法与安全拆解**：支持 `<工具通配>` 与 `<工具通配>(<限定模式>)`，覆盖 `run_shell`（命令通配，支持多段拆解）、文件类工具（相对工作区 POSIX glob，防 `./src/../.env` 与符号链接穿越）、`web_fetch`（域名/URL 通配）及直绑/延迟 MCP 工具（`mcp__<服务>__*`）。内置只读 Shell 命令白名单（`ls`、`cat`、`rg`、`find` 排除 `-exec`/`-delete`、`git status`/`diff`/`log`/`branch` 只读查询、纯 `--version` 查询等）自动放行；一旦遇到未闭合引号、`$(...)` / 反引号、进程替换、非 `/dev/null` 输出重定向、`eval` / `exec` / `xargs` 等不可安全评估的语法，一律 Fail-Closed 转为人工确认。
- **四态运行模式与 `/permissions`**：支持 `default`（默认按规则审批）、`accept-edits`（自动放行工作区内文件编辑，`deny`/`ask` 规则仍生效，TUI 状态栏绿色醒目标注）、`plan`（只读计划模式）与 `auto`（免审批，`deny` 规则依然强制拦截）。空闲时 `Shift+Tab` 循环切换，`/permissions` 查看全部生效规则与来源，`/permissions reload` 在空闲时热重载三层配置。

### Shell 沙箱与权限审批

- `sandbox:` 配置位于三层 `settings.yaml`：用户级 `~/.mimir/settings.yaml`、项目级 `.mimir/settings.yaml`、本地级 `.mimir/settings.local.yaml`。默认模式为 `workspace-write`，默认关闭网络。项目与本地配置只能收紧上层模式、网络和额外读写目录，不能静默放宽；`extra_read_dirs` 与 `extra_write_dirs` 支持相对工作区的路径。
- `/sandbox` 查看当前后端与隔离能力；`/sandbox read-only`、`/sandbox workspace-write`、`/sandbox danger-full-access` 在当前会话切换模式。`mimir doctor` 同样显示后端状态和能力范围。
- Linux 使用 bubblewrap，macOS 使用 Seatbelt。Linux 未安装 bubblewrap 时会明确提示命令将退化为环境变量过滤和权限审批保护。Windows 使用受限令牌、Job Object、独立临时目录及环境变量清理；当前不提供文件系统或网络硬隔离。Windows 上 `network` 配置不构成断网保证。
- 沙箱策略拦截命令时，Mimir 将诊断信息返回给模型。若需要沙箱外重跑，必须为该次调用单独授权；`auto`、`accept-edits` 与 `--yolo` 均不会跳过此确认，`deny` 规则始终生效。`danger-full-access` 关闭 OS 沙箱，但仍保留敏感环境变量过滤与权限规则。

### 任务清单与提问

- 多步任务中助手会用 `todo_write` 维护清单。TUI 在输入框上方显示（`☐` 待做、`◐` 进行中、`☑` 完成，最多 6 项），`/todos` 查看完整内容。清单跟随会话：`/new` 为空，`/resume` 恢复，切换模型保留。全部完成后到你下一次提问时收起。
- 清单有未完成项、连续多次工具调用没有更新时，会提醒助手一次；间隔由 `agent.todo_nudge_calls` 设置（默认 10）。
- 助手需要你做决定时用 `ask_user` 提问：方向键或数字键选择，多选用空格勾选、回车提交，也可选“其他”自己输入；`Esc` 表示不回答并结束本轮。逐行模式输入序号（多选用逗号分隔）。`-p` 单次模式和管道输入不会等待回答，助手会自行假设并说明。
- 助手一次发出多个读文件、本地搜索、网页抓取或联网搜索调用时会并行执行（最多 8 个），写文件和命令仍按顺序执行。

### 子智能体

可以要求助手“同时调研三个模块并汇总结论”，或“派一个独立子任务修改文件并运行测试”。内置 `explore` 用于只读搜索，`plan` 用于只读方案设计，`general` 用于修改和前台命令执行。互不依赖的只读子任务会在同一次回复中并行派发与多线程执行，可写子任务按顺序串行执行；每个子任务有独立上下文，主对话只接收最终结论。返回的 `agent_id` 可用于后续续聊，主会话的模型配置热更新后，新派发的子任务会使用最新配置。

TUI 在动态区展示角色、ID、任务简述、当前活动、步数与耗时，最多占四行（超出的任务以数量提示，窄终端优先保留步数与耗时）；同一并行批次的任务会在全部结束后自动收起，并在消息区显示状态、ID、步数、Token、耗时与结论预览；逐行模式显示派发和完成回执。审批时，底部标题标注子智能体来源，进度刷新保留当前选择和输入草稿。

在 TUI 输入框行首按 `←` 可打开子智能体选择列表（`↑↓` 选择、`Enter` 进入独立对话视图并支持 `↑↓`/`PgUp`/`PgDn`/`Home`/`End` 滚动，按 `→` 或 `Esc` 返回主对话）；浏览期间主任务继续运行，子智能体状态和对话内容自动刷新。

输入 `/agents` 查看角色来源、权限、绑定模型、推理强度、步数上限、加载警告及当前会话的子任务记录（含运行中实时活动）；`/agents <ID|前缀|序号> [all]` 查看最近 20 条或全部对话摘要及 JSONL 路径，在 TUI 回答期间输入 `/agents` 会立即执行而不排队。自定义角色从用户级 `~/.mimir/agents/*.md` 与项目级 `.mimir/agents/*.md` 加载，项目级定义优先。用量计入 `/usage` 和本轮合计，底部上下文进度条继续反映主会话最近一次模型调用。

可在 `agent.subagents.models` 中按角色指定模型 profile；未指定时跟随当前会话模型。角色 Frontmatter 中的 `model` 设置优先级更高。子智能体的 `max_steps` 可在 `agent.subagents.max_steps` 设置默认值，也可在角色 Frontmatter 中单独覆盖，范围为 1..100。

### Skills 与自定义斜杠命令

- **技能发现与按需加载**：按 `~/.agents/skills/` → `~/.mimir/skills/` → `<工作目录>/.agents/skills/` → `<工作目录>/.mimir/skills/` → `skills.extra_dirs` 顺序扫描 `<名称>/SKILL.md`，高优先级同名覆盖低优先级，并在 `skills.disabled` 中按名跳过。可通过 `skills.compat_agents_dir: false` 关闭 `.agents/skills` 自动兼容扫描。
- **保缓存与只读边界**：会话首轮仅把 `auto_invocable`（兼容 `disable-model-invocation`）技能的名称与简短描述写入 `<project-context>` 快照，会话期间保持不变；模型匹配到任务后调用 `load_skill` 读取完整正文与附属文件清单（最多列前 50 项）。所有已启用技能的根目录自动加入只读放行目录，可用 `read_file` / `list_directory` / `glob` / `grep` 读取其中的 `references/` 等文件，写入仍严格限制在工作目录内。
- **自定义斜杠命令**：扫描 `~/.mimir/commands/**/*.md` 与 `<工作目录>/.mimir/commands/**/*.md`（项目级优先），子目录映射为冒号命名空间（如 `git/commit.md` → `/git:commit`），并合并 `user_invocable`（兼容 `user-invocable`）技能为 `/<技能名>`；内置命令不可被覆盖。支持 `$ARGUMENTS` 与 `$1`..`$9` 参数展开（无占位符时尾附用户输入），可在 Frontmatter 中指定 `description`、`argument_hint`、`agent` 与 `model`（配置 `agent` 时直接由指定角色子智能体执行并将结论记入当前会话，便于后续追问）。
- **补全与查看**：自定义命令和可调用技能自动并入输入补全，TUI 执行时仅回显原始短命令，明文 JSONL 与 `/history` 保留命令来源标识；输入 `/skills` 查看所有已加载的技能、自定义命令以及覆盖/禁用/跳过记录。

### `/plan` 计划模式

- **四态运行模式**：运行模式分为 `default`（默认，写操作与命令按规则审批）、`accept-edits`（自动编辑，自动放行工作区内文件编辑）、`plan`（计划模式，只读调研与方案设计）与 `auto`（免审批，跳过 `ask` 但仍受 `deny` 拦截）。TUI 空闲时按 `Shift+Tab` 按 `默认 → 自动编辑 → 计划 → 免审批` 循环切换，底部状态栏对应显示 `审批：开启`、`模式：自动编辑`（绿色）、`模式：计划（只读）`（青蓝色）与 `审批：关闭`；也可用 `/plan`、`/plan on`、`/plan off` 或 `/plan <任务描述>`（直接切入计划模式并开始调研），`/approve on|off` 完整保留向下兼容。
- **保缓存只读门禁**：`submit_plan` 工具始终注册在工具列表中，进出计划模式不修改系统提示词也不重建 `bind_tools`，确保前序历史命中提示词缓存；模式切换提醒仅固化在新发出的用户消息中。在计划模式下，`tools_node` 硬拦截所有写文件、Shell 命令、可写子智能体和非只读外部工具（不弹审批框、不产生副作用），同时放行只读工具、只读子智能体（`explore` / `plan`）、`todo_write`、`ask_user` 与 `submit_plan`。
- **方案审批闭环**：模型调用 `submit_plan` 后，上方完整渲染青蓝色边框 Markdown 计划面板，底部弹出审批框，支持：
  1. **批准并开始执行（标准审批）**：切回 `default` 模式并在同一轮内无缝开始实施；
  2. **批准并本轮免批文件编辑**：切回 `default` 模式，仅在本轮内自动放行 `write_file` / `edit_file` / `multi_edit`（其他危险工具仍照常审批，且不影响下一轮）；
  3. **暂不执行（退出计划模式）**：切回 `default` 模式并结束本轮，将控制权交回输入框；
  4. **直接输入文字回车**：提出修改意见，保持计划模式让模型继续补充调研或修订方案；按 `Esc` 取消提交并保持计划模式。

### MCP 客户端

- **零新增依赖与三层配置**：基于标准库与现有 `httpx` 实现同步 JSON-RPC 2.0 MCP 客户端，支持 `stdio`（本地子进程）、`streamable_http`（默认 HTTP，支持 JSON 与 SSE 响应、`Mcp-Session-Id` 与关闭 `DELETE`）及旧版 `sse`（`/sse` 返回 404/405 自动回退）。按 `~/.mimir/config.yaml`（`mcp.servers`）→ `~/.mimir/mcp.json` → `<工作目录>/.mimir/mcp.json` 合并，同时兼容 `{"mcpServers": {...}}` 与扁平对象写法，支持 `${ENV_VAR}` 环境变量插值。
- **项目级 `stdio` 首次信任确认**：项目 `.mimir/mcp.json` 中的 `stdio` 命令按 `(workspace, name, command, args, env_keys, cwd)` 计算 SHA-256 指纹并持久化至 `~/.mimir/data/trusted_mcp.json`；交互终端首次启动或 `/mcp reconnect` 明确展示命令、参数与环境变量键名供确认，命令或参数变更后自动重新询问，`-p` 非交互模式自动跳过未信任服务并输出黄色警告。子进程先剥离宿主机敏感环境变量再叠加显式声明的 `env`，退出时经 Windows Job Object / Unix 进程组彻底终结整棵进程树。
- **自适应上下文控制与权限打通**：未显式 `defer: true` 的工具总数不超过 `mcp.direct_tool_limit`（默认 20）时直接绑定为动态 Pydantic `BaseTool`；超出部分自动转为延迟按需模式（首轮 `<project-context>` 附紧凑目录，通过 `mcp_inspect` + `mcp_call` 调用，审批框与“始终允许”按具体 `mcp__<服务>__<工具>` 粒度控制）。不信任服务端自报的 `readOnlyHint`，仅按用户配置的 `read_only` / `read_only_tools` 判定只读；返回结果统一以 `<external-data>` 包裹并支持超长落盘。只读 MCP 工具自动对 `/plan`、内置 `explore`/`plan` 子智能体放行，自定义子智能体 `tools` 支持 `mcp__<服务>__*` 通配展开。
- **管理与诊断**：对话内使用 `/mcp [status | tools [服务名] | reconnect [服务名]]` 查看状态、工具清单或重连刷新绑定；运行 `mimir doctor`（或 `mimir doctor --offline`）自动检查 MCP 配置语法、本地命令与在线握手连通性。

### 后台命令

可以要求助手“在后台启动开发服务器”。助手通过 `run_shell(run_in_background=true)` 启动后，会返回 `bg-1` 这样的任务 ID。你可以使用：

```text
/tasks
/tasks kill bg-1
```

- 后台命令使用启动时的当前目录，内部的 `cd` 不改变前台目录；前台仍按原规则跨调用保持目录（cmd 除外）。
- `tools.shell.max_background` 默认 4，只计算运行中的任务；自然退出后释放名额，退出码和未读输出仍可查询。
- `shell_output` 返回上次读取后的新增输出；`filter` 只返回匹配的行，无匹配也推进读取位置。`/tasks` 列表不消费日志。
- 后台 stdout / stderr 合并采集，内存保留最近 1 MB，完整日志持续写入 `tools.shell.output_dir`，可用 `read_file` / `grep` 回读。
- `timeout` 只限制前台命令。Esc 中断当前轮次，已经启动的后台任务继续运行；`/new`、`/resume` 和切换模型也保留任务。
- Mimir 退出时结束所有后台任务，`-p` 单次模式同样如此；重新启动 Mimir 不恢复任务进程。
- 删除来源会话前，需先结束其运行中的任务；删除会话时一并移除其已结束任务记录和日志。

## 从源码运行（开发）

```bash
git clone https://github.com/Noah3021/Mimir
cd Mimir
pip install -e . -r requirements-dev.txt   # 可编辑安装，改代码后直接生效
mimir                                      # 或：python main.py / python -m mimir
python -m pytest                           # 测试（全部离线，不需要 API Key）
python -m ruff check .                     # 代码风格与 import 排序检查
python -m mypy mimir                       # 静态类型检查
python -m evals.run --offline              # 离线评测集冒烟验证（7 个任务夹具）
python -m evals.run --model <profile> --format markdown --output eval.md  # 真实模型跑分与报告
python -m evals.run --model <profile> --compare base.json                 # 对比基线报告
python -m pytest evals/                    # 以 pytest 方式运行离线评测集
```

从源码运行和安装后运行读取的是同一份 `~/.mimir/` 配置。想让开发环境和日常使用分开，可以设置 `MIMIR_HOME` 指向另一个目录。

## 项目结构

```
Mimir/
├── main.py                  # 源码启动入口
├── pyproject.toml           # 打包配置（包名 mimir-agent，命令 mimir）
├── install.ps1              # Windows 一行命令安装脚本
├── packaging/win_entry.py   # PyInstaller 单文件打包的入口脚本
├── .env.example             # 手动配置 API Key 的示例
├── requirements*.txt / constraints.txt
├── evals/                   # 任务级评测集（离线冒烟 + 真实模型跑分与 JSON/Markdown 对比报告）
└── mimir/
    ├── __init__.py          # 包信息（版本号）
    ├── __main__.py          # 支持 python -m mimir
    ├── default_config.yaml  # 默认配置（含联网工具设置）
    ├── config.py            # 配置加载：默认配置 + 用户配置合并、环境变量插值
    ├── frontmatter.py       # Markdown YAML Frontmatter 解析
    ├── subagents.py         # 子智能体角色加载、执行器、subagent 工具与 /agents 展示
    ├── subagent_ui.py       # TUI 子智能体选择列表与独立对话浏览视图（← / → 切换）
    ├── skills.py            # Skills 多目录发现、目录快照与 load_skill 按需加载工具
    ├── commands.py          # 自定义斜杠命令扫描、参数展开与 /skills 展示
    ├── plan.py              # /plan 四态运行模式、保缓存模式提醒、submit_plan 工具与计划审批面板
    ├── permissions.py       # 规则式权限引擎：三层 settings.yaml、通配匹配、Shell 拆解、只读白名单与 /permissions 渲染
    ├── snapshots.py         # 文件快照与 /undo、/rewind 回退引擎
    ├── sandbox/             # Shell 沙箱策略、Linux/macOS/Windows 后端与状态诊断
    ├── mcp/                 # 零依赖同步 MCP 客户端（config 合并与信任存储 / transport stdio+HTTP+SSE / client 握手分页 / tools 自适应桥接 / ui /mcp 与审批渲染）
    ├── providers.py         # 接口协议（OpenAI 兼容 / Responses / Anthropic）、获取模型列表
    ├── model_management.py  # 模型选择持久化与模型、提供商配置删除
    ├── select.py            # 方向键选择组件：配置向导、分组模型切换与删除
    ├── onboarding.py        # mimir init / --import / doctor
    ├── llm.py               # 模型创建
    ├── usage.py             # token 用量统计
    ├── prompts.py           # 系统提示词渲染
    ├── project_context.py   # 项目说明（MIMIR.md）与 git 状态
    ├── context.py           # token 估算与上下文压缩点计算
    ├── tool_clearing.py     # 旧工具输出清理
    ├── summary.py           # 早期对话摘要
    ├── graph.py             # LangGraph 图：compact → agent ⇄ tools，interrupt 人工确认
    ├── approval.py          # 确认策略与权限引擎桥接
    ├── memory.py            # SQLite 会话持久化
    ├── transcript.py        # 明文 JSONL 对话记录
    ├── turn.py              # 执行一轮对话，把 LangGraph 过程转换成事件交给界面
    ├── agent.py             # 运行时组装
    ├── cli.py               # 富文本 CLI（逐行输出）与命令入口
    ├── tui.py               # 输入框固定在底部的交互界面
    └── tools/               # 工具（basic / filesystem / search / shell / collaboration / web）；_common 结果类型与截断，context 运行时上下文，file_tracker 读取登记
```

## 扩展

- **新增工具**：在 `mimir/tools/` 下用 `@tool` 编写，用 `set_meta` 标注是否只读（写文件的工具还可以提供审批预览函数），并在 `tools/__init__.py` 的 `build_tools` 中注册。可预期的失败用 `fail("…")` 返回，不要抛异常。
- **新增提供商 / 模型**：在对话内运行 `/provider add`（热重载生效），或在终端运行 `mimir init`，也可手动编辑 `~/.mimir/config.yaml`。

### 子智能体角色加载 API

`mimir.subagents.load_subagent_specs(workspace, home)` 返回角色字典与加载警告列表，`home` 为 `MIMIR_HOME`（默认 `~/.mimir`）。角色按“内置 → `<home>/agents/*.md` → `<workspace>/.mimir/agents/*.md`”加载，同名时后者覆盖前者。格式错误的文件跳过并记录警告，保留原有同名角色。

内置 `explore` 和 `plan` 使用 `readonly` 工具预设，默认步数分别为 25、30；`general` 使用 `all` 预设，默认步数 40。自定义角色的 Markdown 正文作为系统提示词，Frontmatter 示例：

```markdown
---
name: reviewer
description: 只读审查代码变更并给出文件位置与证据
tools: [read_file, glob, grep]
model: inherit
reasoning: medium
max_steps: 25
---
阅读相关代码，给出结论与准确的路径:行号；信息不足时说明缺少什么。
```

`name` 缺省取文件名，仅允许字母、数字、`_`、`-`；`description` 与正文必须非空。`tools` 支持 `readonly`（默认）、`all` 或工具名列表；`model` 默认为 `inherit`；`reasoning` 可选 `off/low/medium/high/xhigh`；自定义角色的 `max_steps` 缺省为 25，范围 1..100。

### 子智能体运行期钩子

`TurnRunner` 每轮将 `TurnBridge` 挂载到 `ToolContext.turn_bridge`，结束时卸载。工具执行期间可调用 `request_approval(value)` 复用主界面的审批回调；`value.subagent` 携带 `agent`、`agent_id`、`description` 时，CLI 详情和 TUI 底部审批标题显示 `[子智能体: 角色 · 任务简述]`。

审批请求串行处理。“本次运行始终允许”对本轮后续子请求即时生效，主审批策略在本轮结束后统一更新。`emit_event(event)` 串行派发工作线程事件，TUI 沿用界面线程刷新入口，保留当前审批选择、输入和草稿。`ToolContext.is_subagent=True` 时，`run_shell` 只允许前台执行，后台请求返回明确错误。

## 发布配置

在 GitHub 仓库的 `Settings → Secrets and variables → Actions → Variables` 中，添加名为 `MIMIR_SEARCH_ENDPOINT` 的 Repository variable，值为搜索代理地址（`https://` 开头）。Tavily Key 只配置在代理服务器上。

Release 工作流在构建 wheel、源码包和 Windows exe 前运行 `packaging/prepare_search.py`，将搜索代理地址写入构建目录中的默认配置。该脚本启用 proxy，并保留用户通过环境变量覆盖的能力。缺少此 Variable 或地址不是 https 时，发布任务会报错并停止。

## 许可证

[MIT](LICENSE)
