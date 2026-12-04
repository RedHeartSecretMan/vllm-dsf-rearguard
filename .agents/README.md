# 本仓库的 `.agents/`

本仓库自身是一个 git 项目，因此像工作区根目录一样，用 `.agents/` 存放 agent 工具的本地状态与发现入口。

| 子目录 | 作用 | 是否入库 |
|---|---|---|
| `worktrees/` | 并行开发用的 worktree 池，内部由 `worktrees/.gitignore`（内容为 `*`）整体忽略 | 不入库 |
| `skills/` | 指向仓库内 skill 的相对软链，使在本仓库目录下启动的 agent 能发现这些 skill | 软链入库，指向的目标本身也入库 |

## skills 约定

skill 的实体放在仓库顶层的 `skills/<name>/`，随仓库分发；`.agents/skills/<name>` 只放一个相对软链：

```sh
ln -sfn ../../skills/<name> .agents/skills/<name>
```

这样做的原因：

- skill 实体是仓库内容，需要被版本管理和分发；
- `.agents/skills/` 是发现入口，随本机检出存在即可；
- 用相对路径软链，仓库整体移动后仍然有效。

## worktree 约定

分支的并行检出统一放在 `.agents/worktrees/<name>`：

```sh
git worktree add .agents/worktrees/<name> <branch>
```

`worktrees/` 下的内容不进入版本库；仓库其余部分（源码、测试、文档）照常提交。
