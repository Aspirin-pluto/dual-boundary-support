# 推送清单（origin 落后本地 55 个提交）

生成时间：2026-12-10 02:04（本地 `HEAD = 6024d0e`）。远端的最后一次成功推送是 `b29d108`。

## 一条命令

在 **Anaconda Prompt** 里执行（必须带引号，路径含下划线）：

```bat
cd /d "C:\Users\28405\Documents\deepseek-harness\default-workspace\dual_boundary_support\repo"
git push origin main
```

预期末行：`b29d108..6024d0e  main -> main`。

## 55 个提交按主题分组

| # | 主题 | 提交数 | 范围（含两端） | 代表提交 |
|---|---|---|---|---|
| 1 | 大表起步：20 行 + 协议文档 + 来源定位 | 4 | `914e359`..`9d6f353` | 914e359 |
| 2 | 官方实现接入：SubspaceAD 固定依赖、公平 1-shot 首跑 | 6 | `6bf1ef7`..`a574f98` | a574f98 |
| 3 | 表体扩充：BTAD/MPDD 列、GLASS/PatchCore/SimpleNet、审计与覆盖度 | 9 | `5aa0ad1`..`62df368` | 231f708 |
| 4 | 机制实验：memory 读出、支持点两臂、噪声对照、符号检验 | 12 | `420716b`..`bd68c3b` | a805e3f |
| 5 | 消融：层带/增强/骨干三变量 + 预注册规则 | 6 | `013a5f8`..`96a1155` | 013a5f8 |
| 6 | VisA 复现缺口与官方布局修正（本轮重点） | 9 | `155939f`..`024c104` | c2ab5b1 |
| 7 | BTAD 自家行、表格产物、口径说明 | 9 | `17f0d9c`..`6024d0e` | 9071f58 |

完整逐条清单：

```bat
git log --oneline origin/main..HEAD
```

## 推送后请确认三件事

1. GitHub 顶部 Actions 是否变绿（`ci.yml` 跑 pytest + 表格一致性）；
2. `docs/LEADERBOARD.md` 页面上的表格是否为 43 行版本；
3. `docs/tables/` 下 8 个文件（t1–t4 的 md 与 tex）是否都在。

## 如果 push 失败

- `Could not resolve host` / `TLS`：先确认代理开着（本机 `127.0.0.1:12450`），再 `git config --global --get http.proxy`。
- `non-fast-forward`：远端没有新提交时可以 `git push --force-with-lease origin main`；若远端有别人的提交，先 `git pull --rebase` 再推。
- 凭据弹窗取消：重跑同一条命令，用 GitHub 用户名 `Aspirin-pluto` + PAT（不是账号密码）。
