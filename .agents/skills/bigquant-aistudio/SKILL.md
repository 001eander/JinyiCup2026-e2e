---
name: bigquant-aistudio
description: 在 BigQuant AIStudio(VS Code Web 云工作空间)里编程式操作容器:读文件、执行命令、跑长任务、监控工作空间加载、提交比赛代码。当任务涉及 BigQuant、AIStudio、进益资本杯、aistudio 加载页、dai.query 数据查询、bigmodule / jyc_eval 因子评估,或需要驱动浏览器里的云端 IDE 终端时使用。
---

# BigQuant AIStudio 操作手册

AIStudio 是 VS Code Web(包名 `aistudio`,基于 VS Code 1.88)。它通过 openresty 反向代理到 Linux 容器。所有操作都在浏览器页面里用 chrome-devtools 完成。

## 架构速览

- IDE 地址:`https://<tenant>.bigquant.com/aistudio/studios/<studioId>/`。反向代理到容器 8888 端口。
- 加载页:`/aistudio/landing`。步骤:创建工作空间、启动工作空间、连接工作空间。
- 健康检查:`/aistudio/studios/<studioId>/healthz`。页面每约 3 秒轮询一次。
- 容器:Rocky Linux 9.8,A100-80GB,Python 3.11.8,Node 24,tmux,sshd 在 2222。
- 容器里没有 `gh` 和 `uv`。安装 uv:`curl -LsSf https://astral.sh/uv/install.sh | sh`。
- 容器可以 SSH 访问 GitHub。git push/pull 双向可用。
- 内存:cgroup 上限 16GiB(`memory.max` = 17179869184)。IDE 空载约 2GiB。cgroup 满时,内核先杀用户进程。详见"坑"。

## 三条通道

### 通道一:读文件

用 `vscode-remote-resource` 读取容器文件。它只支持 GET。执行命令的结果统一写到 `/tmp/<name>.log`,再用本通道读该文件。不要截屏。

```js
const r = await tools["chrome-devtools"].evaluate_script({
  pageId: PAGE_ID,
  function: `async () => {
    const base = location.pathname.replace(/\\/$/, "");
    const res = await fetch(base + "/vscode-remote-resource?path=" + encodeURIComponent("/tmp/train.log"));
    return { status: res.status, text: (await res.text()).slice(-2000) };
  }`
});
return r;
```

`base` 从 `location.pathname` 取。这样会自动带上当前 studioId,不用硬编码。

工作空间重启或会话过期后,该端点可能返回应用 HTML(200)或 502。这时刷新或重连工作空间,再读 `/tmp` 文件。不要用截图读结果。

### 通道二:执行命令

粘贴和回车分两步。

第一步,把命令粘贴到 xterm:

```js
const cmd = `cd ~/work/jinyi-cup && python -u scripts/train_dev.py > /tmp/train.log 2>&1; echo "EXIT=$?" >> /tmp/train.log`;
const r = await tools["chrome-devtools"].evaluate_script({
  pageId: PAGE_ID,
  function: `() => {
    const ta = document.querySelector('.xterm-helper-textarea');
    if (!ta) return 'no textarea';
    ta.focus();
    const dt = new DataTransfer();
    dt.setData('text/plain', ${JSON.stringify(cmd)});
    ta.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
    return 'pasted';
  }`
});
return r;
```

第二步,单独一次调用发送回车:

```js
await tools["chrome-devtools"].press_key({ pageId: PAGE_ID, key: "Enter" });
return "enter sent";
```

规则:

- 粘贴和回车必须分两次工具调用。否则 xterm 会吃掉回车。
- 多行 heredoc 可以一次粘贴。
- 终端没开时,先按 `Control+``。
- 所有命令都把 stdout/stderr 重定向到 `/tmp/<name>.log`,并在末尾写 `EXIT=$?`。结果一律从该文件读,不要截屏。

### 通道三:代码同步

本地改代码、跑检查、push。容器里用 `git pull --rebase --autostash` 拉取。容器里的 notebook 常会自动保存,所以 `--autostash` 必须保留。

往容器写文件只有两条路:

- 终端粘贴(含 heredoc)
- git

`vscode-remote-resource` 只读。`/proxy/<port>/` 会被反向代理拦截。

## 文件位置

长期保留的内容放仓库 `~/work/jinyi-cup`。

- 脚本:`scripts/` 只放 `scripts/train_dev.py`。一次性脚本贴到终端执行。需要保留时,先放进 `scripts/`,用完删除。
- 大产物(张量、因子 CSV):`artifacts/`。该目录已加入 `.gitignore`。
- 模型权重:仓库根目录 `transformer_model.json`。该文件被 `.gitignore` 排除。入库时用 `git add -f`。
- 命令输出:`/tmp/<name>.log`。所有命令的 stdout/stderr 都写这里,再从该文件读结果。工作空间重建后这些文件会丢失。不要把需要保留的代码、权重或提交包放这里。

## 长任务与轮询

长任务要脱离终端会话。tmux 在 OOM 时会整体退出,所以优先用 setsid:

```bash
setsid nohup sh -c 'cd ~/work/jinyi-cup && python -u scripts/train_dev.py > /tmp/train.log 2>&1; echo "EXIT=$?" >> /tmp/train.log' > /dev/null 2>&1 < /dev/null &
```

规则:

- 命令加 `-u`。Python 重定向到文件时默认使用块缓冲。不加 `-u` 就读不到实时日志。
- 日志末尾写 `EXIT=`。轮询时用它判断:任务结束、仍在运行,或被杀(137 = SIGKILL,通常是 cgroup 内存耗尽)。
- 用 `pgrep -af <script>` 查进程。shell 提示 `[1] + done` 表示后台任务结束。
- 轮询方法:用 `shell` 工具运行 `Start-Sleep -Seconds N`,timeout 略大于 N。醒来后读 `/tmp/train.log` 的末尾。
- 任务刚启动时,日志常常为空。先等几十秒,再从 `/tmp/train.log` 读。不要截屏。

## 工作空间加载

landing 页停在"创建工作空间"超过约 15 分钟时,检查控制台和网络:

- `list_console_messages` 全是 `get workspace status error`
- `list_network_requests` 里 healthz 全是 502

出现这些现象说明容器没有启动。页面不会自行恢复。把结论报告给用户,由用户决定重启或继续等待。不要无限轮询。

## 操作发现

- 命令结果统一从 `/tmp/<name>.log` 读。终端只用于输入命令。不要截屏读结果。
- 页面 ID 会变。新开 tab 后,AIStudio 可能从 page 2 移到 page 3。每次先调用 `list_pages`。不要缓存 pageId。
- `artifacts/` 下的脚本要带 `PYTHONPATH=.`。Python 会把脚本所在目录放进 `sys.path[0]`,仓库根不在其中。
- zsh 会展开 `=` 和 `!`。`echo ====` 会触发 `=command` 展开,分隔符要加引号。`$!` 在括号或双引号里可能触发历史展开。查后台 PID 用 `pgrep`。
- 容器自带 LightGBM 4.3.0、XGBoost 1.7.3、CatBoost 1.2.3、sklearn 1.4.2。Python 3.11.8,路径 `/opt/pyenv/versions/3.11.8`。
- `dai.query` 必须带 date 过滤。`cpt_jyc_2026_exposure` 在开发容器无权限。5 分钟表 `cpt_jyc_2026_stock_bar5m` 是 42 列全字段。
- 30 分钟表的查询起点不要早于 2020-01。2019-12 没有分区,查询会返回空,并触发 1 分钟聚合。把 buffer 起点 clamp 到 2020-01-01。
- 提交弹窗可能不关闭,也不弹 toast,但请求已经提交。点"确定"后等几秒,用 `/bigapis/alphathon/v1/submissions?...&order_by=-created_at` 查最新一笔。不要重复点。
- 平台同时只接受有限笔 pending。连续提交两笔后,第三笔可能不入库。先等前两笔评分。25MB 的 checkpoint 实测可以提交。
- 提交记录的公榜明细:点行首的 `+`(`.ant-table-row-expand-icon`)。API 的 `public_score_data` 也返回同样数据。
- 评测程序导入的是 `main`。notebook 作为 `__main__` 执行时,`if __name__ == "__main__"` 挡不住顶层代码。顶层只在 `datasources` 存在时执行。绝不要用空 dict 调用 `main`。
- `datasources` 的值可能是表句柄或非字符串。`resolve_table` 会先归一成表名。股票池可以回退 `cpt_jyc_2026_instruments`。行情表不回退。
- 评估区间的最后一天:`predict_factor` 的 `end_date` 要传 `... 23:59:59`,才会包含 2022-03-01 的 8 个截面。传 `2022-03-01` 只有 280 个截面。`jyc_eval._latest` 带 start/end 时会检查覆盖率。缺最后一天会报 `DataValidationError`。

## 坑

- `type_text` 逐键模拟,长命令会丢字符。终端里出现过 `GITSSHCOMMAND BM SHKC`。给终端送文本一律用 paste 事件。
- Enter 与粘贴要分两次调用。见通道二。
- `execute` 的代码必须能自行结束。`await new Promise(() => {})` 会永久挂住调用。等待时用 `setTimeout` 包 Promise,或用 shell 的 `Start-Sleep`。
- heredoc 的结束符不要漏。漏了会停在续行提示符。补救方法:单独粘贴结束符,再按回车。
- 内存上限是整个 cgroup 的 16GiB,没有发现单进程配额。
  - 2026-10-17 实测:`memory.max` = 17179869184。
  - `ulimit -a` 的 RSS、地址空间、data seg 都是 unlimited。
  - `systemd-oomd` 不存在。
  - 按 watch/oom/monitor/guard 扫描进程,没有发现常驻看门狗。
  - 用户进程带 `oom_score_adj=999`。cgroup 总量占满时,内核 OOM killer 先杀用户进程。
  - 症状:SIGKILL(EXIT=137),没有 traceback,日志停止增长。
  - 内核日志里 python 被杀时的 anon RSS 是 2.8GiB 到 4.5GiB,低于 16GiB。这更像 cgroup 总量触顶,单进程阈值解释不了。容器里的 `dmesg` 可能读到宿主 ring buffer,这些条目的归属未核实。
  - 应对:特征用 float32;DataFrame 逐列构建;大查询按年分块,并加 instrument 过滤;先跑轻量查询,再建大张量。目的都是压住 cgroup 总量。
  - 诊断顺序:日志停更 -> `ps` 里进程消失 -> `free -m` 内存已释放。
  - 重测时,把输出写到 `/tmp/mem.log`:

    ```bash
    { cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.events; \
      ulimit -a; \
      ps -ef | grep -iE "watch|oom|monitor|guard" | grep -v grep; \
      dmesg | grep -iE "out of memory|killed process" | tail -6; } > /tmp/mem.log 2>&1
    ```

  - 未核实:`memory.max` 历史上是否更低(例如 4GiB)。平台是否另有按进程监控的 userspace 组件。上面的进程扫描只能排除名字里带 watch/oom/monitor/guard 的。本 cgroup 的 `memory.events` 记录过 7 次 `oom_kill`,但不记时间和当时用量。
- antd 树形复选框每点一次都会重渲染。旧 DOM 引用全部失效。循环里每次重新 `querySelectorAll`。
- React 受控 textarea 要用原生 setter 赋值,再派发 input 事件。直接改 `.value` 不生效:

  ```js
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
  setter.call(ta, text);
  ta.dispatchEvent(new Event('input', { bubbles: true }));
  ```

## 提交比赛代码

比赛页 `bigquant.com/square/competition/<id>` 的"提交代码"按钮会打开对话框。文件从 AIStudio 工作空间的文件树里勾选,不是本地上传。

流程:

1. 点"提交代码"。
2. 在 ant-tree 里逐个勾选文件。每次重新查 DOM。
3. 用原生 setter 填描述。
4. 点"确定"。

点"确定"后,弹窗可能不关闭,也不弹 toast,但请求已经提交。等几秒,用 `/bigapis/alphathon/v1/submissions?...&order_by=-created_at` 或"提交记录"确认新一笔。不要重复点。平台同时只接受有限笔 pending。前两笔未评完时,第三笔可能不入库。每天最多提交 5 次,超限 POST /submissions 返回 403。公榜分数 -1.00000 且五项明细正常是暂时状态,百分位重算后自愈成正常分数(2026-10-24 实测);看到 -1 不要重提,先等。

提交包是 `jinyicup/` 模块化 Python 包加根入口的多文件包,固定 16 个文件。每次按仓库 `docs/submission-files.md` 展开并全选包内文件,包括 `jinyicup/` 的 12 个模块,以及根目录:

- `submission_main.py` —— 平台入口
- `e2e_predict.ipynb` —— 提交 Notebook
- `transformer_model.json` —— checkpoint(权重,被 .gitignore 排除)
- `config.json` —— 默认提交超参

提交前在仅含提交文件的干净目录执行 `python -c "import jinyicup.api; import submission_main"` 做 clean import,并核对 16 个文件全部勾选。平台加载 checkpoint 后只做推理,从不重训。评分入口是 `main(datasources, start_date, end_date)`。它只读 checkpoint 和 `config.json`。仓库里的 `train_and_save` 是训练入口,只为复现和合规检查存在。评分时不会调用它。不要为了"让平台重训"去改推理路径。checkpoint 与 config 不一致时,加载会抛 `ValueError`。换权重必须同时换 config。

提交后将 submission id、代码 commit 和公榜明细登记到 `docs/submissions.md`;实验结论与跨实验索引登记到 `docs/note.md` 及对应 `docs/experiments/` 专页。

填写描述时,开头写提交的日期时间(例如 `2026-10-17 21:28`),后面写本次改动。这样便于在提交记录里区分版本。

## 进益资本杯比赛参考

比赛规则、数据表结构、`jyc_eval` 的用法与坑、评分细节,见 [references/jinyi-cup-2026.md](references/jinyi-cup-2026.md)。
