# 单平台五小时翻译

本模式适用于从英文原稿开始的独立运行。两端各用自己的项目、额度和实际工作者。核心不会联网、自动购买额度、重置窗口或切换后端。模型名称来自宿主明确选择。已有待办用 `get_host_request` 恢复原 ID、原路由和审阅身份。

## 选择路由

|任务|Codex Plus|Antigravity 付费 Google AI Pro|
|---|---|---|
|简单术语、专名、书目、索引、缩写分类|GPT-6 Luna Low|Gemini Helium Low|
|普通术语提案|GPT-6 Luna High|Gemini Helium High|
|跨章一致性|GPT-6 Luna Max|Gemini Helium High|
|多义词初辨|GPT-6 Luna Max|Gemini Helium Extra（xhigh）|
|疑难概念提案和一致性、正文与注释翻译、审校、修复、抽检|GPT-6.3 Astra Medium，Standard 速度|Gemini Neon High|

以下函数展示两套独立配置。先核对宿主的实际模型 ID、思考档位与并发能力，例中的上下文与输出数字是主动限制的任务预算。如果选择不可用，向用户报告，不能静默换模型。宿主的 `tier` 与推理强度是独立字段。

```python
from private_translate.host import BookProfile, single_window_routing

def book_routing(platform, *, polysemous=(), difficult=()):
    return single_window_routing(
        BookProfile(platform, translators=2, reviewers=1, consistency_reviewers=1,
                    polysemous=polysemous, difficult=difficult),
        fast_context=32000, fast_output=4096, strong_context=64000, strong_output=8192,
    )
```

`polysemous` 和 `difficult` 填写项目中已识别的英文源词，例如有歧义的 sense 和需要主模型处理的核心概念。按忽略大小写的完整词条匹配，疑难标记优先。它们只调整现有候选和批准术语的派发，不创建或自动批准术语。候选类别 `proper_name`、`simple`、`bibliography`、`index`、`abbreviation` 走低档。对应正文仍由主模型全译全审。术语多义性与概念难度不能仅凭机械匹配判定，人工审批仍是必要步骤。

## 记录额度与交接

从创建新项目开始计时。首次推进前在宿主侧读取真实五小时和周余量，扣除启动时已经流逝的时间。Codex 使用账户用量面板。Antigravity 使用模型组用量面板或受支持的 `agy usage --json`。读取剩余百分比和 Unix 秒数，不把 token 数、API 单价或其他平台的额度当作账户百分比。

```python
from private_translate.host import (
    advance_host_run, get_host_request, get_window_status,
    record_host_usage, prepare_host_call, submit_host_result, finish_host_call,
)

def begin(project, routing, snapshot):
    record_host_usage(project, platform=routing.profile.platform, **snapshot)
    return advance_host_run(project, routing=routing)

def reserve(project, task_ids, worker, selection, cost, forecast):
    return prepare_host_call(project, task_ids, worker=worker,
                             **selection, **cost, forecast=forecast)

def accept(project, worker, task_ids, results, tokens=None):
    for result in results:
        submit_host_result(project, result, worker=worker)
    finish_host_call(project, worker, task_ids, tokens=tokens)
```

1. `snapshot` 含 `five_left`、`week_left`（0–100）和 `five_reset`、`week_reset`。在各组工作后重复记录。未启用记录的运行显示为未计量，不能据此证明单窗达标。
2. 宿主读取 `request["tasks"]`。按 `worker_id` 绑定真实工作者。章节间可并行，单个真实工作者一次只接一组，核心操作保持串行。术语、章节与全书审阅、原译者、两名抽检者分别保持绑定。工作者只写项目内的结果 JSON。每次恢复先看 `get_host_request` 和 `get_window_status` 的 `in_flight`，不得重复派发在途任务。
3. 有 `call_groups` 时按每组任务 ID 调用一次 `reserve`，否则每次传入单元素 ID 列表。组内保留每个术语的全部单元和独立证据，也可拆成单项。`selection` 从实际工作者能力填入 `platform`、`model`、`tier`、`reasoning_effort`、`speed`，必须与请求相符。Codex 速度填 `standard`，Antigravity 填 `default`。
4. `cost` 用 `five`、`week` 表示本次预计消耗的各窗口百分点。`forecast` 用 `five`、`week` 表示其他未派发工作和最终验收的预计消耗，避免重复计入已经预留的调用。`seconds` 为从当前到最终验证的预计总墙钟秒数，包含本次工作和排队等待。先按同类实测分组估算，必要时扩大校准样本。面板未变化不代表免费。没有可信数据时只做校准，不能声称预测准确。系统在预计超额或超时时拒绝预留并保持原任务。剩余不足 15 个百分点时可由 `get_window_status` 的 `reserve_warning` 预警。
5. 只把 `reserve` 返回的精简数据交给工作者，原始任务保留在核心。精简翻译结果含 `task_id` 与 `translations`。每项含 `unit_id`，以及完整 `target_text` 或精修专用的 `edits`。例如 `{"unit_id":"…","edits":[["原片段","新片段"]]}`。锚点必须在现译中唯一且互不重叠。模糊定位、内容重构时用完整单元。其他任务沿用各自证据契约。合并调用仍返回每个任务各一份证据。
6. 宿主在 Python 调用外执行任务。使用 `accept` 逐一校验结果再结束预留。可选 `tokens` 只记录实际可见的 `input`、`cached_input`、`output`、`reasoning`。失败时用 `finish_host_call(project, worker, task_ids, failed=True)` 记录失败，重新读取缺少结果的 ID。刷新额度前仍保守扣留原预计消耗。切勿将过期或失败计为完成。超窗后确需继续，可在前一窗口到期且在途调用结束后传 `resume=True` 记录新窗口，原记录归档，续跑不计为单窗通过。
7. 任一章节任务提交后可再次调用 `advance_host_run(project)`。遇 `terminology_ready` 时人工批准后再继续。候选就绪后按 README 启动两轮不同种子的双人抽检，分别用相同的预留和提交流程，调用 `finish_host_spotcheck`。发生缺陷时按原流程修复、复审和闭环。最后依次执行 `build_project` 和 `validate_project` 并记录终点用量。

## 第二轮优化的启用方式

新项目可以选用下列配置。两个开关默认都关闭，旧配置的序列化结果保持不变。有待办的项目必须沿用原路由和工作者。请勿为旧归档补造指纹。

```python
from private_translate.host import (
    BookProfile, advance_host_run, single_window_routing, host_cycle,
    read_worker_packet, get_host_calibration, estimate_host_work,
)

def optimized_routing(platform, **terms):
    profile = BookProfile(platform, balance_sections=True, reuse_clean_terms=True, **terms)
    return single_window_routing(profile, fast_context=32000, fast_output=4096,
                                 strong_context=64000, strong_output=8192)
```

- `balance_sections` 用源文 UTF-8 字节数和每单元固定开销估计负载，从最长章起分配给当前负载最低的译者和审阅者。译文变化不改变分工，修复仍交给原译者。
- `reuse_clean_terms` 仅针对全书一致性修复后的重审。对全书重新扫描，逐词比较出现全集、译文、术语表、审查配置、关联问题和所有批次内容。上一轮必须有经校验、无问题、能按指纹核对的完整证据。只有新任务 ID 和全书目标哈希允许变化。证据丢失、变化或缺批时重新审查，已引用证据失效时阻止通过。整章复审、全书最终 PASS 和两轮双人抽检规则不变。

### 减少主控会话的输入

在宿主侧开独立的短会话，只传项目位置、当前阶段、工作者绑定和例外。已有长会话不会被 Python 自动清空。新项目先记录真实额度快照并调用一次 `advance_host_run(project, routing=...)`，将返回值保留在本地。后续只向主控显示 `host_cycle` 的简短清单，避免打印完整任务、历史和译文。对同一项目使用单写者。

```python
def cycle(project, bindings, observations, queue_after, tail, notices=(), usage=None):
    def plan(info):
        # bindings comes from actual available workers. Never copy a requested
        # model into an unverified worker's capability declaration.
        actual = bindings.get(info["worker_id"])
        if actual is None:
            return None
        quote = estimate_host_work(info, observations, remaining=queue_after(info), tail=tail)
        return {**actual, **quote} if quote else None

    return host_cycle(project, completed=notices, plan=plan, usage=usage)
```

1. `bindings` 按逻辑工作者 ID 查找实际的 `worker`、`platform`、`model`、`tier`、`reasoning_effort`、`speed`。首次可不传 `plan`，从 `deferred` 获取待绑定的角色和路线。主控可以合并同一时刻收到的通知。保持 `bilingual` 设置不变。
2. 每个 `dispatch` 条目只含实际工作者、任务包 ID、工序、项目内结果路径。将这些信息交给对应真实工作者。工作者自行调用 `read_worker_packet(project, packet_id, worker=worker)`，用本批次的短单元 ID 原样返回结果，禁止跨包引用。仅写入该条目的 `output` 文件，合并的一致性任务返回逐任务 JSON 列表。主控在 Python 调用外等待完成通知。
3. 初次读取会包含完整规则。只有同一工作者能确认当前会话仍可见该版本的完整规则时，才可传 `known_rules=上次返回的规则版本`。命中时返回 `use_loaded_rules`。工作者更换、版本变化或未传版本时重新下发。会话重启、压缩或记忆不确定时不要传该参数。双语文本、问题、现译、相邻段、格式标记和动态上下文每次都给出。
4. 将完成通知以 `dict(worker=实际工作者, packet_id=包ID, tokens=实际用量)` 传给下一次 `host_cycle`，可同时传 `usage` 记录新快照及可选的 `controller_tokens` 区间增量。用量不可见时省略。结果已落盘再发成功通知。明确失败用 `failed=True`，重试保留逻辑任务 ID 并更换包 ID。恢复时核对 `waiting` 列表，切勿重复派发。若状态为 `completion_required`，先补交对应包的完成通知。
5. 结果经原有 `submit_host_result` 校验后再推进。术语状态 `terminology_ready` 保持人工审批，批准后明确调用 `advance_host_run`。抽检使用原有 start 与 finish 接口，中间可用 `host_cycle` 收发。抽检修复、闭环、构建和验证沿用原流程。旧的直接预留接口仍可用，同一时间只用一种交接方式。

### 校准扣额

`get_host_calibration(project)` 从当前窗口相邻快照中提取同工序、同路线、完整落在区间内且两表均有可见变化的任务组。跨界、混合、失败或无计量的区间不用于报价。读数包含主控，仍应排除外部活动和采样滞后。需要跨窗口保留数据时，在窗口切换前另存汇总。

`estimate_host_work` 按同平台、模型、档位、速度和工序匹配样本，用较高观测值估算，超过平均大小的任务按输入比例放大。它给出保守的串行工期参考。调用者的 `queue_after(info)` 提供尚未预留的其余工作描述，排除当前组及已有预留。每份描述含与 `info` 相同的路由、工序和输入估计。`tail` 用 `five`、`week`、`seconds` 纳入未列出的修复复审、抽检、人工步骤、在途等待及余量。

缺少同类校准数据时返回 `None`，示例中暂停该组。单独做校准时，宿主可显式提供有界的正数预留与剩余预测。超过预算的组进入 `deferred` 并标记 `at_risk`。不能从 token 或估算任务大小直接推出订阅额度。

## 第三轮优化与宿主事件接入

在独立新项目创建路由时可选 `BookProfile(platform, balance_sections=True, reuse_clean_terms=True, compact_handoff=True)`。已有请求保持原设置。这个开关同时启用术语分批并发、紧凑任务包和工作者上下文检查，需搭配 `host_cycle` 或 `handle_host_event` 使用。实际模型和思考强度沿用原路线。

### 让宿主处理常规完成通知

在首个 `advance_host_run` 之后，以及每次收到一个或多个已验证的工作者完成通知时，串行调用一次下列函数。通知中的工作者身份应由宿主确认，不能从结果 JSON 猜测。

```python
from private_translate.host import handle_host_event

def on_ready(project, notices, snapshot, select_and_quote, queue_worker, slots):
    return handle_host_event(
        project, completed=notices, usage=snapshot,
        plan=select_and_quote, enqueue=queue_worker, max_in_flight=slots,
    )
```

- `select_and_quote(info)` 沿用上一节的工作者绑定和预算，再提供 `context_tokens`，填入实际工作者当前已占的上下文或可靠上界，包括系统指令、工具和历史。可另传更低的 `context_limit`。首次输入估计按完整规则计算，另留模型输出上限。不要把累计计费用量当作当前上下文。无法估计时省略该字段。
- `queue_worker(job)` 由宿主提供。只将任务交给已绑定的工作者并立即返回，确认入队才返回 `True`。工作者按上一节读取和写回结果。核心不调用外部模型，也不会在 Python 中等待。没有事件回调能力的宿主可以继续手动调用 `host_cycle`。
- 返回 `None` 表示常规通知已由本地处理。其余返回值交给主控。若出现 `check_delivery`、异常或进程重启，先用不传 `plan` 的 `host_cycle(project)` 核对 `waiting` 和实际队列，确认未送达才报告失败。不得直接重复派发。
- 出现 `context_unknown` 或 `context_full` 时，当前组未预留。获取准确读数，或在宿主支持时让原工作者压缩无关历史，然后重读任务和完整规则。不能通过更换实际工作者或删去原文来满足预算。新接口不能自动清空宿主会话，实际节省需要独立测量。
- `terminology_ready`、`spotcheck_pending` 和抽检 `results_ready` 保留原有人工审批及抽检流程。多批术语按类别使用各自路线，全部结果通过校验后统一写入提案。部分返回时保留其余任务 ID。

### 紧凑任务包

- 术语位置表 `locations_by_number` 中每行是节 ID、单元 ID。`location_counts` 中的数字对代表位置编号和出现次数。首处位置也可引用该编号。仍按原文词条逐一返回提案。
- 译文格式标记 `marks_by_type` 的首项标明列定义，其余内容按 `mark_columns_by_type` 的列顺序读取。修复时，`first_120_of` 和 `last_120_of` 分别引用同批单元原文和现译的开头、结尾各 120 字符。只有两侧节选都完全相同时才引用。
- 章审可用 `bilingual_columns` 定义每一行 `bilingual_rows` 的单元、原文、现译顺序。每行均须独立审校。`possible_term_conflicts` 提供已批准术语的核查线索，仍需判断语义。禁止机械替换。
- 全书一致性任务共享的要求保存在 `shared_task_fields`，每个任务分别继承全部字段，按各自的 `unit_ids` 顺序检查并独立提交证据。短 ID 仅在本次派发中有效。

### 复用已人工决定的词条

在 `create_project` 后、首次推进前，可显式调用 `seed_terminology_decisions(project, previous=旧项目路径)`。仅接受同一语言、同一格式、相同原文件字节且旧项目源文校验通过的副本。目标必须尚未开始且术语表为空。导入已有批准和拒绝决定，重新发现出现位置。冲突时停止导入。不会把新提案改成已批准，节选本也不会自动继承整书的术语决定。

## 第四轮连续工作者交接

仅在新工作区启用。保留已有工程的路由、待办 ID 和工作者绑定。以下配置可在两个平台分别使用，实际模型、思考强度与权限仍由原路由决定。

```python
profile = BookProfile(platform, balance_sections=True, reuse_clean_terms=True,
                      compact_handoff=True, continuous_handoff=True)
```

使用前文的 `host_cycle` 或 `handle_host_event`。宿主负责提供真实会话信息与额度读数。不要将原始任务直接投递给连续工作者。

1. 在原有 `plan(info)` 返回值中补充 `session_id` 和准确的 `context_tokens` 上界。会话标识是实际工作者当前连续上下文的唯一标识，同一工作者压缩、重启或丢失规则后换新标识，不改 `worker`。不同角色禁止共用。可设 `max_session_packets` 控制连续批数，达到上限后返回 `session_limit`，任务仍待派发。首次对照可用 3 批，实测有余量才试 5 批。
2. 仅当上下文采样已覆盖上次收件及工具交接时，传 `context_through=info["last_packet_id"]`。否则系统按上次上下文、完整包估计和已知输出量推算占用下限。输出缺测时预留输出上限。当前包始终按完整规则与输出上限检查，触及预算先延后派发。宿主仍需计入自身指令和工具开销。
3. 连续模式优先处理同一章节。已绑定的工作者只有在自身仍保留前一包全部规则、且上一个已完成的包 ID 等于 `job.get("continue_from")` 时，才在读取时传该 ID。否则省略，重新读取完整规则。旧模式的 `known_rules` 无法单独触发连续模式的省略。没有确认收件、规则有变、跨类型或跨会话均需完整读取。

```python
previous = job.get("continue_from")
packet = read_worker_packet(
    project, job["packet_id"], worker=job["worker"],
    continue_from=previous if rules_still_loaded and previous == last_completed_id else None,
)
```

4. 只写 `job["output"]`。译者按 `output_contract` 返回全文或对当前译文的唯一、无重叠局部替换。保护标记在源文内逐个保留。若出现 `mark_id_template_index`，每对值是本单元标记 ID 和 `mark_templates_zero_based` 从零开始的索引。模板保存链接、属性和节点细节。题名、邻文、术语及质量规则仍适用。任何 `read_also` 提示均需结合语境判断，不能据此自动改译或直接认定存在缺陷。
5. 章审和复审逐行读取全部 `bilingual_rows`，按本包次序在 `reviewed` 中列全短 ID。`issues` 的每个数组依次包含单元 ID、类别、严重度、说明、修改建议。无问题时才返回空数组。只返回 `task_id`、`reviewed`、`issues` 和文字 `summary`。宿主从哈希校验后的原包还原审校者、译者、章节及摘要哈希，再核验正文版本和完整证据。缺项、乱序、越界或内容过期均不能通过。修复仍交给原译者，修复后复审整章。
6. 同一章的审校和修复小批次仅在重新组包、核对覆盖顺序并复算原生任务预算后才可合并。输出空间仍按完整修复文本预留。审校合并时另估每单元一条问题的输出空间，实际问题条数不设上限。提交通知后再取下一包，避免主控读取正文。无论是否复用规则，全书一致性、独立双人抽检和验收条件都保持不变。

## 第五轮修复、复审与收件预检

在独立新工程使用下列设置。已有项目继续按保存的路由和待办 ID 运行，不在中途更换协议。Codex 和 Antigravity 的模型、思考强度、原译者归属和审校独立性保持不变。

```python
profile = BookProfile(platform, balance_sections=True, reuse_clean_terms=True,
                      compact_handoff=True, continuous_handoff=True, efficient_refinement=True)
```

译者与章审工作者默认每段连续上下文最多 5 包，仍先受上下文和额度预算限制。可在 `plan` 中用 `max_session_packets` 调整。出现 `session_limit` 时先让原工作者建立新的干净上下文，换 `session_id` 并完整重读规则。不更换 `worker`，不得把老会话当成新会话继续计量。

### 原译者修复

逐项核对原文、现译、术语、相邻文本和审校意见。若给出 `issue_columns`、`adjacent_columns`，按对应列名解释数组。局部修复优先返回如下结构。示例中的短 ID 仅属于当前包。

```json
{
  "task_id": "<本包任务 ID>",
  "changes": [
    ["u1", "独一的旧片段", "修订后的片段"],
    [["u2", "u3"], "原有术语", "核定译法"]
  ]
}
```

每项都相对于未经本次修改的原始现译。必须覆盖全部指定单元。跨单元共用修改时逐处确认义项和上下文，每个原片段须在各自单元唯一且不得重叠。宿主拒绝不唯一、重叠、超出范围、漏项和保护标记损坏。歧义或大范围改写可回退到原来的 `translations` 列表，逐单元给出 `target_text` 或精确 `edits`。审校建议不会自动套用。

### 首审和完整复审

每轮读取全部双语行。存在 `inline_marks` 时按包内图例读取短标记，引用到意见中的标记将被还原。发现字面冲突、往返不一致或打包无收益时沿用原标记。译者修复包仍用原始标记。可用 `"reviewed": "u1 u2 u3"` 按原顺序明确列出每一个单元，旧版数组仍有效。范围表达、计数或省略均无效。`issues` 和 `summary` 必须保留。命名、双关和概念对举提示只供核查。整章复审、全书一致性、两次双人抽检和缺陷闭环均照常执行。

### 避免错误文件引发空等

工作者写完自己的 OUTPUT 后，可在同一次本地工具调用中运行只读的 `preflight_worker_result(project, packet_id, worker=worker)`。只向工作者返回检查状态和简短诊断。收到 `ready` 即可通知主控，预检本身不入库，也不释放预留。正式收件始终重新校验文件，防止检查后内容变化。合并交付的多个结果先全部通过校验，再开始写入。

```python
from private_translate.host import preflight_worker_result, handle_host_event

check = preflight_worker_result(project, job["packet_id"], worker=job["worker"])
if check["status"] == "ready":
    gate = handle_host_event(
        project, completed=[{"worker": job["worker"], "packet_id": job["packet_id"]}],
        plan=select_and_quote, enqueue=queue_worker, notify_correction=notify_original_worker,
    )
else:
    notify_original_worker(check)
```

第五轮的 `host_cycle` 与 `handle_host_event` 在正式收件时自动预检。若文件不可用或格式、字段、覆盖不合法，返回 `correction_required` 及 `corrections`。通知回调由宿主提供，应立即将诊断交给原工作者，不另派任务或等待。不接回调时由主控读取返回值。只修正原 OUTPUT，沿用原包和预留重新报送；不要等下一包或标记任务失败。任务过期、工作者身份不符、输入包损坏等冲突需先核对状态。宿主不会猜测缺失的译文、修改内容或自动补括号。

## 验收

中期目标是十万词全流程不超过 4 个五小时额度，即每万词最多 40 个百分点。最终目标仍为一个完整额度。分窗记录当前平台每个窗口的实际消耗，跨刷新单独分段，计入开场、主控、人工审批等待、修复和最终验收。区分累计额度、实际经历的窗口数与经过时间。工作包估算量仅用于比较交接开销，不可直接换算订阅额度。用同一段落匿名对比重大误译、漏译、概念与结构错误，逐条裁决新增问题后再扩大试验。

目标为约十万英文词、单语输出，在同一五小时窗口和可用周额度内完成。预算建议给初翻与精修 135 分钟、55 个五小时额度百分点，其他流程 130 分钟、30 个百分点，另留 35 分钟和 15 个百分点。该预算需要平台独立实测。多窗口、使用额外额度、仅处理预译稿、缺少最终证据均不能计为单窗成功。质量对照应由独立人员盲审，尤其检查核心概念、否定范围、论证、引用、注释和漏译。
