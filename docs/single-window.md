# 单平台五小时翻译

本模式适用于从英文原稿开始的独立运行。两端各用自己的项目、额度和实际工作者。核心不会联网、自动购买额度、重置窗口或切换后端。模型名称来自宿主明确选择。已有待办用 `get_host_request` 恢复原 ID、原路由和审阅身份。

## 可读初版与按需精修

十万英文词的初版目标是一个平台的一个五小时额度，后续精修目标为两个额度。两段均须单独实测。新书按下例选择初版。旧项目和已有待办沿用原路线，首次调用省略 `phase` 仍执行完整严格流程。

```python
from private_translate.host import (
    BookProfile, advance_host_run, get_draft_progress, get_host_request,
    record_host_usage, single_window_routing,
)
from private_translate.core.pipeline import validate_draft

def begin_draft(project, platform, snapshot, *, difficult=(), polysemous=()):
    profile = BookProfile(platform, translators=1, reviewers=1,
                          compact_handoff=True, continuous_handoff=True,
                          efficient_refinement=True, reuse_clean_terms=True,
                          difficult=difficult, polysemous=polysemous)
    routing = single_window_routing(profile, fast_context=32000, fast_output=4096,
                                    strong_context=96000, strong_output=8192)
    record_host_usage(project, platform=platform, **snapshot)
    return advance_host_run(project, routing=routing, phase="draft")
```

示例使用一个连续译者以减少重复启动。按实际宿主能力设定预算。两个平台各建独立工作区。项目创建后、第一次推进前记录真实读数。使用下文的 `handle_host_event` 接收完成事件、预检并派发下一包。普通交接无需主控模型阅读正文或逐包确认。每个译者同时只保留一个待办。将工作者直接绑定到结果路径。连续会话默认最多五包，遇上限先换同一工作者的干净上下文，实际占用优先。按需通过 `plan` 设定 `max_session_packets`，不得虚报余量。

1. 初版保留全部候选，优先处理书中概念、指定的疑难和多义词、出现至少八次的词以及跨至少三章且出现至少五次的词。首次指定的疑难或多义词在原文中出现时，即使未达到发现门槛也会补入。已批准词沿用。低频候选留到精修。术语工作者读取 `term_columns`、`term_rows` 和规则，按原序返回 `{"task_id":"…","rows":[["原词","拟译"]]}`。在 `terminology_ready` 人工审批，继续时调用 `advance_host_run(project)`。未批准提案不会锁入正文。
2. 初译包按 `source_columns` 逐行读取全部 `source_rows`，结合 `term_rows`、章节、邻段和 `read_also` 自查概念、条件、否定、模态及引语归属。按原序返回 `{"task_id":"…","rows":[["u1","译文"],["u2","译文"]]}`。这里只描述 `read_worker_packet` 的连续工作者协议。直接提交原生宿主结果仍使用原任务契约。
3. 漏项、空译、保护标记损坏及整段照抄至少五十个外文词会被拦截。宿主收件时核对长度、外文残留、数字、相邻异文同译及已批准术语。单译者优先使用下文的连续交接接口。遇到纠错提示时由原译者核对，每次核对仍占用工作者时间和额度。
4. 导出前再次扫描全稿。原文、译文及提示完全相符的已核对项保留说明，跨包新增问题及未在包内核对的提示再交给该章原译者定向核对一次，修复包沿用第五轮协议。在 `draft_ready` 暂停。用 `validate_draft(project)` 查看单语文件路径、未消除提示、保留说明及是否仍是工作区当前版本。初版文件名含 `.draft`，记录位于 `qa/draft.json` 和 `qa/draft-controls/`。自动检查无法证明语义无误。普通恢复沿用 `get_host_request` 的任务 ID，不指定新阶段。不得在任务未完成时切换阶段或换模型配置。
5. 收到初版后记录真实终点读数。用 `get_draft_progress(project)` 查看可译词数、已翻译词数、当前窗口读数和按工序分类的预留调用数。全新窗口有正增量及已译词数时才提供 `linear_five_points`，按当前窗口已用百分点和词数外推，包含开场但没有额外估计将来的纠错。它可能受显示延迟和其他账户活动影响。仅已完成初版且包含开场、审批、修复和导出的实际首尾读数能作为单窗验收依据。
6. 启动精修时显式调用 `advance_host_run(project, phase="refine")`。沿用初版的原译者及路由，先补提未处理的术语，再对已译正文执行完整独立章审、修复、复审和一致性检查。按原流程连续通过两轮不同种子的双人抽检，最后执行 `build_project` 和 `validate_project`。精修另存文件，初版不会覆盖正式输出，初版的检查记录也不能替代正式证据。

### 单译者连续交接

完成术语审批并推进到初译后，宿主可以使用 `draft_exchange`。首次请求返回一包。此后译者只写指定的结果 JSON，宿主收到落盘完成事件后调用一次接口，完成预检、提交、推进和下一包读取。直接把返回的 `view` 和输出路径交给绑定的译者，避免在主控对话里再次打印正文。接口不启动工作者，不等待文件，也不提供后台事件监听。宿主需要接入完成事件才能省去轮询。

```python
from private_translate.host import handle_draft_event

def on_draft_event(project, plan, enqueue, worker, session_id, *, completed=None, usage=None,
                   tokens=None, next_session=None):
    return handle_draft_event(project, worker=worker, session_id=session_id, plan=plan,
                              enqueue=enqueue, completed=completed, usage=usage, tokens=tokens,
                              next_session=next_session)
```

在初译前新建独立短主控会话，单独绑定译者。把上例注册到本地完成事件，向主控和外层对话只传阶段切换及需要处理的异常。该接口在 `draft_exchange` 之上完成交付，二者任选其一。同一完成事件只提交一次。Python 不会自行创建或清空模型会话。

### 第九轮的会话交接

默认仍按每个译者会话最多五批执行。三批对照组在 `plan` 中设置 `max_session_packets=3`。每次落盘都由本地宿主采集用量、核对交付并记录事件。无需唤醒模型轮询。到达审批、异常或导出节点时再读 `get_draft_progress(project)`。其中 `translation_packets_per_session` 按首次登记顺序统计本窗口各连续初译会话的预留包数，包含尚未交付的预留，不计就地纠错次数。真实额度以平台读数为准。

- 宿主支持独立会话时可传入 `next_session(info)`。仅在上一包已经成功提交、没有在途任务、唯一阻碍是 `session_limit` 或 `context_full` 时调用。回调只返回同一译者已准备好的 `(新会话 ID, 新 plan)`，不得派发正文。若新上下文尚未就绪，返回 `None` 并按原流程处理。不要通过更换 ID 模拟清空历史。
- 核心只尝试一次冷启动，重新校验模型、思考强度、上下文与剩余额度。新会话从完整规则开始。启用该回调时，`enqueue` 按事件中的 `session_id` 投递，并为下一次完成事件保存对应的 ID 和 plan。若交接失败，先查 `get_host_request` 和原预留状态，不要重复提交上一包。
- 新初译任务把排版所用的标记相对路径留在原始文档中，保留标记顺序、节点和子路径。既有待办按原快照恢复。仍按章分批，原文段落不会为凑批拆开。
- `prior_usage_examples` 最多给出四条前文译例。仅选取标记对应、已有译文且译法唯一的书名或概念。超过输入预算就省略。已批准术语优先，其他译例仅供参考。发现同名异译时原译者可改正或说明区分理由。类比中明确把作者的两项推论归给被引者时必须改正。其他归属和引文边界仍需结合原文审读。

- 本地 `enqueue(event)` 将新包或首次有明确范围的纠错交给同一译者，确认入队后立即返回 `True`。正常交接时上例返回 `None`，主控无需读包或再次推理。重复纠错、结构异常、预算不足、会话到限和最终完成会返回简短状态。`check_delivery` 表示入队未确认，先核实原 ID，禁止盲目再发。
- 看到 `must_fix` 时，必须在 `updates` 中修正相应行。解释不能代替修正。独立外语引文须提供完整中译，可附原文。成对排版并已有括号中译的两行诗仍保留核对提示。后文仅解释词义不能替代中译。对于先引入他者、再追问“是什么或是谁”的段落，译者应保留概念的开放性。程序只匹配有限的明确误译，其他语义问题仍需审校。
- 只有采样确实覆盖上次收件时才填 `context_through`。若仅取得上一个包送入前的实际占用，可把它连同工具开销填入 `context_tokens` 并注明 `context_before_packet` 为该包 ID。仅限该包一次成功交付、没有额外重试或未计入的工具轮次。程序仍预留那一包的完整输入和输出。测量缺失时不要推测，继续使用原有保守预算。
- 仅在连续会话准确命中相同规则时，省去重复的初版指令。标题、邻段、术语及本包检查提示继续逐包发送。`keep_raw_html_templates_zero_based` 中每个字符串都是需保留的原始 HTML 行内标签，索引从零开始，与普通模板使用相同引用方式。
- 初版术语提案在同一模型和思考档位内按完整任务输入及输出预留装包。术语原文、出现位置、上下文快照及人工审批要求保持不变。

- `plan(info)` 沿用下文的真实路由、预算、上下文与预测，返回的工作者和会话必须匹配。首次省略 `completed`。在同一活跃会话中交回刚完成的 `packet_id` 才能复用规则。只在得到 `dispatch` 时交付新包。已有 `waiting` 时先核对交付状态，丢失上下文则用 `read_worker_packet` 冷读原包并通过 `host_cycle` 收件，下一包使用新会话 ID。遇到 `deferred` 检查原因，禁止通过改写会话 ID 虚报余量。术语、并发项目和精修仍走原接口。
- 看到 `inline_marks` 时按包内说明原样复制短标记。宿主还原后逐行校验。正文或其他字段与短标记冲突时使用原标记。`template_by_mark_id_0_based` 的数组下标是本行标记 ID，元素指向该包的标记模板。模板保留链接和原始属性。
- 收件返回 `correction_required` 且附带 `allowed` 时，只能修改其中的行。在原结果路径写入例如 `{"task_id":"…","updates":[["u2","修正译文"]],"retained":{"u1":"引文照录原版页码。"}}`，再以同一个包 ID 通知宿主。未更改的行沿用上一次结构校验通过的候选稿。每次写全仍需保留的理由，全部消除可省略 `retained`。保留完整 `rows` 的重交方式也会检查越界改写。格式错误、缺行等导致尚无有效首稿时先重交完整结果。独立 `preflight_worker_result` 仅预览，不保存基线，通常可省去。
- 长段落只改几处时，可在同一 `updates` 内使用片段替换，例如 `[["u2",[["1948年1月号","1948年1月"]]]]`。每个旧片段必须在该行上一次有效候选稿中恰好出现一次，同一行的多处替换不得重叠。沿用该包的标记格式。若无法唯一定位或需重译，请返回该行全文。核心先还原全稿，再检查结构、术语及所有必改项。
- 年月日、讲次和章次按类型及出现次数比较，余下数字另算。普通日期 January 1948 对应“1948年1月”，刊物的 January 1948 number 可译为“1948年1月号”。程序不会增删“号”。局部提示负责提醒译者辨别语境，数值相符不能证明文字、引文归属或论证关系正确。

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

`polysemous` 和 `difficult` 填写项目中已识别的英文源词，例如有歧义的 sense 和需要主模型处理的核心概念。按忽略大小写的完整词条匹配，疑难标记优先。直接进入严格流程时它们仅调整已有词条的派发。初版额外检查原文中的指定词并补充候选。两种流程均保留人工审批。候选类别 `proper_name`、`simple`、`bibliography`、`index`、`abbreviation` 走低档。对应正文由主模型翻译，独立完整审校在精修阶段执行。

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

初版从英文来源开始计量，截止到单语输出生成、格式验证和终点用量采样。建议先以十万词初译 78 点、核心术语 4 点、调度 3 点、定向纠错 5 点和余量 10 点规划。初译对应每万词 7.8 点。以上为待验证的预算。时间不得超过五小时或账户剩余窗口，且需有足够周额度。多窗口、使用额外额度、仅处理预译稿或缺少终点读数都不能计为单窗成功。

深度精修从明确启动时另计，目标为两个五小时额度以内，计入补充术语、章节和全书审校、修复复审、抽检闭环及正式构建验证。分平台、分窗口记录首尾差值，计入开场、主控和人工等待。工作包估算量仅用于比较交接开销。质量对照应由独立人员盲审同一段落，重点检查核心概念、否定范围、论证、引用、注释和漏译。逐条裁决新增问题后再扩大试验。
