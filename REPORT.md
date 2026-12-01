# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Tran Duong Trung Tinh · **MSSV:** `2A202603488` · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4.1`, `MODEL_FAST=gpt-4.1-mini`

## 0. Đọc repo (mục 0.1)

1. **`kb/llm.py`:** Benchmark công bằng vì cả 6 hệ thống dùng chung một hàm `llm.chat()`, cùng `MODEL_STRONG` cho generator và cùng `ANSWER_SYSTEM` / `generate()` trong `kb/flat_rag.py` — chỉ thay đổi `context`. Cache `out/cache/llm_cache.jsonl` lưu kèm `sec` gốc và phát lại vào `Usage.seconds` khi cache hit để latency giữ đúng bản chất. Trong `imap()`/`pmap()`, mỗi thread con reset bộ đếm thread-local `_local.usage` rồi gộp lại (`_merge`) vào `Usage` của thread cha dưới `threading.Lock`.
2. **`kb/crawl.py`:** Mỗi tệp `data/raw/*.md` có front-matter gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`, cộng thêm `slug` và `markdown` khi nạp qua `read_page()`. `prev`/`next` và `links` dùng cho `tool_follow_links` (Part 3) và cạnh `NEXT`, `LINKS_TO` (Part 5); `symbols` dùng để thống kê API (Part 1) và tạo cạnh `MENTIONS`, `MEMBER_OF` (Part 5).
3. **`data/questions.json`:** 25 câu hỏi thuộc 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: `flat` sẽ gặp khó ở `conflict` (`q11`), `multi_hop` và `cross_component` do dữ kiện rải rác ở nhiều trang không đồng thời lọt vào top-6 chunk.

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---|---|---|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng** | **110** |

- Trang dài nhất: `graph-nexus-timeline-js-api` (41,246 ký tự) · Trang ngắn nhất: `examples-teammessages` (105 ký tự).
- Số cặp gần trùng (Jaccard shingle 5 từ $\ge 0.5$, khác section): **16 cặp** (tất cả đều là `timeline-js-*` ↔ `timeline-react-*`, cao nhất `handling-time` đạt `0.978`).
- Top symbol (trong 266 symbol duy nhất): `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Graph.neighbours` / `Chart.setProperties` / `Chart.merge` / `Chart.expand` / `Chart.options` (6).
- **Nhận xét:** Retrieval mức chunk gặp 3 trở ngại chính: (1) 16 cặp gần trùng `timeline-js` / `timeline-react` dễ chiếm hết slot top-k; (2) thông tin ràng buộc và mâu thuẫn nằm rải ở các trang tách biệt (`pdf-export` vs `about-security` và `third-party-libraries`); (3) một số trang API rất dài (34K–41K ký tự), cắt cứng dễ làm rách code block hoặc mất ngữ cảnh mục.

## 2. Chunking, BM25, flat RAG

`fixed` sinh **499 chunk** (trung vị 1200 ký tự); `heading` sinh **808 chunk** (trung vị 386 ký tự, max 3577). Trên toàn bộ 23 câu có gold page, recall top-6 trung bình của `fixed` là **0.920** (19/23 đủ toàn bộ gold) và `heading` là **0.935** (20/23 đủ):

| Câu hỏi | Loại | Gold page | `fixed` top-6 có đủ gold? | `heading` top-6 có đủ gold? |
|---|---|---|---|---|
| `q01` | `single_hop` | `graph-nexus-integrations-webgl` | Có (1.00) | Có (1.00) |
| `q04` | `single_hop` | `basics-combos`, `basics-layout-basics` | Có (1.00) | Có (1.00) |
| `q09` | `cross_component` | `basics-map-mode`, `basics-combos` | Thiếu 1 (0.50) | Thiếu 1 (0.50) |
| `q10` | `cross_component` | `features-3d-view`, `basics-map-mode` | Thiếu 1 (0.50) | Thiếu 1 (0.50) |
| `q11` | `conflict` | `features-pdf-export`, `about-security`, `third-party-libraries` | Thiếu 1 (0.67) | **Đủ 3/3 (1.00)** |
| `q18` | `multi_hop` | `about-deprecation-process`, `installing-upgrading` | Thiếu 1 (0.50) | Thiếu 1 (0.50) |

Breadcrumb (`Title > H2 > H3`) gắn lại tiêu đề trang và đường dẫn mục vào từng đoạn ngắn nên các đoạn cụt như `## Dependencies` vẫn khớp được từ khoá chủ đề (`PDF Export`), giúp `q11` tăng từ 0.67 lên 1.00. `tokenize()` tách `camelCase` và `dotted.names` (`GraphNexus.webGLSupport` → `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp câu hỏi tự nhiên khớp chính xác tên hàm API dù người dùng không gõ nguyên tên symbol.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng bước 1) | 1 | `answer(...)` | Judge đánh giá `sufficient=True` ngay từ top-4 ban đầu |
| (câu dùng `follow_links`) | 0/25 câu | *(không có câu nào kích hoạt `follow_links`)* | Top-4 `heading` BM25 đã đủ mạnh ở 23/25 câu nên `gpt-4.1-mini` dừng bước 1 |
| `q24` (unanswerable) | 3 | `search("commercial Nexus license cost per developer seat")` (+1) → `search("commercial Nexus license cost")` (+3) → lặp lại (+0) | Bị kẹt (hành động không thêm evidence mới, `sufficient=False`) |
| `q25` (unanswerable) | 2 | `search("install Nexus in Svelte")` (+1) → `search("install Nexus in Svelte")` (+0) | Bị kẹt (`sufficient=False`) |

**Chi phí so với `flat`:** `agentic` gọi trung bình **2.1 lượt LLM/câu** (`+1.1` lượt fast judge/câu), tiêu thụ `1690 in / 122 out` token (`977.4 / 63.4` ở `gpt-4.1-mini` + `712.5 / 58.2` ở `gpt-4.1`) so với `flat` (`1000 in / 66 out` ở `gpt-4.1`). Nhờ khởi đầu `k=4` thay vì `k=6` và dồn judge sang model `fast` rẻ hơn 5×, chi phí/câu của `agentic` là **`$0.0024`** (tương đương `flat` **`$0.0025`**), nhưng độ trễ tăng gấp đôi (`2.67s` vs `1.32s`). Lưu ý ở `q11`, judge nhanh đánh giá `sufficient=True` chỉ sau khi thấy 1 phía (`PDFKit`), dừng ở bước 1 nên bỏ sót trang đối lập (`recall=0.67`, `score=0.5`).

## 4. Compiled wiki

- Dòng `CONFLICT:` trích nguyên văn từ `data/wiki/export.md` và `_lint.md`:
  > `CONFLICT: [graph-nexus-features-pdf-export] says the PDF writer is integrated and requires no additional imports; [graph-nexus-integrations-third-party-libraries] and [graph-nexus-about-security] specify that Nexus PDF export uses PDFKit and (optionally) SVG-to-PDFKit, third-party libraries under MIT License.`
- Kiểm tra trên trang gốc: hoàn toàn chính xác. `data/raw/graph-nexus-features-pdf-export.md` (`## Dependencies`) khẳng định *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*, trong khi `data/raw/graph-nexus-about-security.md` và `data/raw/graph-nexus-integrations-third-party-libraries.md` đều ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit"*. Ngoài ra `find_near_duplicates()` gom đúng **16** cặp `timeline-react-*` → `timeline-js-*`.
- Chi phí index wiki (`out/index_costs.json`): **132** lời gọi, **216,528** token vào / **52,066** token ra (`$0.4653`, `608.7s`).

## 5. Knowledge graph

Tổng cộng **1,290 node** và **4,848 cạnh** (`110` lời gọi, `116,969` token vào / `82,237` token ra, `$0.8918`):

| Lớp | Node (theo loại) | Cạnh (theo quan hệ) |
|---|---|---|
| `deterministic` | `Symbol` (266), `Page` (110), `Section` (11), `Object` (11) | `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) — tổng **1,242** |
| `llm` | `Value` (209), `Feature` (196), `Option` (175), `Component` (89), `Method` (86), `Library` (69), `Event` (43), `Mode` (25) | `CONFIGURED_BY` (313), `PART_OF` (305), `REQUIRES` (289), `DEFAULT_IS` (118), `ALTERNATIVE_TO` (68), `INCOMPATIBLE_WITH` (59), `REPLACED_BY` (20), `IGNORES` (11) — tổng **1,183** |
| `derived` | *(dùng lại node trên)* | `MENTIONED_IN` (1,477), `RELATED` (946) — tổng **2,423** |

- **Tỉ lệ triple bị loại (34 / 1,217 = 2.79%):** sai ontology (`relation not in RELATIONS`) **1.73%** (21), sai evidence **1.07%** (13), ép kiểu lạ về `Feature` 1 triple.
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode [graph-nexus-features-3d-view]` (`"Map mode is always 2D: view3d is ignored while a map is shown."`)
  2. `centrality metrics -[IGNORES]-> self links [graph-nexus-features-self-links]` (`"The centrality metrics ... don't consider self links in their calculations"`)
  3. `aggregateLinks -[IGNORES]-> chart.serialize [graph-nexus-features-aggregate-links]` (`"When saving your chart using chart.serialize, link aggregation is ignored."`)
- **1 triple sai lọt qua bộ lọc:** `lens -[REPLACED_BY]-> closed groups [graph-nexus-timeline-js-migration]`. Model đảo ngược chiều `REPLACED_BY` (thực tế `closed groups` bị thay thế bởi `lens`), nhưng lọt qua bộ lọc vì trích dẫn `"If there are too many rows to label, instead of groups users can now open and close the lens."` khớp nguyên văn trên trang — `evidence_ok()` chỉ kiểm tra trùng từ/chuỗi chứ không kiểm tra hướng ngữ nghĩa.

## 6. GraphRAG

- **`q11`:** Subgraph 2-hop chứa **246 node, 556 cạnh** (57 trang), gồm đủ 3 trang gold. Sau `textualize()`, top-6 trang giữ được **cả 3/3 trang gold** (`features-pdf-export`, `about-security`, `third-party-libraries` cùng `basics-architecture`, `rollup`, `timeline-js-export`), ngang độ phủ với `flat` top-6 (3/3). Tuy nhiên cả `flat` và `graph` đều chỉ đạt `0.5` điểm vì generator ưu tiên kết luận có dùng `PDFKit` thay vì nêu rõ mâu thuẫn.
- **Bỏ hub cut-off (`HUB_DEGREE = 40`):** Kích thước subgraph `q11` tăng gấp đôi lên **508 node, 1,628 cạnh**, chất lượng trả lời giữ nguyên (`score = 0.5`, ngữ cảnh vẫn giữ ở 2,635 token do giới hạn `MAX_FACTS=40` và `MAX_PAGES=6`), nhưng thêm nhiễu từ các hub bậc cao.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 44% | 0% | 1.56 | 1.0 | 52 / 64 | 0.0006 | 0 |
| flat | 96% | 93% | 1.32 | 1.0 | 1000 / 66 | 0.0025 | 0 |
| agentic | 96% | 92% | 2.67 | 2.1 | 1690 / 122 | 0.0024 | 0 |
| wiki | 74% | 98% | 1.38 | 1.0 | 2107 / 73 | 0.0048 | 0 |
| graph | 92% | 77% | 1.38 | 1.0 | 2592 / 59 | 0.0057 | 0 |
| hybrid | 94% | 96% | 1.31 | 1.0 | 2692 / 66 | 0.0059 | 0 |

*Ghi chú: 25 câu, `MODEL_STRONG=gpt-4.1`, `MODEL_FAST=gpt-4.1-mini`, giá `strong 2/8`, `fast 0.4/1.6` USD / 1M tokens. Indexing cost: `wiki` `$0.4653` (132 calls), `graph` `$0.8918` (110 calls).*

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 50% | 75% | 75% | 50% | 75% | 75% |
| conflict (n=1) | 50% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 67% | 100% | 100% | 100% | 100% | 100% |
| multi_hop (n=4) | 38% | 100% | 100% | 75% | 100% | 100% |
| single_hop (n=13) | 46% | 100% | 100% | 65% | 92% | 96% |
| unanswerable (n=2) | 0% | 100% | 100% | 100% | 100% | 100% |

1. **Hệ thống thắng theo loại câu:** `flat` và `agentic` đạt **100%** ở cả 4 nhóm `single_hop`, `multi_hop`, `cross_component`, `unanswerable` (vd `q19` `flat` trúng `upgrading`, còn `graph` đánh rơi khỏi top-6 sau `textualize` nên 0.0 và chỉ được `hybrid` cứu lại `1.0`; riêng `hybrid` ở `q03` thiếu từ `"force-directed"` nên `0.5`). `wiki` thắng tuyệt đối ở `conflict` (**100%** ở `q11` nhờ thẻ `CONFLICT:` biên dịch sẵn) và dẫn đầu ở `q07` (`1.0` vs `0.5` của các hệ khác bỏ sót `betweenness`), nhưng thua nặng ở `single_hop` (`65%`, `q01`/`q04`/`q15`/`q19`/`q23` đều `0.0`) và `q21` (`0.0`).
2. **Recall vs accuracy:** Recall cao **không đảm bảo** accuracy cao. `wiki` có recall cao nhất (**98%**) nhưng accuracy thấp nhất nhóm RAG (**74%**) do nén ≤10 fact/trang làm rơi tên hàm và giá trị cụ thể (`q01` nhầm sang `GraphNexus.info()` thay vì `GraphNexus.webGLSupport()`, `q21` mất danh sách 17 ngôn ngữ WebGL). Ngược lại, `flat` ở `q09`, `q10`, `q18` có `recall=0.5` nhưng vẫn đạt `score=1.0` vì một trang đã chứa đủ ý cốt lõi được hỏi.
3. **Điểm hoà vốn:** `flat` tốn **$0.00253/câu**, trong khi `wiki` tốn **$0.00480/câu** (+`$0.4653` index) và `graph` tốn **$0.00565/câu** (+`$0.8918` index). Vì ngữ cảnh đưa vào `wiki` (2,107 token) và `graph` (2,592 token) đều dài và **đắt hơn** `flat` (1,000 token) trên từng câu hỏi (tiết kiệm âm `-$0.00227/q` và `-$0.00312/q`), **cả `wiki` và `graph` không bao giờ hoà vốn so với `flat`**.
4. **Kiểm tra tay 5 câu & bootstrap CI 95% (1000 lần lấy mẫu lại):** Tự chấm 5 câu (`wiki q01`=0, `hybrid q03`=0.5, `flat q07`=0.5, `flat q11`=0.5, `graph q19`=0) **đồng ý 5/5** với judge. Dùng cùng model `gpt-4.1` cho generator và judge có nguy cơ *self-preference* và thiên vị câu trả lời dài. Bootstrap CI 95%: `flat − closed_book` = **+52.0 pp** `[+36.0, +68.0]`; `flat − wiki` = **+22.0 pp** `[+4.0, +42.0]` (có ý nghĩa thống kê); `flat − graph` = **+4.0 pp** `[+0.0, +12.0]`; `flat − hybrid` = **+2.0 pp** `[+0.0, +6.0]`; `hybrid − graph` = **+2.0 pp** `[-6.0, +12.0]` (chứa 0, chưa đủ bằng chứng tách biệt).
5. **Thử nghiệm bonus — Global summaries (Louvain):** Gom thành 15 cộng đồng (tốn `$0.0211`, 15 lượt `fast`), đo trên 2 câu `aggregation`: `q07` = `0.5` (`recall=1.0`, `2` cộng đồng) và `q21` = `0.0` (`recall=0.0`, chỉ còn 2 ví dụ ngôn ngữ thay vì $\ge 5$), trung bình **25%**. Tương tự `wiki`, tóm tắt cộng đồng trên triple bị mất chi tiết liệt kê và phủ định.

**Giới hạn kết quả:** Cỡ mẫu nhỏ ($n=25$, `conflict` $n=1$, `aggregation` $n=2$), đo 1 lần (cache ổn định nhưng không có phương sai nhiều lần chạy), judge trùng model với generator, và giá token tính theo bảng giá niêm yết OpenAI `gpt-4.1` / `gpt-4.1-mini` tại `.env`.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG với `heading_chunks` và BM25 tách từ khoá API**, kết hợp một bước **`compile_wiki --lint` chạy định kỳ** thay vì phục vụ truy vấn trực tiếp từ wiki hay knowledge graph, vì trên dữ liệu đo được `flat` đạt độ chính xác cao nhất (`96%`), độ trễ thấp (`1.32s`), không tốn chi phí index và rẻ hơn gấp đôi mỗi câu hỏi (`$0.0025` vs `$0.0048–$0.0059`). Chỉ riêng bước lint của `wiki` là thứ mà `flat` và `graph` đều không tự làm được (phát hiện mâu thuẫn `q11` đạt `100%` vs `50%`), nên dùng nó làm công cụ kiểm toán tài liệu offline sẽ phát huy đúng điểm mạnh mà không làm mất chi tiết API lúc trả lời."*
