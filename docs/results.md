# Evaluation and release record

Windows, Python 3.13, December 21–22, 2026. The original pet and book PDFs were unavailable. The book runs used the existing local index of 2,492 chunks. All newly created PDFs and the six-passage retrieval corpus are synthetic. No cloud inference was used.

## Reproduce

~~~bash
HF_HUB_OFFLINE=1 ./.venv/Scripts/python.exe -m pytest tests -q
HF_HUB_OFFLINE=1 ./.venv/Scripts/python.exe -m evaluation.benchmark --book --dense
~~~

Omit --book on a clean installation. Omit --dense to run without model weights. The benchmark measures Python operations, excluding browser rendering. The --book option expects the original trusted index at storage/. See evaluation/measurements.json for the raw report and docs/audit.md for the baseline.

## Before and after

Earlier measurements used ten sequential calls, no generation, and a retriever stub returning no evidence to detect routing fallthrough. Updated timings used 20 warm calls after a separate first request with the real store. Differing sample sizes, startup and machine load make these indicative, not a controlled speedup ratio.

|Saved index task|Baseline median ms|Updated p50 / p95 ms|Result|
|---|---:|---:|---|
|Misspelled count|3.76, missed route|2.78 / 3.42|48 distinct identifiers and a cited claim|
|List down the 48 lows|151.72|3.91 / 5.66|48 unique IDs with links, no invalid IDs|
|Third low|149.77|2.22 / 2.47|Correct title on physical page 9|

The first saved-index count took 1,220 ms including building the structure and resolving ambiguous headings. Subsequent queries reuse those records. Primary evidence is the contents listing. Paired citations indicate corroboration against another listing, which can include back matter. OCR spelling errors remain. IDs are checked for sequence coverage. Titles and semantic support have not been independently adjudicated.

The initial synthetic in-memory 54-page representation missed all three direct routes. The generated PDF benchmark used a contents page, 48 body pages and five index pages. Updated p50 / p95 in ms was 1.39 / 1.87 for count, 1.62 / 2.00 for listing, 0.75 / 0.89 for the third title. The incomplete fixture omitted 5, 12 and 47 from both contents and body and retained the statement of 48. Both tested count phrasings returned 45 with the discrepancy. Both enumeration phrasings returned only the observed IDs in order.

## Controlled gates

|Check|Evidence|Decision|
|---|---|---|
|Existing regression suite|69 baseline tests. Final integrated run 91 passed in 40.37 s.|Pass locally|
|Structured counting|2 variants × 2 PDFs, 4/4 exact counts|Pass on fixtures|
|Structured enumeration|4/4 lists equal to expected sequences. Precision, recall and order 1.0 against observed IDs. No duplicates. Incomplete document coverage 45/48.|Pass on fixtures|
|Citation integrity|No invalid identifiers in measured structured runs. A separate deliberate hallucination test checks flagging.|Pass for structured runs|
|Storage failures|Stale concurrent writer rejected, interrupted publish retained the old snapshot, corrupt metadata and vectors rejected, deletion and reload tested.|Pass for tested scenarios|
|Isolation|Separate account paths, foreign history rejection, scoped retrieval and invalidation tested. OIDC without configuration denied access. Live account login and access revocation untested.|Open|
|Provider reliability|Mock timeout, empty stream, connection failure, transient 429 before stream, invalid UTF-8 and cloud consent tested. No installed Ollama models returned by the local tags endpoint.|Open for live providers|
|Production image, sustained load, malicious PDFs, restore drill|Docker engine unavailable. No public release.|Blocked|

## Retrieval and runtime

Nine queries on six synthetic English passages used locally cached all-MiniLM-L6-v2. Five English positives covered a direct question, paraphrase, typo, identifier and fact. Two additional positives were Sinhala and Tamil. Two were unsupported. Each positive had one expected page. At K=3, both dense and hybrid ranked all five English positives first. Mean precision over returned hits was 0.667 for English positives (1, 1/3, 1, 1/2, 1/2). Recall, hit rate, MRR and binary nDCG were 1.0 for English, 5/7 across all positives. Neither multilingual query retrieved the expected passage. Only 1/2 unsupported queries had empty results. A returned passage alone does not establish whether the final model would abstain. No measured ranking gain over dense on this tiny sample. The controlled 0.1948 test supplies a synthetic cosine and exercises the keyword fallback. A separate test recovers a relevant result outside dense candidates.

Imports took 6.16 s. Generating embeddings for six texts including first model load took 198.88 s. Measured process peak working set was 592.6 MiB. Extraction took 202 ms, chunking 5.88 ms and the synthetic vector and metadata snapshot 54.81 ms excluding embedding. Reload p50 / p95 was 11.42 / 63.81 ms over five runs. Over 20 warm calls, sparse search took 0.065 / 0.219 ms, FAISS search 0.092 / 0.195 ms, and cached hybrid retrieval 0.565 / 0.664 ms. These figures depend on Windows sandbox overhead, model cache, corpus size and CPU contention. No throughput or capacity claim follows.

No reliable live answer correctness, semantic faithfulness, false refusal rate, actual time to first generated token, token spend, live OCR or cross-encoder latency was measured. No speed presets are recommended. For staging require zero integrity or isolation failures, at least 95% retrieval hit rate at three and 95% correct abstention on a separately labeled representative set per language. Require human citation review and an agreed latency budget before enabling a provider. These are proposed gates, not achieved results.


## Implementation log and remaining work

|Phase|Check or change|
|---|---|
|0 Audit|69 baseline tests passed in 40.25 s when scoped to tests/. Root discovery now uses pytest.ini.|
|1 Ingestion|20 initial extraction, encoding, chunking and workspace tests passed. Added page provenance, block layout and sentence boundaries.|
|2 Routing|Inspected normalized typo routes against saved metadata. Nine phase 2 tests passed in the initial integration run.|
|3 Structured evidence|Initial PDF tests caught stripped newlines and a misspelled framing word. Fixed page preservation and retrieval. 23 focused checks passed.|
|4 Retrieval|17 hybrid and retriever checks passed. Scoped rankers now use a restricted view, with a memory cost for the temporary FAISS subset.|
|5 Verification|28 answer and pipeline checks passed before later hardening. Generated answers with warnings are marked for review. Invalid source references are removed from finalized text.|
|6 Storage and provider|One initial metadata-only deletion failure fixed. 23 provider, pipeline and workspace checks passed. Subsequent tests covered concurrent writers and rate limiting.|
|7 Runtime|Cached structured resolution after profiling. The benchmark above was collected during optimization. A final ten-call check against the local book gave 1.80 ms median count, 2.00 ms list and 1.28 ms third-title lookup using the original route harness.|
|8 UI|Streamlit AppTest returned 48 for the typo count on the existing index. Missing OIDC configuration initially raised AttributeError. After the fix it displayed a configuration error with no chat or document controls. Provider health was mocked.|
|9 Regression|91 tests passed including the preserved original assertions. HTTP mocks now intercept pooled sessions. Dependency consistency and Python undefined-name checks passed.|
|10 Deployment|Added CI, constraints, a private container configuration and an operations guide. Remote CI and the Docker image have not been executed.|

Known boundaries include a rule-based English category vocabulary, limited entity detection and follow-up interpretation, and simple question-mark-based decomposition capped at four parts. Arbitrary filtered counts, complex nested lists, inferred page numbering and free-form table semantics need labeled evaluations. The automatic spelling helper can still choose the wrong word. OCR and heading recognition are approximate. Page block coordinates are optional. Long summaries use representative sentences, not model-written summaries of every section. The comparison strategy balances coverage but cannot guarantee equivalent subject coverage. Retrieval fallback is bounded to the existing search, corrected queries and a heading pass. Invalid citations and some apparent contradictions trigger review. There is no independent semantic verifier. No hard wall-clock cancellation across all model clients or independent parsing sandbox is implemented. Model identity uses the configured model name and dimension, not a verified weight digest. No production alert collector or background ingestion service is deployed.

## සිංහලෙන් පරීක්ෂණ ප්‍රතිඵල

ස්වයංක්‍රීය පරීක්ෂණ 91ක් සාර්ථක වුණා. සුරැකි පොත් දත්තවලින් අංක 48ක් හඳුනාගත්තා. මුල් PDF එක නොතිබුණු නිසා අකුරු සියල්ල නිවැරදිද කියලා තහවුරු කරන්න බැහැ. වෙනම සකස් කළ පරීක්ෂණ ලේඛනයක කොටස් තුනක් ඉවත් කළ විට පද්ධතිය කොටස් 45ක් හඳුනාගත්තා. අඩු අංක තුනත් පෙන්වූවා. සිංහල සහ දෙමළ සෙවීම්, සැබෑ පරිශීලක ගිණුම් සහ සජීවී පිළිතුරු සේවා තවදුරටත් පරීක්ෂා කළ යුතුයි.
