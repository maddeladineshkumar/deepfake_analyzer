# When should Panic Shield warn, abstain or ask for verification?

**Proposed security contract for voice notes** · [Stage 0.5 evidence](RESULTS.md) · [Experiment design](RESEARCH_PLAN.md)

An urgent message asking for money can contain a real voice, a replay, a clone or an edited excerpt. The detector estimates evidence of synthesis. It cannot establish speaker identity, authorize a payment, verify a news claim or guarantee that a message is safe. Keep a verification prompt available even on low-scoring audio.

> **Example for an urgent request**
> Pause before sending money or sharing a code. Call the person on a number you already trust. If you cannot reach them, check with someone else who knows them.

This follows the [FTC's guidance for voice-cloning scams](https://consumer.ftc.gov/consumer-alerts/2023/03/scammers-use-ai-enhance-their-family-emergency-schemes). Use native-speaker review for Hindi, Tamil and Telugu versions, including code-switched messages. Do not reuse contact details supplied by the suspicious message.

## 1. Repair the meaning of a result first

The following observations come from source review. Proposed changes have **not** been deployed.

| Existing behavior | Risk | Proposed change and acceptance test |
|---|---|---|
| [Audio classifier](../../backend/app/services/audio_classifier.py) can return a zero spoof score for failed, silent or insufficient audio. A missing ONNX session can use a zero-crossing heuristic with status `OK`. | An unavailable model can resemble confident evidence. | Expose engine, artifact version, usable speech duration and status in [AudioSpoofResult](../../backend/app/schemas/forensics.py). Require trusted weights, supported input and successful inference. Otherwise return a reason and no usable score. Test silence, subsecond speech, model absence and inference failure. |
| [Analyze endpoint](../../backend/app/api/v1/analyze.py) passes a numeric score into VCS whenever an audio result exists. [Verdict logic](../../backend/app/services/explainability.py) uses one minus that score as positive evidence and can default to `VERIFIED_AUTHENTIC`. | Failure or low suspicion may increase perceived authenticity. | Exclude unavailable evidence from scoring. If no usable evidence remains, suppress numerical authenticity. A voice note with no warning should say “No strong synthetic signal found. Identity unverified.” Test all evidence-missing combinations. |
| An authenticated reference image match has priority over the audio gate. Audio above threshold can trigger `SYNTHETIC_DEEPFAKE`. | A known image can accompany new speech. A false alarm can accuse a person. | Return separate image, audio and claim evidence. Surface conflicts and the matched record's scope. Test the same reference frame with genuine, synthetic and absent audio. A matched frame alone must never certify the entire message. |
| [Fact-card generation](../../backend/app/services/explainability.py) includes user text and ASR output in a possible external request. Structured fields are pinned, but generated prose remains free text. | Sensitive speech can leave the device or server. Instructions embedded in the message may influence wording. | Default to deterministic local templates. Require explicit opt-in for any external processing. Send minimal structured evidence, avoid raw transcripts, and render verified links server-side. Test that network denial, timeout or inconsistent prose selects a safe local card. |

Implement these together in the [response schema](../../backend/app/schemas/verdict.py), [checker](../../frontend/src/pages/LiveCheckerPage.jsx), [forensic view](../../frontend/src/pages/ForensicLabPage.jsx) and [downloaded badge](../../frontend/src/utils/badgeCanvas.js). Version the API when changing enums or making scores nullable. Update the offline cards, fixtures and every supported language. Preserve explicit demo labeling in exported results. A shareable image may circulate without its original page.

### A policy that can be evaluated

Start with a calibrated single-view score and a two-threshold band. Compare it with a second pass on the same active speech with only boundary silence normalized. Use exact speech alignment. A crop that discards words is a stress test, never a vote on the original message.

| Condition, in order | Audio state | Suggested message |
|---|---|---|
| Missing model, failure, unsupported input, too little usable speech or invalid comparison | `INCONCLUSIVE` | “We couldn't assess this recording.” Give a reason and a next step. |
| Excessive score disagreement or scores in different decision regions | `INCONCLUSIVE` | “Small changes to the audio changed the result. Verify the sender independently.” |
| Both scores above the locked high threshold | `SUSPICIOUS_AUDIO` | “The recording has signs of synthetic speech. Confirm through another channel.” |
| Both below the locked low threshold | `NO_STRONG_SIGNAL` | “No strong synthetic signal found. Identity unverified.” |
| Remaining cases, including ties | `INCONCLUSIVE` | “The available evidence is uncertain.” |

Choose the disagreement limit and thresholds on calibration speakers only. Constrain false alerts and coverage, then maximize unconditional recall. Compare to the single-view policy at the same coverage. Measure the latency of both passes. If the comparison adds little, remove it. Urgency and requests for money may prompt verification independently. Keep them out of the acoustic classifier and never let an LLM change the decision.

## 2. Defend the complete path

| Boundary | Required control before a public pilot | Evidence to collect in isolated testing |
|---|---|---|
| Research artifacts | Use pinned revisions and a trusted external digest or signed release manifest. The notebook's restore cell discovers attached archives and extracts files. Restrict restore to an explicit trusted archive, allowed members and size bounds. Keep checkpoints outside the web process. | Unknown or modified bundles fail closed. The corrected trainer uses restricted loading for resume. [PyTorch cautions against untrusted checkpoints](https://docs.pytorch.org/docs/stable/generated/torch.load.html). Internal hashes alone cannot authenticate origin. |
| Browser → API | Limit request body size, multipart parts and concurrency before buffering. Apply quotas before decode, restrict allowed origins and use TLS for nonlocal traffic. Preserve the endpoint's chunked limit. | Synthetic boundary-size uploads receive predictable rejection or backpressure. Verify that queues stay bounded and normal work recovers. See [OWASP file upload guidance](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html). |
| Multipart → decoder | Keep [media type, integrity, pixel, duration and timeout checks](../../backend/app/services/preprocessor.py). Run decoding in a low-privilege process without network access, with memory, CPU and wall limits. | Test normal fixtures, invalid formats, unsupported content, timeout, cancellation and parallel load. Confirm cleanup and worker replacement. A coroutine timeout alone does not prove the decoder stopped. |
| Temporary storage → telemetry | [FastAPI UploadFile](https://fastapi.tiangolo.com/tutorial/request-files/) can spool before endpoint reads. Check proxy buffers, temporary filesystem, swap, crash dumps, logs and backups. Use isolated ephemeral storage with bounded capacity. | Observe actual writes during normal, large and interrupted uploads in staging. Verify cleanup on errors and restart. Never promise zero persistent writes from a `/dev/shm` setting alone. |
| Text → explanation | Treat caption, transcript and retrieved text as untrusted data. Expose no tools to the explanation component. Validate output against fixed evidence and use reviewed templates for high-impact guidance. | Test conflicting instructions in harmless fixtures. Assert that status, contact guidance, destinations and cited references remain server-controlled. See [OWASP on prompt injection](https://genai.owasp.org/glossary/prompt-injection/). |
| Model → service | Bind weights, preprocessing, sample rate, duration rules, pooling, calibration, thresholds, supported cohorts and schema revision into one versioned release. Stage in shadow mode and retain rollback to an inconclusive-only audio policy. | Compare PyTorch FP32, ONNX FP32 and INT8 scores and decisions on identical audio. Investigate every disagreement on the fixed parity suite. Rerun the full held-out protocol on the exact release artifact. |

Never persist private user media, transcripts, contact details or stable hashes for routine telemetry. Keep count aggregates by model version and broad condition with small-cell suppression. Use explicitly consented, purpose-limited research data for error analysis. Never auto-train from public uploads or unverified feedback. A shift in alert rates can prompt a review. It cannot measure accuracy without new labels.

## 3. Predeclare the release scorecard

These are **proposed engineering targets**, not measured results or universal security standards. They are intentionally stricter than the historical gate. Ratify them before opening a new test set. A missing, too-small or unsupported cohort stays unvalidated.

| Measure | Proposed minimum for a supervised research pilot |
|---|---|
| Genuine false alerts | One-sided 95% upper bound ≤5% per supported language on clean and delivered speech. Also report pooled FPR, FPR among answered cases and recall at a 1% calibration target. |
| Synthetic recall | ≥80% of **all** fake messages per language on the held-out delivered panel, with lower 95% bound ≥70%. Report every generator family and the worst result. |
| Short and transformed speech | For each seed, paired upper 95% bound for trim and crop FPR increase ≤5 pp, alongside the absolute FPR gate. Tabulate rejection rates so abstention cannot hide degradation. |
| Coverage | At least 85% answered in each supported language and class for eligible inputs. Show rates over all submitted items as well. Report unsupported cases separately. |
| Runtime and privacy | No live verdict on model failure, no unapproved external content, no retained uploads in the tested paths. Measure warm/cold median and p95, errors and peak combined memory on fixed hardware with three concurrent users. Investigate any breach of the project's 1.2 GiB target before widening use. |

Measure errors on unique source groups with matched resampling across transformations. Predefine the family of simultaneous subgroup claims and adjust intervals, for example with Bonferroni, before calling all groups safe. For zero events, a naive bootstrap can give a zero-width interval. Use a conservative exact bound on independent groups, counting a group with any false alert as affected, and disclose the change of unit. The [historical report](../../FINAL_PROJECT_REPORT.md) already measured roughly 2.06 GiB peak summed RSS under mixed traffic. Keep any large teacher offline pending new measurements.

**Show all six cells** for each language, device path and duration band. Rows are genuine and synthetic. Columns are suspicious, no strong signal and inconclusive. Report precision, answered-case error, coverage, fake messages receiving no warning, and fake messages receiving an explicitly low-suspicion result separately. A system that abstains on every clip has zero unconditional recall and zero coverage.

**Why warnings need careful language.** In a hypothetical 10,000-message population with 1% fakes, 80% recall and 5% FPR, 80 alerts would be correct and 495 false. Only 13.9% of alerts would identify a fake. Even a 1% FPR gives 80 correct and 99 false alerts. These scenarios illustrate the base-rate effect. The actual prevalence among users is unknown.

## 4. Make the cybersecurity contribution measurable

After technical validation, compare a neutral verification prompt against the same prompt plus the calibrated three-state result in a consented, randomized vignette study. Use fictional messages, no real payments or codes, and no impersonation of real contacts. Include genuine urgent requests, genuine speech used in a deceptive context, replays, synthetic requests and benign controls. Keep audio origin and claim truth as separate labels. Obtain institutional review where applicable.

Predeclare the main outcome as the proportion choosing an independent callback before a simulated high-risk action. Measure false accusations on genuine speech, unsafe acceptance after a low score, comprehension by language and response time. Counterbalance scripts, separate participants across conditions and report participant-level intervals. Stop or revise the display if the low-score message increases unsafe trust. A detector benchmark alone cannot establish that the app prevents fraud.
