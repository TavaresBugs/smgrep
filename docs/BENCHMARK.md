# Benchmark

One question: **when you describe a function without naming it, is the whole function in the first answer?**

![Share of functions returned whole, by project and by size](images/benchmark/results.svg)

|                          | 1 description, whole function | 4 descriptions, whole function | 4 descriptions, shown or listed by name |
| :----------------------- | ----------------------------: | -----------------------------: | --------------------------------------: |
| **All 300 functions**    |                       **55%** |                        **68%** |                                 **90%** |
| `cargo` (Rust)           |                           62% |                        **73%** |                                     95% |
| `sqlalchemy` (Python)    |                           47% |                        **61%** |                                     83% |
| `prometheus` (Go)        |                           56% |                        **69%** |                                     91% |
| Short (up to 50 lines)   |                           62% |                        **75%** |                                     95% |
| Medium (51 to 150 lines) |                           64% |                        **82%** |                                     94% |
| Long (over 150 lines)    |                           38% |                        **44%** |                                     79% |

"Shown or listed by name" means the answer had the function in part, or its name and lines without code. One `smgrep symbol file:name` then prints it whole.

This is what you get after installing: default settings, no variables, the MCP `cli` output of 24 KB. The terminal prints the same answer within 16,000 characters. [Repeat it](../benchmarks/GUIDE.md) with three commands.

## How to describe it

| What you type                                                      | Whole function, 300 functions |
| :----------------------------------------------------------------- | ----------------------------: |
| Keywords only                                                      |                           42% |
| Bug symptom only                                                   |                           46% |
| Question only                                                      |                           62% |
| Behavior only ("retries failed requests with increasing delay")    |                           70% |
| **Question + behavior**                                            |                       **71%** |
| Question + behavior + keywords                                     |                           67% |
| Question + behavior + keywords, without the project's name in them |                           70% |
| All four                                                           |                           68% |
| **All four, without the project's name in the keywords**           |                       **70%** |

- **One description is not enough.** Question + behavior beats the question alone by 9 points (95% interval +5 to +13). It is level with behavior alone (+1, −3 to +6), but you do not know beforehand which of the two will work.
- **Two or four is a tie, if the keywords are good.** In 244 of the 300 functions the keywords carried the name of the project, which says nothing inside that project. Without it the search found 2.7 points more (+0.3 to +5.0), and four descriptions are level with two (−1.3, −4.7 to +1.7). In the other public projects we use, where keywords rarely had the name, four were as good or better: `typeorm` 86% against 82%, `cli` 94% against 94%, 50 functions each.

So the [skill](../skills/smgrep/SKILL.md) teaches up to four angles and leaves the project's name out. The 68% at the top keeps the original keywords, because the suite is frozen.

## The closer you aim, the more you find

![Share of functions returned whole, from a vague request to the right file](images/benchmark/aim.svg)

Same 300 functions. All rows but the first three use question + behavior:

| How you search                          | Whole function | Shown or listed by name |
| :-------------------------------------- | -------------: | ----------------------: |
| A vague request (4 loose words)         |            26% |                     55% |
| Two different targets in one search     |            56% |                     82% |
| Only the function's exact name          |            71% |                     83% |
| **Question + behavior, whole project**  |        **71%** |                 **91%** |
| With `--path` on the top folder         |            73% |                     91% |
| With `--path` two or three folders deep |            79% |                     92% |
| With `--path` on the exact folder       |            79% |                     92% |
| **With `--path` on the file**           |        **89%** |                 **97%** |

- **The folder does not replace the description.** The question alone in the right folder finds 69%, against 79% with question + behavior.
- **This is the best case:** the folder and the file were always the right ones. A wrong one hides the answer.
- **The name works, but there are better ways to use it:** `smgrep symbol file:name` or `smgrep -r "name"` go straight to it.
- **English is the safe choice.** For 30 of the functions we translated the two descriptions to Portuguese: 12 of 30 came back whole, against 19 of 30 in English. A small sample, but the gap is larger than its noise (95% interval −43 to −7 points).

## Cleaning the index

`smgrep init` writes a list of what to leave out. Same 300 functions, all four descriptions:

|              | Without `init` | After `init` | After `init`, right folder |
| :----------- | -------------: | -----------: | -------------------------: |
| `cargo`      |            73% |          73% |                        83% |
| `sqlalchemy` |            61% |          65% |                        73% |
| `prometheus` |            69% |          69% |                        73% |

It won 6 functions and lost 2, all in `sqlalchemy`, where it left out 204 files, mostly documentation about the same subjects as the code. In `cargo` it left out 474 files, mostly expected test output, and nothing changed. Together that is not enough to call it a gain (+1.3 points, −0.3 to +3.3), and with question + behavior it won 5 and lost 4. We still recommend it: we saw no clear harm, the index gets smaller (4% in `cargo`, 10% in `sqlalchemy`), and you cannot know beforehand which kind of project yours is. Check the file it writes: a rule like `build/` can also match a folder you want.

Separate scripts measured this section and the two before it, so the three commands above do not repeat them. The counts are in [`usage.json`](../benchmarks/usage.json).

## How it was measured

- **300 functions** from three public projects at fixed commits: `cargo`, `sqlalchemy` and `prometheus`, 100 each. A third are short, a third medium and a third long.
- **Four English descriptions per function**, none of which contains its full name: a question, a behavior, keywords and a bug symptom. In 28% of them, one word is also part of the name, and those do better (71% against 49%). "1 description" counts each of the 1,200 alone. "4 descriptions" gives all four in one call.
- **A function counts only if all its lines were printed.** Part of it, or the right file with another function, is a miss. So is an error.
- The list of functions was frozen before the run. The engine was not changed after seeing the result.
- Machine: Linux laptop, NVIDIA RTX 3070 (8 GB), `EmbeddingGemma 2` Q8 at 768 dimensions.

## With a coding agent

Twelve of those functions, drawn at random, were given to a small model (Claude Haiku) as a question: find the function that does this and explain it. Once with `grep`, once with SMGrep and its [skill](../skills/smgrep/SKILL.md). One run each in the table.

| Per 12 tasks             |    `grep` |    SMGrep | Difference (95% interval) |
| :----------------------- | --------: | --------: | ------------------------: |
| Right function           |        12 |        12 |                           |
| Total tokens             | 4,354,932 | 2,365,351 |   **−46%** (−53% to −36%) |
| Tokens outside the cache |   411,877 |   439,059 |         +7% (+3% to +10%) |
| Estimated cost           |           |           |       −20% (−26% to −13%) |
| Rounds per task          |       6.5 |       3.5 |                           |

The saving comes from fewer rounds, since every round sends the whole conversation again. SMGrep prints more code at once, so the tokens that are new, outside the cache, go up a little. The cost line weighs each kind of token by the usual price ratios (cache read 0.1, cache write 1.25, answer 5).

<details>
<summary>Tasks, the text of the skill and other runs</summary>

Tasks: `PROM-26`, `PROM-42`, `PROM-49`, `PROM-87`, `CARGO-24`, `CARGO-31`, `CARGO-64`, `CARGO-65`, `SQLA-40`, `SQLA-73`, `SQLA-80`, `SQLA-90` of `suite_v2`. The question is the first description of each.

The agents read the skill with the same steps and the same four angles as today. The table "The closer you aim", the advice to leave the project's name out of the keywords and the note on `smgrep init` came after this run and were not measured with agents.

The same twelve tasks also ran with a version that taught only two descriptions: 12 of 12, −46% tokens and −21% estimated cost from the same starting cache. That side ran some minutes later and found the cache of the agent's fixed instructions empty; counted as it came, it cost 17% more than `grep`.

Eight other tasks were used first, to improve the skill. There the first rewrite got one task wrong that the older skill had right: the agent cut the output with `head` and accepted code that fit only in part. The skill now warns about both.

</details>

## Why older notes say 90%

`suite_v1`, the 100 functions we develop with, gives 90% with four descriptions, and `suite_v2` gives 68%. The program is the same: `cargo` was measured twice, on different days, and all 400 searches gave the same result. The first suite is easier. In 72% of its descriptions one word is also part of the function's name, against 28% here, and its projects are smaller (about 9,000 indexed pieces each, against 11,000 to 26,000). Use `suite_v1` only to compare two versions, never as the expected result.

## Limits

- **Long functions are the weak spot.** Over 150 lines, 44% come back whole even with four descriptions, though 79% are at least listed by name. Use `smgrep symbol file:name` to print them.
- **The descriptions were written by a model that had read the function.** Yours may be vaguer, and then the result is worse: 4 loose words find 26%.
- **Some of the 300 functions had been searched before** while testing two of the improvements that are now default: `cargo` with both, and all three projects once with an older version. We did not tune the engine on them, but this is not a blind test, and part of the advice on how to search was chosen here.
- **A rebuilt index can answer a little differently.** `sqlalchemy` indexed again changed 7 of 100 answers (64 to 63 whole). `cargo` and `prometheus` changed none.
- **Speed was not measured here**, nor a computer without a GPU. Finding is the same model on both; indexing on a CPU takes much longer.
- **The agent test is small**: 12 tasks, one model, one run each. All tasks are "find this function", the case SMGrep is made for. When you already know the name, `grep` or `smgrep -r` is the right tool.

What we tried and dropped is in [Experiments](EXPERIMENTS.md).
