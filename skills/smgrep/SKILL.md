---
name: smgrep
description: Find and read code by meaning in this repository. Use before grep or opening whole files when locating where something is done, how a flow works, or where a bug may come from.
---

# smgrep

Finds code by what it does and prints it. Three steps, usually one or two commands.

## 1. Describe the target from several angles, in one search

    smgrep "how does the client decide when to retry a request?" "retries failed requests with increasing delay" "retry backoff max attempts"

Give up to 4 descriptions of the SAME target. Write them in English even when the user does not, and keep code identifiers and literal strings as they are.

1. Question: "how does the client decide when to retry a request?"
2. Behavior (max 20 words): "retries failed requests with increasing delay"
3. Keywords, without the project's own name: "retry backoff max attempts"
4. Symptom, only when fixing a bug (max 25 words): "requests keep retrying forever after a 401"

Do not repeat one sentence with synonyms and do not invent names.

**The closer you aim, the more you find:**

| If you have                     | Do this                                                                       |
| :------------------------------ | :---------------------------------------------------------------------------- |
| Only a vague idea, 3 or 4 words | First say what the code does, to what and when. A vague search usually misses |
| Two different targets           | Two searches. Mixed in one, they push each other out                          |
| The folder                      | Add `--path src/net` (several: `--path src,lib`)                              |
| The file                        | Add `--path src/net/client.ts`. This finds the most                           |
| The exact name                  | `smgrep symbol file:name`, or `smgrep -r "name"` to find the file             |

## 2. Check what came back

The output is already limited. Read all of it and never cut it with `head`: the other candidates are at the end.

Ranking is a guess. The code must do every part of what was asked, not only call it, mention it or do something similar.

| What you see                             | Do this                                                                                                                             |
| :--------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| The function that does all of it, whole  | Answer. Do not reread it or search again to confirm                                                                                 |
| Its name, but cut or without code        | Step 3                                                                                                                              |
| Code that fits only part of the question | Open the likeliest entry of `# More candidates` or `# Other functions in shown files`                                               |
| Nothing close                            | Search once more with `--path` on another likely folder, or `smgrep -r "word"` for a word the code must contain. Do not just reword |

## 3. Read the whole function by name

    smgrep symbol src/net/client.ts:sendWithRetry,backoff

It prints complete functions, long ones too. Prefer it to guessing line ranges with `sed`.

## Commands

| Need                                | Command                                   |
| :---------------------------------- | :---------------------------------------- |
| Code by meaning                     | `smgrep "<angle>" "<angle>" [--path dir]` |
| A name, text or config key you know | `smgrep -r "nameA\|nameB" [--path dir]`   |
| One or more whole functions         | `smgrep symbol file:fn1,fn2`              |
| The functions of a file             | `smgrep outline file1 file2`              |
| Only file paths, by meaning         | `smgrep -o "<angle>"`                     |

**No shell?** The MCP `cli` tool takes the same commands without the first word, up to 8 joined by `&&`: `search "<angle>" "<angle>" --path dir`, `regex "nameA|nameB" dir`, `symbol file:fn1,fn2`, `outline file`. Other options of `search` switch to a list of locations without this output. If your tools are `search` and `grep` instead of `cli`, use those.

## References and edits (`execute`)

Use the MCP `execute` tool when text search is not enough: `smg.refs` (real callers), `smg.def`, `smg.diag`, `smg.rename`, `smg.edit`. With `--toolset hybrid` it also has `smg.repoMap`, `smg.outline`, `smg.read` and `smg.status`.

```js
return await smg.refs("src/auth.ts", "verifyToken", { limit: 100 });
```

`smg.refs` and `smg.diag` return 25 results unless you pass `limit`. Safe edits, renames, images, audio and trust are in `references/workflows.md`.

## Limits

- One search at a time, never in parallel.
- Reindex only if the index is missing or the model does not match.
- If translations, generated files or docs crowd the answer, use `--path` on the code folder and tell the user that `smgrep init` can leave them out.
- If the output was saved to a file, read that whole file before answering or searching again.
